"""Substitution data: (parent, candidate substitutions, observed) records for the substitution loss.

Corpus format (JSONL, one record per branch):

    {"sequence": "MKT...",                         # parent protein
     "candidates": [{"pos": 6, "ref": "T", "alt": "A"}, ...],   # the candidate single-AA moves off it
     "observed": 3,                                # index into `candidates` of the one that fixed
     "group": "geneX",                             # optional selective context (per-kappa / conditioning)
     "effect": [ ... ]}                            # optional true fitness effect per candidate (eval only)

If ``candidates`` is omitted, all 19 single-AA substitutions at every position are enumerated. Positions are
0-based residue indices; the collate maps them to token space with the tokenizer's leading-special offset.

The compact ``substitutions.jsonl`` schema (``orf_nt`` + ``sub_nt``) is read in one of two alphabets:
``"nt"`` (default) enumerates the parent's single-nucleotide neighbours (synonymous, nonsynonymous and
nonsense, with mu_type/role); ``"aa"`` keeps only records whose observed change is nonsynonymous and scores
it against all 19*L amino-acid changes of the parent protein (position-major, alt in ``AA`` order) with no
mu_type — the amino-acid-only model, which sees neither codons nor synonymous changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from ..models.plm import AA
from .genetic_code import enumerate_nt_candidates
from .io import open_text

_DNA_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}   # matches manifold.models.mu_head.MuHead embedding
_DNA_PAD = 4


@dataclass
class SubstItem:
    seq: str
    pos: np.ndarray        # (C,) residue index of each candidate
    ref_id: np.ndarray     # (C,) reference token id
    var_id: np.ndarray     # (C,) variant token id
    observed: int          # index of the fixed candidate
    group: int = 0         # dense group index (per this dataset's group_map)
    group_name: str = ""   # the raw group label (for mapping to a trained model's group_map at eval)
    effect: np.ndarray | None = None   # (C,) true effect (eval only)
    soft: np.ndarray | None = None     # (C,) empirical fixation distribution of the parent state (aggregated)
    mu_type: np.ndarray | None = None  # (C,) nucleotide-change type index into the 12-vector mu (v4 only)
    role: np.ndarray | None = None     # (C,) 0 nonsyn / -1 synonymous / -2 nonsense (v4 only)
    orf_dna: str | None = None         # parent ORF nucleotides (for the contextual mu head; v4 only)
    # branch/eval metadata (read by the eval cards straight off the item, no raw re-read of the JSONL)
    n_branch_subs: int = 1             # substitutions on this branch
    terminal: bool = False             # child is a tip (terminal branch)
    split: str = ""                    # "train" / "test" clade split
    aln_pos: np.ndarray | None = None  # (C,) alignment column per candidate — legacy v4 cards only; None for
                                       # the substitutions schema (its columns are analysis-scoped, mapped at figure time)
    rec: int = -1                      # index of the source record within this dataset's split (stable across
                                       # alphabets, so per-record scores from different models can be joined)


@dataclass
class SubstBatch:
    input_ids: torch.Tensor       # (B, T) tokenized parents (with specials)
    attention_mask: torch.Tensor  # (B, T)
    pos: torch.Tensor             # (B, C) TOKEN-space position (residue + leading-special offset)
    ref_id: torch.Tensor          # (B, C)
    var_id: torch.Tensor          # (B, C)
    target: torch.Tensor          # (B,)
    valid: torch.Tensor           # (B, C) bool (padded candidates -> False)
    group: torch.Tensor           # (B,)
    soft_target: torch.Tensor | None = None   # (B, C) aggregated empirical fixation distribution (or None)
    mu_type: torch.Tensor | None = None       # (B, C) nucleotide-change type index (v4 only)
    role: torch.Tensor | None = None          # (B, C) 0 nonsyn / -1 syn / -2 nonsense (v4 only)
    dna_ids: torch.Tensor | None = None       # (B, Ld) parent ORF nucleotide ids (contextual mu head)
    dna_mask: torch.Tensor | None = None      # (B, Ld) bool, True on real nucleotides (pads False)

    def to(self, device):
        for f in ("input_ids", "attention_mask", "pos", "ref_id", "var_id", "target", "valid", "group"):
            setattr(self, f, getattr(self, f).to(device))
        for f in ("soft_target", "mu_type", "role", "dna_ids", "dna_mask"):
            if getattr(self, f) is not None:
                setattr(self, f, getattr(self, f).to(device))
        return self


def all_single_aa_candidates(seq: str, aa_to_id: dict) -> list[dict]:
    """Every single-AA substitution at every position (19 * L candidates)."""
    return [{"pos": p, "ref": r, "alt": a} for p, r in enumerate(seq) for a in AA if a != r]


class _LazyItems:
    """A read-only sequence of :class:`SubstItem` parsed on access from a dataset's raw record buffer."""

    def __init__(self, ds: "SubstitutionDataset") -> None:
        self._ds = ds

    def __len__(self) -> int:
        return len(self._ds._offsets) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        o = self._ds._offsets
        it = self._ds._parse(json.loads(self._ds._buf[o[i]:o[i + 1]]))
        it.rec = i                                               # alphabet='nt': no record is dropped
        return it

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class SubstitutionDataset(Dataset):
    ALPHABETS = ("nt", "aa")

    def __init__(self, records_path: str, plm, *, group_map: dict | None = None,
                 split: str | None = None, alphabet: str = "nt", lazy: bool = False) -> None:
        """``split`` keeps only records whose ``split`` field matches (``"train"``/``"test"``) — for the
        single-file substitutions.jsonl, where train/test live in one file. ``None`` keeps everything
        (the legacy two-file convention, where a record carries no ``split`` field). ``alphabet`` selects the
        candidate set for the compact schema (see the module docstring); ``"aa"`` drops records whose observed
        change is not nonsynonymous, so ``items`` is then a subset — ``item.rec`` keeps the record index.

        ``lazy`` keeps only the selected records' raw JSON (one bytes buffer + an offset array, so forked
        DataLoader workers share it without copy-on-write growth) and parses each item on access — for
        corpora of millions of records, where eager parsing costs minutes and tens of GB. ``items`` is then a
        lazy sequence with the same indexing/slicing/iteration behavior. Pass a pre-scanned ``group_map``
        (the trainer does), since group indices are assigned at parse time. ``alphabet="nt"`` only: ``"aa"``
        drops records at parse time, which a lazy index cannot."""
        if alphabet not in self.ALPHABETS:
            raise ValueError(f"unknown alphabet {alphabet!r}; expected one of {self.ALPHABETS}")
        if lazy and alphabet != "nt":
            raise ValueError("lazy=True supports alphabet='nt' only (alphabet='aa' drops records at parse time)")
        self.aa_to_id = plm.aa_to_id
        self.alphabet = alphabet
        if alphabet == "aa":                                     # per reference residue: its 19 alternatives
            self._alt_ids = {r: np.array([plm.aa_to_id[a] for a in AA if a != r], dtype=np.int64) for r in AA}
        self.group_map = group_map if group_map is not None else {}
        self.lazy = lazy
        if lazy:
            chunks, offsets, n = [], [0], 0
            with open_text(records_path) as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    if split is not None and json.loads(line).get("split") != split:
                        continue
                    b = line.encode()
                    chunks.append(b)
                    n += len(b)
                    offsets.append(n)
            self._buf = b"".join(chunks)
            self._offsets = np.asarray(offsets, dtype=np.int64)
            self.items = _LazyItems(self)
            return
        self.items: list[SubstItem] = []
        n = 0
        with open_text(records_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if split is not None and rec.get("split") != split:
                    continue
                it = self._parse(rec)
                if it is not None:                               # None: a synonymous record under alphabet="aa"
                    it.rec = n
                    self.items.append(it)
                n += 1

    def _parse(self, rec: dict) -> SubstItem | None:
        if "orf_nt" in rec and "sub_nt" in rec:                  # compact substitutions.jsonl (candidates derived)
            return self._parse_substitutions(rec)
        if self.alphabet != "nt":
            raise ValueError("alphabet='aa' needs the compact substitutions schema (orf_nt + sub_nt)")
        seq = rec["sequence"]
        mu_type = role = None
        if "cand_pos" in rec:                                    # v4 nucleotide-candidate schema (parallel arrays)
            pos = np.asarray(rec["cand_pos"], dtype=np.int64)
            ref = np.array([self.aa_to_id[seq[p]] for p in pos], dtype=np.int64)
            var = np.array([self.aa_to_id[a] for a in rec["cand_alt"]], dtype=np.int64)  # syn/nonsense: alt==ref
            mu_type = np.asarray(rec["mu_type"], dtype=np.int64)
            role = np.asarray(rec["role"], dtype=np.int64)
        else:                                                    # legacy AA-candidate schema
            cands = rec.get("candidates") or all_single_aa_candidates(seq, self.aa_to_id)
            pos = np.array([c["pos"] for c in cands], dtype=np.int64)
            ref = np.array([self.aa_to_id[c["ref"]] for c in cands], dtype=np.int64)
            var = np.array([self.aa_to_id[c["alt"]] for c in cands], dtype=np.int64)
        g = rec.get("group", 0)
        gi = self.group_map.setdefault(g, len(self.group_map)) if isinstance(g, str) else int(g)
        eff = np.array(rec["effect"], dtype=float) if "effect" in rec else None
        soft = None
        if "softc" in rec:                                       # aggregated empirical fixation distribution
            soft = np.zeros(len(pos), dtype=np.float32)
            for idx, cnt in rec["softc"]:
                soft[int(idx)] = cnt
            soft = soft / max(float(soft.sum()), 1e-8)           # normalize over this record's candidate set
        aln = np.asarray(rec["aln_pos"], dtype=np.int64) if "aln_pos" in rec else None  # v4 per-candidate
        return SubstItem(seq=seq, pos=pos, ref_id=ref, var_id=var, observed=int(rec["observed"]),
                         group=gi, group_name=str(g), effect=eff, soft=soft, mu_type=mu_type, role=role,
                         orf_dna=rec.get("orf_dna"), n_branch_subs=int(rec.get("n_branch_subs", 1)),
                         terminal=bool(rec.get("terminal", False)), split=str(rec.get("split", "")), aln_pos=aln)

    def _parse_substitutions(self, rec: dict) -> SubstItem:
        """Compact substitutions.jsonl: enumerate the parent's 3L single-nt candidates from ``orf_nt`` and
        locate the observed sub (``sub_nt`` = ``<ref><1-based-nt-pos><alt>``). Yields the same SubstItem as
        the v4 path (parent + full candidate set + observed index + mu_type/role + orf_dna)."""
        orf_nt, orf_aa = rec["orf_nt"], rec["orf_aa"]
        cand_pos, cand_alt, mu_type, role, keymap = enumerate_nt_candidates(orf_nt)
        sub = rec["sub_nt"]
        ref_b, alt_b, onuc = sub[0], sub[-1], int(sub[1:-1]) - 1       # 1-based -> 0-based ORF-nt index
        if orf_nt[onuc] != ref_b:
            raise ValueError(f"sub_nt {sub}: ref {ref_b} != orf_nt[{onuc}]={orf_nt[onuc]}")
        if (onuc, alt_b) not in keymap:
            raise ValueError(f"sub_nt {sub} is not a single-nt move off the parent ORF")
        observed = keymap[(onuc, alt_b)]
        if self.alphabet == "aa":
            if int(role[observed]) != 0:                         # synonymous / nonsense: no AA-level event
                return None
            return self._aa_item(rec, orf_aa, int(cand_pos[observed]), cand_alt[observed])
        pos = np.asarray(cand_pos, dtype=np.int64)
        ref = np.array([self.aa_to_id[orf_aa[k]] for k in cand_pos], dtype=np.int64)
        var = np.array([self.aa_to_id[a] for a in cand_alt], dtype=np.int64)  # syn/nonsense: alt==ref
        g = rec.get("group", 0)
        gi = self.group_map.setdefault(g, len(self.group_map)) if isinstance(g, str) else int(g)
        # No per-candidate alignment columns here. `sub_aa_aln_pos` is the root/reference-frame codon index
        # of ONE analysis's alignment — coherent across that tree's parents but incoherent across pooled
        # corpora — so it does not belong on the analysis-agnostic primitive. The site-forecast panel
        # reconstructs residue->column maps at figure time from the chosen analysis's auspice (joined by
        # parent_id); aln_pos stays None and eval-card skips that panel (see eval.card.site_forecast).
        return SubstItem(seq=orf_aa, pos=pos, ref_id=ref, var_id=var, observed=int(observed),
                         group=gi, group_name=str(g), mu_type=np.asarray(mu_type, dtype=np.int64),
                         role=np.asarray(role, dtype=np.int64), orf_dna=orf_nt,
                         n_branch_subs=int(rec.get("n_branch_subs", 1)), terminal=bool(rec.get("terminal", False)),
                         split=str(rec.get("split", "")), aln_pos=None)

    def _aa_item(self, rec: dict, orf_aa: str, k: int, alt: str) -> SubstItem:
        """The amino-acid-only view of one nonsynonymous record: all 19*L single-AA changes of ``orf_aa``
        (position-major, alternatives in ``AA`` order — the order of ``all_single_aa_candidates``), observed =
        the change at residue ``k`` to ``alt``. No mu_type (so mu = 1); role is all-nonsynonymous; ``orf_dna`` is
        kept only as the parent's identity (the DFE card dedups parents by it)."""
        bad = set(orf_aa) - set(AA)
        if bad:
            raise ValueError(f"alphabet='aa' needs a standard-AA parent; got {sorted(bad)}")
        n = len(orf_aa)
        ref_aa = orf_aa[k]
        sub_aa = rec.get("sub_aa")                                   # e.g. "K27E" (1-based residue)
        if sub_aa and sub_aa != f"{ref_aa}{k + 1}{alt}":
            raise ValueError(f"sub_nt {rec['sub_nt']} implies {ref_aa}{k + 1}{alt}, but sub_aa is {sub_aa}")
        j = AA.index(alt) - (AA.index(alt) > AA.index(ref_aa))     # rank of alt among the 19 alternatives
        pos = np.repeat(np.arange(n, dtype=np.int64), 19)
        ref = np.repeat(np.array([self.aa_to_id[a] for a in orf_aa], dtype=np.int64), 19)
        var = np.concatenate([self._alt_ids[a] for a in orf_aa])
        g = rec.get("group", 0)
        gi = self.group_map.setdefault(g, len(self.group_map)) if isinstance(g, str) else int(g)
        return SubstItem(seq=orf_aa, pos=pos, ref_id=ref, var_id=var, observed=19 * k + j,
                         group=gi, group_name=str(g), mu_type=None, role=np.zeros(19 * n, dtype=np.int64),
                         orf_dna=rec["orf_nt"], n_branch_subs=int(rec.get("n_branch_subs", 1)),
                         terminal=bool(rec.get("terminal", False)), split=str(rec.get("split", "")), aln_pos=None)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> SubstItem:
        return self.items[i]


def collate_substitutions(items: list[SubstItem], tokenizer) -> SubstBatch:
    """Tokenize parents (padded) and pad candidate arrays; map residue pos -> token pos via the leading
    special-token count."""
    enc = tokenizer([it.seq for it in items], return_tensors="pt", padding=True)
    # leading specials (e.g. CLS) before the first residue, from the special-tokens mask of row 0
    smask = tokenizer.get_special_tokens_mask(enc["input_ids"][0].tolist(), already_has_special_tokens=True)
    lead = 0
    for s in smask:
        if s == 1:
            lead += 1
        else:
            break
    C = max(len(it.pos) for it in items)
    B = len(items)
    pos = torch.zeros(B, C, dtype=torch.long)
    ref = torch.zeros(B, C, dtype=torch.long)
    var = torch.zeros(B, C, dtype=torch.long)
    valid = torch.zeros(B, C, dtype=torch.bool)
    target = torch.zeros(B, dtype=torch.long)
    group = torch.zeros(B, dtype=torch.long)
    has_soft = any(it.soft is not None for it in items)
    soft_t = torch.zeros(B, C, dtype=torch.float32) if has_soft else None
    has_mu = any(it.mu_type is not None for it in items)
    mu_t = torch.zeros(B, C, dtype=torch.long) if has_mu else None
    has_role = any(it.role is not None for it in items)               # alphabet="aa": role without mu_type
    role_t = torch.zeros(B, C, dtype=torch.long) if has_role else None  # 0 = nonsyn on pads (masked by valid)
    for b, it in enumerate(items):
        c = len(it.pos)
        pos[b, :c] = torch.from_numpy(it.pos) + lead        # residue -> token space
        ref[b, :c] = torch.from_numpy(it.ref_id)
        var[b, :c] = torch.from_numpy(it.var_id)
        valid[b, :c] = True
        target[b] = it.observed
        group[b] = it.group
        if soft_t is not None and it.soft is not None:
            soft_t[b, :len(it.soft)] = torch.from_numpy(it.soft)
        if mu_t is not None and it.mu_type is not None:
            mu_t[b, :c] = torch.from_numpy(it.mu_type)
        if role_t is not None and it.role is not None:
            role_t[b, :c] = torch.from_numpy(it.role)
    dna_ids = dna_mask = None                                # parent ORF nucleotides for the contextual mu head
    if any(it.orf_dna is not None for it in items):
        Ld = max(len(it.orf_dna) for it in items if it.orf_dna is not None)
        dna_ids = torch.full((B, Ld), _DNA_PAD, dtype=torch.long)
        dna_mask = torch.zeros(B, Ld, dtype=torch.bool)
        for b, it in enumerate(items):
            if it.orf_dna is not None:
                ids = torch.tensor([_DNA_MAP[ch] for ch in it.orf_dna], dtype=torch.long)
                dna_ids[b, :len(ids)] = ids
                dna_mask[b, :len(ids)] = True
    return SubstBatch(enc["input_ids"], enc["attention_mask"], pos, ref, var, target, valid, group, soft_t,
                      mu_type=mu_t, role=role_t, dna_ids=dna_ids, dna_mask=dna_mask)
