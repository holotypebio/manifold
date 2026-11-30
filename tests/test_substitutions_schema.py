"""The compact substitutions.jsonl schema (parent + one observed sub; candidates derived from orf_nt).

Covers the genetic-code enumeration and SubstitutionDataset's `_parse_substitutions` branch — network-free,
a stub PLM supplies the aa->id map so no ESM-C load is needed.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from manifold.data.genetic_code import MUT_ORDER, enumerate_nt_candidates, translate  # noqa: E402
from manifold.data.substitution_data import SubstitutionDataset  # noqa: E402

AA20 = "ACDEFGHIKLMNPQRSTVWY"


class _StubPLM:
    aa_to_id = {c: 5 + i for i, c in enumerate(AA20)}


def test_enumerate_counts_and_coding():
    orf = "ATGGCC"                                   # M A
    assert translate(orf) == "MA"
    pos, alt, mu, role, keymap = enumerate_nt_candidates(orf)
    assert len(pos) == 9 * 2                          # 3 codon-positions x 3 alt bases per residue
    # G(idx3)->A gives codon ACC = Thr: nonsyn, mu_type "GA", keyed by (orf-nt-index, alt base)
    c = keymap[(3, "A")]
    assert pos[c] == 1 and role[c] == 0 and alt[c] == "T"
    assert MUT_ORDER[mu[c]] == "GA"
    # C(idx5)->A gives codon GCA = Ala: synonymous, variant AA recorded as the reference (ell=0)
    c2 = keymap[(5, "A")]
    assert role[c2] == -1 and alt[c2] == "A"


def test_dataset_parses_substitutions_record(tmp_path):
    rec = {"orf_nt": "ATGGCC", "orf_aa": "MA", "sub_nt": "G4A", "sub_aa": "A2T",
           "sub_aa_aln_pos": 2, "role": "nonsynonymous", "n_branch_subs": 1,
           "terminal": False, "split": "train", "group": "g"}
    p = tmp_path / "subs.jsonl"
    p.write_text(json.dumps(rec) + "\n")

    ds = SubstitutionDataset(str(p), _StubPLM(), group_map={})
    assert len(ds) == 1
    it = ds.items[0]
    assert it.seq == "MA" and it.orf_dna == "ATGGCC"
    assert len(it.pos) == 18 and it.mu_type is not None and it.role is not None
    t = it.observed
    inv = {v: k for k, v in _StubPLM.aa_to_id.items()}
    assert int(it.pos[t]) == 1                        # residue 2 (0-based 1)
    assert inv[int(it.ref_id[t])] == "A"             # ref AA
    assert inv[int(it.var_id[t])] == "T"             # variant AA (nonsyn)
    assert int(it.role[t]) == 0                       # nonsynonymous
    assert MUT_ORDER[int(it.mu_type[t])] == "GA"
    assert it.group_name == "g"
    assert it.n_branch_subs == 1 and it.terminal is False and it.split == "train"
    assert it.aln_pos is None            # substitutions columns are analysis-scoped; mapped at figure time


def test_sub_nt_ref_mismatch_raises(tmp_path):
    rec = {"orf_nt": "ATGGCC", "orf_aa": "MA", "sub_nt": "A4C", "sub_aa": "A2P",  # orf_nt[3] is G, not A
           "role": "nonsynonymous", "split": "train", "group": "g"}
    p = tmp_path / "bad.jsonl"
    p.write_text(json.dumps(rec) + "\n")
    import pytest
    with pytest.raises(ValueError):
        SubstitutionDataset(str(p), _StubPLM(), group_map={})


def _two_record_corpus(tmp_path):
    """One nonsynonymous and one synonymous record off the same parent (M A), in that order."""
    base = {"orf_nt": "ATGGCC", "orf_aa": "MA", "n_branch_subs": 1, "terminal": False,
            "split": "train", "group": "g"}
    ns = dict(base, sub_nt="G4A", sub_aa="A2T", role="nonsynonymous")      # GCC -> ACC: Ala2Thr
    syn = dict(base, sub_nt="C6A", role="synonymous")                      # GCC -> GCA: still Ala
    p = tmp_path / "subs.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in (ns, syn)))
    return str(p)


def test_aa_mode_keeps_nonsyn_records_on_the_19L_grid(tmp_path):
    path = _two_record_corpus(tmp_path)
    ds = SubstitutionDataset(path, _StubPLM(), group_map={}, alphabet="aa")
    assert len(ds) == 1                               # the synonymous record has no amino-acid-level event
    it = ds.items[0]
    assert it.rec == 0                                # ...and `rec` still indexes into the split
    assert it.seq == "MA" and it.orf_dna == "ATGGCC"  # the parent protein; orf_dna is the DFE dedup key
    assert len(it.pos) == 19 * 2                      # every single-AA change of a 2-residue parent
    assert it.mu_type is None                         # no codons -> no mutation spectrum (mu = 1)
    assert it.role is not None and not it.role.any()  # every candidate is nonsynonymous
    inv = {v: k for k, v in _StubPLM.aa_to_id.items()}
    t = it.observed
    assert int(it.pos[t]) == 1 and inv[int(it.ref_id[t])] == "A" and inv[int(it.var_id[t])] == "T"
    assert f"{inv[int(it.ref_id[t])]}{int(it.pos[t]) + 1}{inv[int(it.var_id[t])]}" == "A2T"   # == sub_aa
    # position-major, alternatives in alphabet order with the reference skipped
    assert [int(p) for p in it.pos[:19]] == [0] * 19
    assert [inv[int(v)] for v in it.var_id[19:]] == [a for a in AA20 if a != "A"]


def test_rec_indexes_the_split_in_both_alphabets(tmp_path):
    path = _two_record_corpus(tmp_path)
    nt = SubstitutionDataset(path, _StubPLM(), group_map={}, alphabet="nt").items
    aa = SubstitutionDataset(path, _StubPLM(), group_map={}, alphabet="aa").items
    assert [it.rec for it in nt] == [0, 1]            # one row per record, in corpus order
    assert [it.rec for it in aa] == [0]               # the kept subset keeps the nt-mode index
    assert aa[0].rec == nt[0].rec                     # ...so per-record scores join across arms


def test_unknown_alphabet_raises(tmp_path):
    import pytest
    path = _two_record_corpus(tmp_path)
    with pytest.raises(ValueError):
        SubstitutionDataset(path, _StubPLM(), group_map={}, alphabet="codon")
