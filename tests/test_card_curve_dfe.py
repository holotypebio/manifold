"""CardCurveCallback DFE fields: gamma = kappa_g * ell[observed] over the observed-nonsyn fixations.

Uses a tiny deterministic fake trunk + tokenizer (no ESM-C download) and checks the callback's gammas against an
independent recomputation of the same log-odds, plus the JSONL record the callback writes.
"""
import json
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from torch import nn

from manifold.data.substitution_data import SubstItem
from manifold.train_native.callbacks import CardCurveCallback

AA = "ACDEFGHIKLMNPQRSTVWY"
CLS, PAD, EOS = 0, 1, 2
VOCAB = {a: i + 4 for i, a in enumerate(AA)}
V = len(VOCAB) + 4


class FakeTok:
    def __call__(self, seqs, return_tensors="pt", padding=True):
        rows = [[CLS] + [VOCAB[a] for a in s] + [EOS] for s in seqs]
        T = max(map(len, rows))
        ids = torch.full((len(rows), T), PAD, dtype=torch.long)
        att = torch.zeros(len(rows), T, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r)
            att[i, :len(r)] = 1
        return {"input_ids": ids, "attention_mask": att}

    def get_special_tokens_mask(self, ids, already_has_special_tokens=True):
        return [1 if t in (CLS, PAD, EOS) else 0 for t in ids]


class FakeTrunk(nn.Module):
    """logits[b, t] = W[token] + 0.3 * t: depends on token identity and position, not on padding."""

    def __init__(self):
        super().__init__()
        self.W = nn.Parameter(torch.randn(V, V, generator=torch.Generator().manual_seed(0)))
        self.tokenizer = FakeTok()

    def forward(self, input_ids, attention_mask=None, group=None):
        t = torch.arange(input_ids.shape[1], dtype=torch.float).view(1, -1, 1)
        return self.W[input_ids] + 0.3 * t


class FakeReadout(nn.Module):
    def __init__(self, kappas):
        super().__init__()
        self.log_kappa = nn.Parameter(torch.log(torch.tensor(kappas)))

    def kappa(self, group=None):
        return self.log_kappa.exp()

    def prob(self, ell, mu=None, valid=None, group=None):
        g = (self.kappa()[group].unsqueeze(-1) * ell).masked_fill(~valid, float("-inf"))
        return torch.softmax(g, dim=-1)


class FakeModel(nn.Module):
    def __init__(self, kappas=(0.8, 1.3)):
        super().__init__()
        self.trunk = FakeTrunk()
        self.readout = FakeReadout(list(kappas))

    def _mu(self, mu_type, dna_ids, dna_mask):
        return None


def _item(seq, pos, alt, role, observed, group):
    pos = np.asarray(pos, dtype=np.int64)
    ref = np.array([VOCAB[seq[p]] for p in pos], dtype=np.int64)
    var = np.array([VOCAB[a] for a in alt], dtype=np.int64)
    return SubstItem(seq=seq, pos=pos, ref_id=ref, var_id=var, observed=observed, group=group,
                     role=np.asarray(role, dtype=np.int64), mu_type=np.zeros(len(pos), dtype=np.int64))


def _items():
    #             seq        cand pos       alt AA (syn: alt == ref)   role               obs  group
    return [_item("ACDEFG", [0, 1, 2, 3], ["W", "C", "Y", "K"], [0, -1, 0, 0], 0, 0),   # nonsyn fixed
            _item("MKTAYL", [1, 2, 4],    ["R", "T", "H"],      [0, -1, 0],    2, 1),   # nonsyn fixed
            _item("GHIKLM", [0, 2, 3],    ["P", "I", "Q"],      [0, -1, 0],    1, 0)]   # synonymous fixed


@torch.no_grad()
def _expected_gamma(model, it):
    ids = model.trunk.tokenizer([it.seq])["input_ids"]
    logp = torch.log_softmax(model.trunk(ids).float(), dim=-1)[0]
    o, tok = it.observed, int(it.pos[it.observed]) + 1           # +1 = leading CLS
    ell = float(logp[tok, int(it.var_id[o])] - logp[tok, int(it.ref_id[o])])
    return float(model.readout.kappa()[it.group]) * ell


def test_dfe_split_matches_independent_gamma():
    model = FakeModel()
    items = _items()
    cb = CardCurveCallback(model, {"g0": 0, "g1": 1}, items, items, out_path="/dev/null", batch_size=2)
    pooled, per_group = cb._dfe_split(cb._dfe_test)
    exp = [_expected_gamma(model, it) for it in items[:2]]      # the synonymous fixation is excluded
    assert pooled["n"] == 2
    assert abs(pooled["mean"] - np.mean(exp)) < 1e-5
    assert abs(per_group[0]["median"] - exp[0]) < 1e-5          # group-0 row uses kappa_0
    assert abs(per_group[1]["median"] - exp[1]) < 1e-5          # group-1 row uses kappa_1


def test_run_writes_dfe_fields(tmp_path):
    model = FakeModel()
    items = _items()
    out = tmp_path / "card_curve.jsonl"
    cb = CardCurveCallback(model, {"g0": 0, "g1": 1}, items, items, out_path=str(out), batch_size=2)
    cb._run(0, True)
    rec = json.loads(out.read_text().strip())
    for split in ("train", "test"):
        for k in ("mean", "median", "fpos", "n"):
            assert f"{split}_dfe_{k}" in rec
    assert rec["test_dfe_n"] == 2 and rec["train_dfe_n"] == 2
    assert abs(rec["gap_dfe_median"]) < 1e-9                    # train == test items here
    assert set(rec["by_group"]) == {"g0", "g1"} and "test_dfe_median" in rec["by_group"]["g1"]
    for split in ("train", "test"):                            # per-gene DFE carries its own count
        assert f"{split}_dfe_n" in rec["by_group"]["g1"]


def test_dfe_train_limit_subsamples_nonsyn_fixations():
    model = FakeModel()
    items = _items() * 5                                         # 10 nonsyn + 5 syn fixations
    cb = CardCurveCallback(model, {"g0": 0, "g1": 1}, items, items, out_path="/dev/null", dfe_train_limit=4)
    assert len(cb._dfe_train) == 4
    assert all(int(it.role[it.observed]) == 0 for it in cb._dfe_train)
    assert len(cb._dfe_test) == 10                               # held-out side keeps every nonsyn fixation


def _aa_items():
    """The amino-acid arm's view: every single-AA change of the parent, all nonsynonymous, no mu_type."""
    out = []
    for seq, k, alt in (("ACDEFG", 1, "W"), ("MKTAYL", 4, "R")):
        alts = [a for a in AA if a != seq[k]]
        pos = np.repeat(np.arange(len(seq)), 19)
        ref = np.array([VOCAB[seq[p]] for p in pos], dtype=np.int64)
        var = np.concatenate([[VOCAB[a] for a in AA if a != r] for r in seq])
        out.append(SubstItem(seq=seq, pos=pos, ref_id=ref, var_id=var,
                             observed=19 * k + alts.index(alt), group=0,
                             role=np.zeros(19 * len(seq), dtype=np.int64), mu_type=None))
    return out


def test_card_curve_runs_on_amino_acid_items(tmp_path):
    # alphabet="aa": the collator gets role but no mu_type, and there are no synonymous fixations at all
    model = FakeModel()
    items = _aa_items()
    out = tmp_path / "card_curve.jsonl"
    cb = CardCurveCallback(model, {"g0": 0}, items, items, out_path=str(out), batch_size=2)
    cb._run(0, True)
    rec = json.loads(out.read_text().strip())
    assert rec["test_syn_ig"] is None and rec["train_syn_ig"] is None     # no syn rows -> no number, not NaN
    assert np.isfinite(rec["test_nonsyn_ig"]) and np.isfinite(rec["test_all_ig"])
    assert abs(rec["test_nonsyn_ig"] - rec["test_all_ig"]) < 1e-6         # the pool IS the nonsyn pool
    assert rec["test_dfe_n"] == 2                                          # both fixations are nonsynonymous
