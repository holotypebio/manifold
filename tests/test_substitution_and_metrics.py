import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from manifold.eval import metrics
from manifold.losses.substitution import co_loss, substitution_log_odds


def test_substitution_log_odds_gather():
    # 1 batch, L=3, V=4; logprobs known -> ell = logp[pos, var] - logp[pos, ref]
    logp = torch.log_softmax(torch.arange(12, dtype=torch.float).reshape(1, 3, 4), dim=-1)
    pos = torch.tensor([[0, 2]])
    ref = torch.tensor([[0, 1]])
    var = torch.tensor([[3, 2]])
    ell = substitution_log_odds(logp, pos, ref, var)
    assert ell.shape == (1, 2)
    exp0 = float(logp[0, 0, 3] - logp[0, 0, 0])
    exp1 = float(logp[0, 2, 2] - logp[0, 2, 1])
    assert abs(float(ell[0, 0]) - exp0) < 1e-6
    assert abs(float(ell[0, 1]) - exp1) < 1e-6


def test_co_loss_weighting():
    m, s = torch.tensor(2.0), torch.tensor(4.0)
    assert abs(float(co_loss(m, s, 0.0)) - 2.0) < 1e-6      # pure MLM
    assert abs(float(co_loss(m, s, 1.0)) - 4.0) < 1e-6      # pure substitution
    assert abs(float(co_loss(m, s, 0.25)) - (0.75 * 2 + 0.25 * 4)) < 1e-6


def test_metrics():
    p = np.array([0.6, 0.3, 0.1])
    assert metrics.rank_quantile(p, 0) < metrics.rank_quantile(p, 2)     # top pick lower
    assert metrics.info_gain(p, 0) > metrics.info_gain(p, 2)
    # spearman of a monotone pair is 1
    x = np.array([1.0, 2.0, 3.0, 4.0]); y = np.array([10.0, 20.0, 25.0, 40.0])
    assert abs(metrics.spearman(x, y) - 1.0) < 1e-9
    assert abs(metrics.spearman(x, -y) + 1.0) < 1e-9


def test_dfe_summary():
    d = metrics.dfe_summary([-2.0, -1.0, 0.5, 3.0, float("nan"), float("inf")])   # non-finite dropped
    assert d["n"] == 4
    assert abs(d["mean"] - 0.125) < 1e-12
    assert abs(d["median"] - (-0.25)) < 1e-12
    assert abs(d["fpos"] - 0.5) < 1e-12
    e = metrics.dfe_summary([])
    assert e["n"] == 0 and np.isnan(e["mean"]) and np.isnan(e["median"]) and np.isnan(e["fpos"])


def test_aggregate():
    rows = [{"info_gain": 1.0, "rank_quantile": 0.1, "spearman": 0.5},
            {"info_gain": 3.0, "rank_quantile": 0.3, "spearman": 0.7}]
    agg = metrics.aggregate(rows)
    assert abs(agg["info_gain"]["mean"] - 2.0) < 1e-9
    assert agg["n_groups"] == 2


AA20 = "ACDEFGHIKLMNPQRSTVWY"


def test_aa_cell_matches_the_enumeration_order():
    # the grid is position-major: residue k occupies [19k, 19k+19), its 19 alternatives in alphabet order
    # with the reference skipped -- exactly how all_single_aa_candidates enumerates them
    for k in (0, 3):
        for ref in ("A", "M", "Y"):
            alts = [a for a in AA20 if a != ref]
            cells = metrics.aa_cell([k] * 19, [AA20.index(ref)] * 19, [AA20.index(a) for a in alts])
            assert list(cells) == list(range(19 * k, 19 * k + 19))


def test_aa_cell_rejects_a_synonymous_candidate():
    import pytest
    with pytest.raises(ValueError):
        metrics.aa_cell([0], [AA20.index("A")], [AA20.index("A")])


def test_aa_marginal_sums_codon_paths_to_one_amino_acid():
    # CAT (His) -> CAA and CAG both give Gln: one amino-acid cell, two nucleotide paths, probabilities summed
    ref = AA20.index("H")
    gln, leu = AA20.index("Q"), AA20.index("L")
    cell = metrics.aa_cell([0, 0, 0], [ref] * 3, [gln, gln, leu])
    p = np.array([0.2, 0.3, 0.5])
    grid = metrics.aa_marginal(p, cell, 1)
    assert grid.shape == (19,)
    assert abs(grid.sum() - 1.0) < 1e-12
    assert abs(grid[cell[0]] - 0.5) < 1e-12                  # 0.2 + 0.3, the two paths to Gln
    assert abs(grid[cell[2]] - 0.5) < 1e-12
    assert (grid == 0).sum() == 17                           # the rest of the grid is unreachable
    # merging can only help: the summed cell beats either path on its own
    assert metrics.info_gain(grid, cell[0]) > metrics.info_gain(p / p.sum(), 0)


def test_aa_marginal_baseline_is_the_whole_grid():
    # a flat distribution over the reachable candidates still scores against 19*L, so the "genetic code
    # alone" offset is log(19L) - log(#reachable cells)
    cell = metrics.aa_cell([0, 1, 1], [0, 0, 0], [1, 2, 3])
    grid = metrics.aa_marginal(np.ones(3), cell, 2)
    assert abs(metrics.info_gain(grid, int(cell[0])) - np.log(19 * 2 / 3)) < 1e-9
