"""Eval primitives for the single-substitution distribution — pure NumPy, nats throughout.

Metrics, all computable by any model that emits a distribution ``P`` over the C candidates plus the
observed candidate index (so the card is cross-architecture comparable):

  info_gain      mean_i [ log P(observed_i) - log(1/C) ]        nats above the uniform null      (higher ↑)
  rank_quantile  median_i rank(observed_i) / C                  0 = top pick, ~0.5 = chance        (lower ↓)
  hit_rate@q     mean_i 1[observed_i in model's top-q%]         antiGen next-mutation recall       (higher ↑)
  spearman       Spearman(score, true_effect) over candidates   readout-free ranking quality      (higher ↑)

Plus ``dfe_summary``: location of a distribution of fitness effects, i.e. the scaled selective coefficients
γ = κ·ℓ of observed fixations (needs the model's γ, not just ``P``), and ``aa_cell`` / ``aa_marginal``, which
project a nucleotide-candidate ``P`` onto the 19·L grid of single amino-acid changes so that a codon-level and
an amino-acid-level model are scored against the same denominator.
"""
from __future__ import annotations

import numpy as np

_FLOOR = 1e-30


def info_gain(p: np.ndarray, target: int) -> float:
    """log P(target) - log(1/C), in nats above uniform (C = len(p))."""
    p = np.asarray(p, dtype=float)
    return float(np.log(max(p[target], _FLOOR)) - np.log(1.0 / len(p)))


def rank_quantile(p: np.ndarray, target: int) -> float:
    """Midrank of the observed candidate in descending-probability order, divided by C (in (0, 1])."""
    p = np.asarray(p, dtype=float)
    po = p[target]
    rank = float((p > po).sum()) + (float((p == po).sum()) + 1.0) / 2.0
    return rank / len(p)


def aa_cell(pos, ref_aa, alt_aa) -> np.ndarray:
    """Cell index in the 19*L grid of single amino-acid changes: position-major, the 19 alternatives of each
    residue in alphabet order with the reference skipped (the order ``all_single_aa_candidates`` enumerates).
    ``ref_aa``/``alt_aa`` are indices into the 20-letter alphabet, and alt must differ from ref — a synonymous
    nucleotide candidate has no amino-acid cell."""
    pos = np.asarray(pos, dtype=np.int64)
    ref_aa = np.asarray(ref_aa, dtype=np.int64)
    alt_aa = np.asarray(alt_aa, dtype=np.int64)
    if np.any(alt_aa == ref_aa):
        raise ValueError("aa_cell needs alt != ref (a synonymous candidate has no amino-acid cell)")
    return 19 * pos + alt_aa - (alt_aa > ref_aa)


def aa_marginal(p: np.ndarray, cell: np.ndarray, n_res: int) -> np.ndarray:
    """Sum candidate probabilities onto the 19*L amino-acid grid (``cell`` = each candidate's cell index, from
    ``aa_cell``) and renormalize. Cells no candidate reaches stay at 0: off one parent codon, one nucleotide
    change reaches only a few of the 19 alternatives. Scoring the result with ``info_gain`` / ``rank_quantile``
    puts a nucleotide-level and an amino-acid-level model on the one 19*L baseline."""
    grid = np.zeros(19 * int(n_res))
    np.add.at(grid, np.asarray(cell, dtype=np.int64), np.asarray(p, dtype=float))
    return grid / max(float(grid.sum()), _FLOOR)


HIT_QTILES = (0.1, 0.2, 0.5)                      # top-q fractions reported (antiGen sweeps 0.1..0.9)


def hit_rate(p: np.ndarray, target: int, q: float) -> float:
    """antiGen's quantile hit-rate ("next-mutation recall") for ONE keyframe, at top-q.

    Fraction of the observed mutation that falls in the model's top-q fraction of candidate scores,
    with antiGen's deterministic fractional tie-breaking (eval_utils.compute_hit_rate): select exactly
    q*C cells — all strictly above the (1-q)-quantile boundary, plus the expected share of the tied
    boundary block. Returns 1.0 (observed strictly inside top-q), the tie fraction, or 0.0. Averaged
    over keyframes this is the recall curve; it is exactly the CDF of ``rank_quantile`` at q.
    """
    p = np.asarray(p, dtype=float)
    n = len(p)
    n_needed = q * n
    vb = np.quantile(p, 1.0 - q, method="lower")           # boundary value (interpolation='lower')
    above = p > vb
    at = p == vb
    n_above = float(above.sum())
    n_at = max(float(at.sum()), 1.0)
    frac = min(max((n_needed - n_above) / n_at, 0.0), 1.0)
    return 1.0 if above[target] else (frac if at[target] else 0.0)


def precision_at_q(scores: np.ndarray, emerged: np.ndarray, q: float):
    """antiGen's variant-emergence ("PSSM precision") for one score map: of the top-q fraction of cells,
    the (fractional) count that are "emerged" and the count selected. Aggregate precision = sum(n_em)/sum(n_sel)
    across score maps. ``emerged`` (N,) bool marks cells that recurrently occurred in the future/lineage."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores); need = q * n
    vb = np.quantile(scores, 1.0 - q, method="lower")
    above = scores > vb; at = scores == vb
    na = float(above.sum()); nat = max(float(at.sum()), 1.0)
    frac = min(max((need - na) / nat, 0.0), 1.0)
    n_sel = na + frac * nat
    n_em = float((above & emerged).sum()) + frac * float((at & emerged).sum())
    return n_em, n_sel


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation over the finite entries of (x, y). NaN if < 3 usable points."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return float("nan")
    xr = _rankdata(x[m])
    yr = _rankdata(y[m])
    xr = xr - xr.mean()
    yr = yr - yr.mean()
    denom = np.sqrt((xr * xr).sum() * (yr * yr).sum())
    return float((xr * yr).sum() / denom) if denom > 0 else float("nan")


def dfe_summary(gamma) -> dict:
    """Mean, median, fraction beneficial (γ > 0) and count of a DFE, over the finite entries of ``gamma``.
    Stats are NaN (n = 0) when nothing is finite."""
    g = np.asarray(gamma, dtype=float).ravel()
    g = g[np.isfinite(g)]
    if not len(g):
        return {"mean": float("nan"), "median": float("nan"), "fpos": float("nan"), "n": 0}
    return {"mean": float(g.mean()), "median": float(np.median(g)), "fpos": float((g > 0).mean()),
            "n": int(len(g))}


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Average ranks (ties -> midrank), matching scipy.stats.rankdata's default."""
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1)
    # average tied groups
    _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    return (sums / counts)[inv]


def aggregate(rows: list[dict]) -> dict:
    """Mean +/- sd of each metric across per-group rows (each a dict of metric -> value)."""
    keys = ("info_gain", "rank_quantile", "spearman") + tuple(f"hit_rate@{q}" for q in HIT_QTILES)
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows if k in r], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = {"mean": float(vals.mean()) if len(vals) else float("nan"),
                  "sd": float(vals.std()) if len(vals) else float("nan"), "n": int(len(vals))}
    out["n_groups"] = len(rows)
    return out
