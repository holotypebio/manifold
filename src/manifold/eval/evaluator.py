"""Evaluate a trunk on substitution data: score each keyframe's candidates through the fixation readout
and report the three metrics, optionally split into arms (e.g. train / held-out).

The trunk is anything with ``log_probs(sequences) -> (B, L, V)`` (see ``manifold.models.plm.PLM``). The
substitution scoring and readout are shared with training, so eval and the loss measure the same quantity.
"""
from __future__ import annotations

import numpy as np
import torch

from ..losses.readout import KappaReadout
from ..losses.substitution import substitution_log_odds
from . import metrics


def load_trunk(ck: dict):
    """Reconstruct a trunk from a checkpoint dict (any kind) + return its group_map. Mirrors the trainer's
    model registry: 'small' -> SmallTrunk, 'esmc' -> ESMCConditionedPLM, else HF (conditioned or plain)."""
    kind, name = ck.get("kind", "hf"), ck["plm_name"]
    sd = {k[len("plm."):]: v for k, v in ck["model"].items() if k.startswith("plm.")}
    if kind == "small" or name == "small":
        from ..models.small_mlm import SmallTrunk
        trunk = SmallTrunk(ck["n_groups"], dim_z=ck.get("dim_z", 16), d_model=ck.get("d_model", 256),
                           n_layers=ck.get("n_layers", 6), n_heads=ck.get("n_heads", 4),
                           mlp_ratio=ck.get("mlp_ratio", 4), seq_len=ck.get("seq_len", 18),
                           pin_z=ck.get("pin_z", False))
    elif kind == "esmc" or name.startswith("esmc"):
        from ..models.esmc import ESMCConditionedPLM
        trunk = ESMCConditionedPLM(name, ck["n_groups"], dim_z=ck.get("dim_z", 32))
    elif ck.get("conditioned"):
        from ..models import ConditionedPLM
        trunk = ConditionedPLM(name, ck["n_groups"], dim_z=ck.get("dim_z", 32),
                               trust_remote_code=ck.get("trust_remote_code", False))
    else:
        from ..models import build_plm
        trunk = build_plm(name, trust_remote_code=ck.get("trust_remote_code", False))
    trunk.load_state_dict(sd, strict=False)
    return trunk, ck.get("group_map", {})


@torch.no_grad()
def score_keyframe(plm, readout: KappaReadout, seq: str, cand, *, group=None, device=None,
                   true_effect: np.ndarray | None = None) -> dict:
    """Score one parent ``seq`` and its candidate substitutions ``cand`` (a SubstItem-like record with
    pos/ref_id/var_id arrays and an ``observed`` index). Returns per-keyframe info_gain / rank_q / spearman.

    ``group`` conditions the trunk (int trained-group index, or None for the mean-z fallback on a held-out
    group); ``true_effect`` (C,) optional ground-truth fitness effect per candidate (Spearman arm).
    """
    logp = plm.log_probs([seq], group=group, device=device)          # (1, L, V)
    pos = torch.as_tensor(cand.pos, device=logp.device).unsqueeze(0)
    ref = torch.as_tensor(cand.ref_id, device=logp.device).unsqueeze(0)
    var = torch.as_tensor(cand.var_id, device=logp.device).unsqueeze(0)
    ell = substitution_log_odds(logp, pos, ref, var)                 # (1, C)
    P = readout.prob(ell).squeeze(0).cpu().numpy()                   # (C,)
    ell_np = ell.squeeze(0).cpu().numpy()
    out = {"info_gain": metrics.info_gain(P, cand.observed),
           "rank_quantile": metrics.rank_quantile(P, cand.observed),
           "spearman": float("nan")}
    for q in metrics.HIT_QTILES:                                       # antiGen next-mutation recall @ top-q
        out[f"hit_rate@{q}"] = metrics.hit_rate(P, cand.observed, q)
    if true_effect is not None:
        out["spearman"] = metrics.spearman(ell_np, np.asarray(true_effect, dtype=float))
    return out


@torch.no_grad()
def fit_kappa(plm, seqs, cands, *, groups=None, device=None, lo=1e-3, hi=20.0, grid=40) -> KappaReadout:
    """Calibrate a single kappa on a fit set by minimizing the mean substitution NLL (deterministic 1-D
    log-grid search + local refine). No fold / ground truth needed — only the observed candidates."""
    ells, targets = [], []
    groups = groups if groups is not None else [None] * len(seqs)
    for seq, c, g in zip(seqs, cands, groups):
        logp = plm.log_probs([seq], group=g, device=device)
        pos = torch.as_tensor(c.pos, device=logp.device).unsqueeze(0)
        ref = torch.as_tensor(c.ref_id, device=logp.device).unsqueeze(0)
        var = torch.as_tensor(c.var_id, device=logp.device).unsqueeze(0)
        ells.append(substitution_log_odds(logp, pos, ref, var).squeeze(0).cpu())
        targets.append(int(c.observed))
    import math

    from ..losses.readout import log_phi

    def nll(logk: float) -> float:
        k = math.exp(logk)
        tot = 0.0
        for e, t in zip(ells, targets):
            logw = log_phi(k * e)
            tot += float(-(logw[t] - torch.logsumexp(logw, dim=-1)))
        return tot / max(1, len(ells))

    xs = np.linspace(math.log(lo), math.log(hi), grid)
    best = xs[int(np.argmin([nll(x) for x in xs]))]
    for _ in range(20):                                             # golden-ish local refine
        for dx in (0.5, 0.2, 0.05):
            for cand in (best - dx, best + dx):
                if nll(cand) < nll(best):
                    best = cand
    ro = KappaReadout(kappa_init=math.exp(best))
    return ro


def report_card(plm, readout, arms: dict, *, device=None) -> dict:
    """Score several named arms. ``arms`` maps arm name -> list of (seq, cand, true_effect|None, group).
    ``group`` conditions the trunk (None = mean-z fallback). Returns ``{arm: aggregate(...)}``."""
    out = {}
    for name, items in arms.items():
        rows = [score_keyframe(plm, readout, seq, cand, group=g, device=device, true_effect=te)
                for (seq, cand, te, g) in items]
        out[name] = metrics.aggregate(rows) if rows else {}
    return out
