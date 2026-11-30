"""The substitution loss and MLM/substitution co-training objective.

Given a masked-LM trunk that emits per-position log-probabilities over the token vocabulary, the
substitution log-odds of moving position ``p`` from its reference residue ``r`` to a variant ``v`` is

    ell(p, r->v) = log p(v | context) - log p(r | context)                (a local, one-position read)

read at a single position under identical context. Off a parent there is a set of C candidate
substitutions; exactly one, ``m0``, is observed (it produced the child). The substitution loss is the
fixation-readout NLL ``-log P(m0)`` (see ``readout.KappaReadout``): a softmax cross-entropy over the C
candidates whose logit is ``log mu(m) + log phi(kappa * ell(m))``, differentiable in the trunk and kappa.

The co-training objective mixes it with the ordinary masked-LM loss by a single weight ``lam``:

    L = (1 - lam) * L_MLM + lam * L_subst

lam = 0 is pure MLM (the baseline), lam = 1 is a substitution-only trunk, and intermediate values co-train.
"""
from __future__ import annotations

import torch

from .readout import KappaReadout


def substitution_log_odds(logprobs: torch.Tensor, pos: torch.Tensor, ref_id: torch.Tensor,
                          var_id: torch.Tensor) -> torch.Tensor:
    """ell for a batch of candidate substitutions, gathered from per-position log-probs.

    ``logprobs`` (B, L, V) log p(token | context) from the trunk (log_softmax of the LM head).
    ``pos``      (B, C)     residue index of each candidate.
    ``ref_id``   (B, C)     reference token id at that position.
    ``var_id``   (B, C)     variant token id.
    Returns ell (B, C) = log p(var | .) - log p(ref | .) at each candidate's position.
    """
    B, L, V = logprobs.shape
    pos_e = pos.unsqueeze(-1).expand(-1, -1, V)                 # (B, C, V)
    at_pos = torch.gather(logprobs, 1, pos_e)                   # (B, C, V)
    lp_var = torch.gather(at_pos, 2, var_id.unsqueeze(-1)).squeeze(-1)   # (B, C)
    lp_ref = torch.gather(at_pos, 2, ref_id.unsqueeze(-1)).squeeze(-1)   # (B, C)
    return lp_var - lp_ref


def substitution_nll(logprobs: torch.Tensor, batch, readout: KappaReadout) -> torch.Tensor:
    """Mean substitution loss over a batch. ``batch`` carries pos/ref_id/var_id/target(/mu/valid/group).

    ``batch`` is a ``manifold.data.substitution_data.SubstBatch`` (or any object with those tensor fields).
    """
    ell = substitution_log_odds(logprobs, batch.pos, batch.ref_id, batch.var_id)   # (B, C)
    nll = readout.nll(ell, batch.target,
                      mu=getattr(batch, "mu", None),
                      valid=getattr(batch, "valid", None),
                      group=getattr(batch, "group", None))
    return nll.mean()


def co_loss(mlm_loss: torch.Tensor | None, subst_loss: torch.Tensor | None, lam: float):
    """L = (1 - lam) * L_MLM + lam * L_subst. Terms whose weight is 0 may be passed as None (skipped)."""
    total = 0.0
    if lam < 1.0:
        assert mlm_loss is not None, "MLM loss required when lam < 1"
        total = total + (1.0 - lam) * mlm_loss
    if lam > 0.0:
        assert subst_loss is not None, "substitution loss required when lam > 0"
        total = total + lam * subst_loss
    return total
