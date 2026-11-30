"""The fixation readout: turn a trunk's substitution log-odds into a distribution over candidate
substitutions, through one learned scalar ``kappa`` and the parameter-free Kimura fixation law ``phi``.

    gamma(m) = kappa * ell(m)
    P(m)     = mu(m) * phi(gamma(m)) / sum_m' mu(m') * phi(gamma(m'))
    phi(g)   = g / (1 - e^{-g})          (Kimura fixation weight; phi(0) = 1)

``ell(m)`` is the trunk's log-odds for candidate ``m`` (log p(variant) - log p(reference)); ``kappa`` is an
inverse-temperature that calibrates the classifier's logit gain; ``mu(m)`` is a per-candidate weight (its
mutational availability / role prior). Everything is in log-space for numerical stability.

This is the readout shared by the substitution loss (training) and the report card (eval): the loss is a
softmax cross-entropy over candidates whose per-candidate logit is ``log mu(m) + log phi(kappa * ell(m))``.

``law="loglinear"`` swaps the fixation law for a multiplicative selection factor exp(gamma), so the logit is
``log mu(m) + kappa * ell(m)`` — the DASM-style rate x selection-factor form, with no fixation probability.
It is an ablation of the Kimura law; the default ``"kimura"`` path is unchanged.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

_TINY = 1e-30


def log_phi(gamma: torch.Tensor) -> torch.Tensor:
    """log phi(gamma) with phi(g) = g / (1 - e^{-g}), phi(0) = 1, computed stably for both signs.

    For a = |g|, log phi(g) = log(a) - log(1 - exp(-a)) + min(g, 0).
    The exponential's argument is always nonpositive, so large negative selection
    coefficients do not overflow. Near zero use the analytic series, preserving
    d log(phi)/dg = 1/2 at neutrality. Both branches must remain finite even where
    unselected: torch.where still backpropagates through their computations.
    """
    if gamma.dtype in (torch.float16, torch.bfloat16):
        gamma = gamma.float()
    ag = gamma.abs()
    a = ag.clamp_min(0.01)
    ordinary = a.log() - torch.log(-torch.expm1(-a)) + gamma.clamp_max(0)
    small = gamma.clamp(-0.01, 0.01)  # avoid overflow in the unselected polynomial
    series = small / 2 - small.square() / 24 + small.pow(4) / 2880
    return torch.where(ag < 0.01, series, ordinary)


def phi(gamma: torch.Tensor) -> torch.Tensor:
    """The Kimura fixation weight phi(gamma) = gamma / (1 - e^{-gamma}) (phi(0) = 1)."""
    return torch.exp(log_phi(gamma))


class KappaReadout(nn.Module):
    """One learned positive scalar kappa = exp(log_kappa), shared or per-group (see ``n_groups``).

    ``n_groups`` > 1 gives a separate kappa per group (e.g. per ligand / per gene), indexed by ``group`` in
    the forward calls; the trunk's logit gain can then be calibrated per selective context.

    ``law`` is the per-candidate selection weight: ``"kimura"`` (log phi(gamma), the default) or
    ``"loglinear"`` (gamma itself, i.e. weight exp(gamma)).
    """

    LAWS = ("kimura", "loglinear")

    def __init__(self, kappa_init: float = 1.0, n_groups: int = 1, n_mut_types: int = 12,
                 law: str = "kimura") -> None:
        super().__init__()
        if law not in self.LAWS:
            raise ValueError(f"unknown fixation law {law!r}; expected one of {self.LAWS}")
        self.law = law
        self.log_kappa = nn.Parameter(torch.full((n_groups,), math.log(kappa_init)))
        self.log_mu = nn.Parameter(torch.zeros(n_mut_types))       # v4 mutation spectrum (mean-centered per type)

    def _logw(self, gamma: torch.Tensor) -> torch.Tensor:
        """Log selection weight per candidate: log phi(gamma) (Kimura) or gamma (log-linear)."""
        return log_phi(gamma) if self.law == "kimura" else gamma.float()

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Pre-v4 checkpoints have no log_mu; default it to zeros = uniform mu = pre-v4 behaviour."""
        k = prefix + "log_mu"
        if k not in state_dict:
            state_dict[k] = torch.zeros_like(self.log_mu)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def kappa(self, group: torch.Tensor | None = None) -> torch.Tensor:
        lk = self.log_kappa if group is None else self.log_kappa[group]
        return lk.exp()

    def mu_from_type(self, mu_type: torch.Tensor) -> torch.Tensor:
        """Per-candidate mutation-spectrum weight mu(m), looked up by nucleotide-change type. ``mu_type`` (B,C)
        indexes the learned 12-vector; mean-centering fixes the one d.o.f. redundant with the normalizer / kappa
        (mu enters P only through a normalized ratio). This is the global v4 form; a per-keyframe head can
        replace it at the same call site. At init (log_mu=0) it returns all-ones -> uniform mu, so runs without
        a v4 corpus are unchanged."""
        return (self.log_mu - self.log_mu.mean()).exp()[mu_type]

    def mu_from_spectrum(self, u: torch.Tensor, mu_type: torch.Tensor) -> torch.Tensor:
        """Per-parent mutation-spectrum lookup for the contextual mu head. ``u`` (B, 12) raw logits from the
        DNA head, ``mu_type`` (B, C) candidate types. Same mean-centering as ``mu_from_type`` (fixes the one
        d.o.f. redundant with the normalizer / kappa), but per row -> (B, C)."""
        w = (u - u.mean(-1, keepdim=True)).exp()               # (B, 12)
        return torch.gather(w, 1, mu_type)                     # (B, C)

    def gamma(self, ell: torch.Tensor, group: torch.Tensor | None = None) -> torch.Tensor:
        """gamma = kappa * ell. ``group`` (B,) selects a per-group kappa; None uses the shared scalar.

        Do not clamp gamma: clamping every candidate into the same tail produces a
        uniform distribution with exactly zero gradient to both the trunk and kappa.
        log_phi handles the tails numerically without changing the fixation law.
        """
        k = self.kappa(group)
        return (k.unsqueeze(-1) if k.ndim else k) * ell

    def log_prob(self, ell: torch.Tensor, target: torch.Tensor, *, mu: torch.Tensor | None = None,
                 valid: torch.Tensor | None = None, group: torch.Tensor | None = None) -> torch.Tensor:
        """log P(target) per row, over the candidate axis (last dim of ``ell``).

        ``ell``   (B, C) log-odds per candidate.
        ``target``(B,)   index of the observed candidate in [0, C).
        ``mu``    (B, C) optional per-candidate weight (default 1); ``valid`` (B, C) bool mask (invalid ->
                  excluded from the normalizer and never selectable).
        """
        gamma = self.gamma(ell, group)
        logw = self._logw(gamma)
        if mu is not None:
            logw = logw + torch.log(mu.clamp_min(_TINY))
        if valid is not None:
            logw = logw.masked_fill(~valid, float("-inf"))
        logz = torch.logsumexp(logw, dim=-1)
        return logw.gather(-1, target.unsqueeze(-1)).squeeze(-1) - logz

    def nll(self, ell: torch.Tensor, target: torch.Tensor, **kw) -> torch.Tensor:
        """-log P(target), the per-row substitution loss (mean over the batch downstream)."""
        return -self.log_prob(ell, target, **kw)

    def log_prob_full(self, ell: torch.Tensor, *, mu: torch.Tensor | None = None,
                      valid: torch.Tensor | None = None, group: torch.Tensor | None = None) -> torch.Tensor:
        """Full per-candidate log P (B, C) over the candidate axis (the log of ``prob``)."""
        gamma = self.gamma(ell, group)
        logw = self._logw(gamma)
        if mu is not None:
            logw = logw + torch.log(mu.clamp_min(_TINY))
        if valid is not None:
            logw = logw.masked_fill(~valid, float("-inf"))
        return logw - torch.logsumexp(logw, dim=-1, keepdim=True)

    def soft_nll(self, ell: torch.Tensor, q: torch.Tensor, *, mu: torch.Tensor | None = None,
                 valid: torch.Tensor | None = None, group: torch.Tensor | None = None) -> torch.Tensor:
        """Soft cross-entropy ``-sum_c q(c) log P(c)`` per row, for a target *distribution* ``q`` (B, C) over
        candidates (rows sum to 1, zero on invalid). The denoised substitution loss: instead of the one-hot
        observed fixation, ``q`` is the (smoothed) empirical fixation distribution of the parent state."""
        logp = self.log_prob_full(ell, mu=mu, valid=valid, group=group)
        term = q * logp
        return -torch.where(q > 0, term, torch.zeros_like(term)).sum(-1)          # 0 * -inf guard

    def prob(self, ell: torch.Tensor, *, mu: torch.Tensor | None = None,
             valid: torch.Tensor | None = None, group: torch.Tensor | None = None) -> torch.Tensor:
        """The full normalized distribution P (B, C) over candidates (for eval / rollouts)."""
        gamma = self.gamma(ell, group)
        logw = self._logw(gamma)
        if mu is not None:
            logw = logw + torch.log(mu.clamp_min(_TINY))
        if valid is not None:
            logw = logw.masked_fill(~valid, float("-inf"))
        return torch.softmax(logw, dim=-1)
