"""``RegForMaskedLM`` — native ESM-C for the co-train (MLM + v4 substitution) objective with light
regularization knobs, packaged for the config-driven ``train-card`` / ``eval-card`` entry points.

This is the slim, S9-clean form of the model that used to live in an experiment script: it keeps
the three regularization knobs that were part of the S9 analysis — ESM-C block-output **dropout** (injected
via forward hooks; OFF in the clean recipe, but the knob is what the MLM-confound ablation toggled),
**parent_dropout** (stochastically flip the substitution-loss weight to 0), and substitution-target
**label_smooth** — over the base :class:`ESMCForMaskedLM` v4 forward (learned μ spectrum + nonsense-role
exclusion). The heavier experimental features (DiT adapter, learned loss weights, separate subst head,
antiGen loss) are intentionally left behind.

At inference (dropout=0, parent_dropout=0, label_smooth=0) this is functionally :class:`ESMCForMaskedLM`,
so it loads existing S9 checkpoints with ``load_state_dict(..., strict=False)`` bit-for-bit.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import TrainerCallback
from transformers.modeling_outputs import MaskedLMOutput

from ..losses.substitution import co_loss, substitution_log_odds
from .modeling_esmc import ESMCForMaskedLM


def add_block_dropout(esm, p: float) -> None:
    """Inject dropout on each ESM-C transformer block's output (ESM-C ships with none)."""
    if p <= 0:
        return

    def hook(m, i, o, p=p):
        if torch.is_tensor(o):
            return F.dropout(o, p, m.training)
        if isinstance(o, tuple) and torch.is_tensor(o[0]):
            return (F.dropout(o[0], p, m.training),) + tuple(o[1:])
        return o

    for blk in esm.transformer.blocks:
        blk.register_forward_hook(hook)


class RegForMaskedLM(ESMCForMaskedLM):
    """ESM-C co-train model with block dropout + parent dropout + label smoothing."""

    def __init__(self, config, dropout: float = 0.0, label_smooth: float = 0.0,
                 parent_dropout: float = 0.0):
        super().__init__(config)
        self.label_smooth = label_smooth
        self.parent_dropout = parent_dropout
        if getattr(config, "kind", "esmc") == "small":
            if dropout > 0:
                raise ValueError("loss.dropout (ESM-C block-output dropout) is not supported for kind='small'")
        else:
            add_block_dropout(self.trunk.model, dropout)             # ESM-C block-output dropout (hooks; no params)

    def forward(self, input_ids, attention_mask=None, group=None, labels=None, seq_ids=None,
                pos=None, ref_id=None, var_id=None, target=None, valid=None, soft_target=None,
                mu_type=None, role=None, dna_ids=None, dna_mask=None, lam=None, **kw):
        if lam is None:
            lam = float(self.config.lambda_subst)
            if self.training and self.parent_dropout > 0.0 and torch.rand(()).item() < self.parent_dropout:
                lam = 0.0                                            # parent dropout: this step is pure MLM
        else:
            lam = float(lam)                                         # external two-stream mix (0=MLM-only, 1=subst-only)
        logits = None if lam >= 1.0 else self.trunk(input_ids, attention_mask, group)
        l_mlm = l_subst = None
        if labels is not None and lam < 1.0:
            l_mlm = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        if lam > 0.0 and seq_ids is not None:
            logp = torch.log_softmax(self.trunk(seq_ids, attention_mask, group).float(), dim=-1)
            ell = substitution_log_odds(logp, pos, ref_id, var_id)
            mu = self._mu(mu_type, dna_ids, dna_mask)                # v4 mutation spectrum (global or contextual)
            if role is not None:
                valid = valid & (role != -2)                         # v4: exclude nonsense candidates (phi=0)
            eps = self.label_smooth
            q = soft_target.float() if soft_target is not None else (
                F.one_hot(target, ell.size(-1)).float() if eps > 0 else None)
            if q is not None:
                if eps > 0:                                          # smooth toward uniform over valid candidates
                    nvalid = valid.float().sum(-1, keepdim=True).clamp_min(1.0)
                    q = (1 - eps) * q + eps * valid.float() / nvalid
                l_subst = self.readout.soft_nll(ell, q, mu=mu, valid=valid, group=group).mean()
            else:
                l_subst = self.readout.nll(ell, target, mu=mu, valid=valid, group=group).mean()
        loss = co_loss(l_mlm, l_subst, lam) if (l_mlm is not None or l_subst is not None) else None
        self._comp = (float(l_mlm.detach()) if l_mlm is not None else float("nan"),
                      float(l_subst.detach()) if l_subst is not None else float("nan"))
        return MaskedLMOutput(loss=loss, logits=logits)


class LossComponentLogger(TrainerCallback):
    """Log the MLM and substitution loss terms separately (``train/loss_mlm``, ``train/loss_subst``)."""

    def __init__(self, model):
        self.model = model

    def on_log(self, args, state, control, logs=None, **kw):
        try:
            import wandb
        except ImportError:
            return
        if wandb.run is None:
            return
        c = getattr(self.model, "_comp", None)
        if c is None:
            return
        mlm, sub = c
        d = {}
        if mlm == mlm:                                               # not NaN
            d["train/loss_mlm"] = mlm
        if sub == sub:
            d["train/loss_subst"] = sub
        if d:
            wandb.log(d, step=state.global_step)
