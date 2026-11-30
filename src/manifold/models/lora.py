"""Low-rank residual adapters (LoRA) on the attention projections of a frozen ESM-C trunk.

Why this exists: training one full fine-tune per substitution weight lambda costs one 600M-parameter
copy per lambda, and inference over K of them costs K trunk forwards. With the trunk frozen and only a
rank-r residual trained per lambda, the K experts share one set of pretrained weights -- so the bank
costs ~1 trunk forward plus K cheap residuals, and each expert is a few MB rather than a few GB.

The adapter is a residual on a frozen ``nn.Linear``::

    y = W0 x + (alpha / r) * B A x

``B`` is zero-initialised, so at step 0 the wrapped layer is *exactly* the pretrained layer. That
matches the zero-init discipline used elsewhere in this repo (the FiLM identity in
``ESMCConditionedPLM``, the zero-init residual gate): any deviation from the pretrained model is
learned, never an artefact of initialisation, and a run that learns nothing is indistinguishable from
the base model rather than silently different from it.

Only the attention projections are wrapped -- ``attn.layernorm_qkv.1`` (the fused QKV projection) and
``attn.out_proj``. The MLPs are left alone, which is the usual LoRA placement and keeps the parameter
count low.

Intended use is ``--lora r`` together with ``--freeze all``: a shared frozen trunk with one trainable
residual per lambda.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn

# The two attention projections wrapped in each block, as attribute paths relative to the block.
# Numeric components index into an nn.Sequential (``layernorm_qkv`` is LayerNorm -> Linear).
DEFAULT_TARGETS: tuple[str, ...] = ("attn.layernorm_qkv.1", "attn.out_proj")


class LoRALinear(nn.Module):
    """A frozen ``nn.Linear`` plus a trainable rank-``r`` residual.

    The base layer's parameters are frozen in ``__init__``, so wrapping is enough to make a trunk
    train-by-adapter-only; callers do not have to remember a separate freeze step for these weights.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank must be positive, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, r))     # zero -> identity at step 0
        self.r = r
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merged_weight(self) -> torch.Tensor:
        """``W0 + (alpha/r) B A`` -- the single matrix this module is equivalent to.

        Used to collapse an adapter back into the base layer, which turns a K-head bank into one
        ordinary model (the weight-space "soup" alternative to averaging K output distributions).
        """
        return self.base.weight + self.scale * (self.B @ self.A)


def _blocks(trunk: nn.Module) -> Sequence[nn.Module]:
    """The transformer blocks of an ESM-C trunk, whether wrapped or raw."""
    if hasattr(trunk, "_blocks"):
        return list(trunk._blocks())
    return list(trunk.model.transformer.blocks)


def _resolve(parent: nn.Module, path: str):
    """-> (owner, leaf) for a dotted attribute path, where numeric parts index a Sequential."""
    parts = path.split(".")
    for q in parts[:-1]:
        parent = parent[int(q)] if q.isdigit() else getattr(parent, q)
    return parent, parts[-1]


def apply_lora(trunk: nn.Module, r: int = 8, alpha: int = 16, last_n: int = 0,
               targets: Iterable[str] = DEFAULT_TARGETS) -> int:
    """Wrap the attention projections of ``trunk`` with :class:`LoRALinear`, in place.

    ``last_n`` restricts wrapping to the top N blocks (0 = every block). Returns the number of
    layers wrapped, so a caller can assert it got what it asked for rather than silently training
    nothing.
    """
    blocks = _blocks(trunk)
    if last_n:
        blocks = blocks[-last_n:]
    n = 0
    for blk in blocks:
        for path in targets:
            owner, leaf = _resolve(blk, path)
            cur = owner[int(leaf)] if leaf.isdigit() else getattr(owner, leaf)
            if isinstance(cur, LoRALinear):                       # idempotent: never double-wrap
                continue
            wrapped = LoRALinear(cur, r, alpha)
            if leaf.isdigit():
                owner[int(leaf)] = wrapped
            else:
                setattr(owner, leaf, wrapped)
            n += 1
    return n


def lora_rank_from_state_dict(state_dict: dict[str, torch.Tensor]) -> int | None:
    """The rank recorded in a checkpoint, or ``None`` if it holds no adapters.

    A LoRA checkpoint has to be re-wrapped *before* ``load_state_dict``, and the rank is not stored
    anywhere else, so it is read back off the first ``.A`` tensor. This keeps the rank out of the
    reload API: a checkpoint is self-describing.
    """
    keys = sorted(k for k in state_dict if k.endswith(".A"))
    return int(state_dict[keys[0]].shape[0]) if keys else None


def verify_lora_loaded(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
    """Raise unless every ``.A``/``.B`` tensor in ``state_dict`` matches the live model.

    Worth doing explicitly: ``load_state_dict(..., strict=False)`` is needed to tolerate the
    rotary/frequency buffers, and under it a trunk that was never wrapped loads "successfully" while
    dropping every adapter on the floor. The model would then run and score as the base trunk, which
    looks exactly like an adapter that learned nothing.
    """
    live = dict(model.named_parameters())
    bad = [k for k in state_dict
           if (k.endswith(".A") or k.endswith(".B"))
           and (k not in live or not torch.allclose(live[k].detach().cpu(), state_dict[k].cpu()))]
    if bad:
        raise RuntimeError(f"{len(bad)} LoRA tensors did not load, e.g. {bad[:3]}")
