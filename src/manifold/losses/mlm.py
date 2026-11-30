"""The masked-language-model loss for an ESM-style trunk.

Thin wrapper: an ``AutoModelForMaskedLM`` returns per-token logits over the tokenizer vocabulary; the MLM
loss is a cross-entropy on the masked positions only (labels are -100 elsewhere, the HF convention). The
masking itself is done by the data collator (see ``manifold.data.mlm_data``), so this module only turns
(logits, labels) into a scalar and exposes the log-probabilities the substitution readout also needs.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def mlm_loss_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy over masked positions. ``logits`` (B, L, V), ``labels`` (B, L) with -100 = ignore."""
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)


def log_softmax_logits(logits: torch.Tensor) -> torch.Tensor:
    """log p(token | context) (B, L, V) — the per-position log-probs the substitution readout reads."""
    return F.log_softmax(logits, dim=-1)
