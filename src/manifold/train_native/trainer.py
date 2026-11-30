"""``SubstitutionTrainer`` — a ``transformers.Trainer`` whose loss is the co-training objective.

The Omni-DNA-style override: keep the whole Trainer machinery (LR schedule, checkpointing, gradient
checkpointing, torch.compile, fused AdamW, bf16, DeepSpeed/FSDP, DDP/multi-GPU, W&B) and swap the loss.

Two regimes, selected by whether ``mlm_dataset`` is passed:

* **Single-corpus (default):** ``L = (1-λ)·L_MLM + λ·L_subst`` is computed inside
  ``RegForMaskedLM.forward`` in one pass (the MLM term masks the substitution corpus's own parents), so
  ``compute_loss`` is a single wrapped forward — DDP-correct (every parameter is exercised once).

* **Two-corpus rehearsal (``mlm_dataset`` given):** the MLM term is drawn from a SEPARATE broad corpus.
  Each step runs two forwards — one broad MLM-only batch (``lam=0``) and one narrow substitution-only
  batch (``lam=1``) — mixed externally by the sweep λ: ``L = (1-λ)·L_MLM_broad + λ·L_subst_narrow``. The
  narrow substitution corpus is the Trainer's ``train_dataset`` (drives ``max_steps``); the broad corpus
  streams in lock-step via ``_cycle``. This splits the two terms across two forwards, so the single-forward
  "every param touched once" DDP guarantee no longer holds — fine on single-GPU; revisit for multi-GPU
  (both forwards share all trunk params, and ``ddp_find_unused_parameters=True`` is already set).
"""
from __future__ import annotations

from collections import Counter

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import Trainer

from ..train.trainer import _cycle


class SubstitutionTrainer(Trainer):
    def __init__(self, *args, mlm_dataset=None, mlm_collator=None, mlm_batch_size=None,
                 balance_groups=False, **kwargs):
        super().__init__(*args, **kwargs)
        self._mlm_dataset = mlm_dataset
        self._mlm_collator = mlm_collator
        self._mlm_bs = mlm_batch_size or self.args.per_device_train_batch_size
        self._mlm_iter = None
        self._balance_groups = balance_groups     # draw each group (gene) with equal probability per step
        # BOTH paths return a per-microbatch mean and ignore num_items_in_batch.
        # forward's **kwargs otherwise makes HF assume we normalize over the full
        # accumulated batch and skip its own /grad_accum, inflating the gradient.
        self.model_accepts_loss_kwargs = False

    def _get_train_sampler(self, *args, **kwargs):
        """Gene-balanced sampling for the multi-gene generalist: weight each record by 1/|its group| so
        every group (gene) is drawn with equal probability — each gene then reaches specialist-equal
        exposure at the same step. Single-GPU path (no DistributedSampler); mirrors the DDP caveats above.
        Off (``balance_groups=False``) falls back to HF's default uniform RandomSampler."""
        if self._balance_groups:
            groups = [int(it.group) for it in self.train_dataset.items]
            counts = Counter(groups)
            weights = torch.tensor([1.0 / counts[g] for g in groups], dtype=torch.double)
            return WeightedRandomSampler(weights, num_samples=len(groups), replacement=True)
        return super()._get_train_sampler(*args, **kwargs)

    def _ensure_mlm_iter(self):
        if self._mlm_iter is None:
            loader = DataLoader(self._mlm_dataset, batch_size=self._mlm_bs, shuffle=True,
                                collate_fn=self._mlm_collator, drop_last=True,
                                num_workers=self.args.dataloader_num_workers)
            self._mlm_iter = _cycle(loader)
        return self._mlm_iter

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if self._mlm_dataset is None:                          # single-corpus: original one-forward behavior
            outputs = model(**inputs)                          # (1-λ)L_MLM + λL_subst in one pass
            return (outputs.loss, outputs) if return_outputs else outputs.loss
        lam = float(self.model.config.lambda_subst)            # the sweep λ (unwrapped config)
        out_narrow = model(**inputs, lam=1.0)                  # narrow next-substitution, subst-only
        l_subst = out_narrow.loss
        mlm_batch = next(self._ensure_mlm_iter())
        mlm_batch = {k: v.to(self.model.device) for k, v in mlm_batch.items()}
        l_mlm = model(**mlm_batch, lam=0.0).loss               # broad rehearsal, MLM-only
        loss = (1.0 - lam) * l_mlm + lam * l_subst
        self.model._comp = (float(l_mlm.detach()), float(l_subst.detach()))   # for LossComponentLogger
        return (loss, out_narrow) if return_outputs else loss
