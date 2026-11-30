"""``run(cfg)`` — the config-driven training entry for the v4 fixation-forecast (co-train) path.

This is the packaged form of an earlier experiment script, restricted to the clean S9 recipe: build the
ESM-C co-train model, the substitution dataset + collator, an optional broad MLM rehearsal stream, the
two-LR-group AdamW, and the HF ``SubstitutionTrainer`` with the loss-component + arm-eval + card-curve
callbacks. Driven by :class:`~manifold.train_native.config_card.CardRunConfig` (YAML + dotlist overrides),
so ablation arms are config files, not shell launchers.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
from transformers import TrainingArguments, set_seed

from ..data.substitution_data import SubstitutionDataset
from ..train.trainer import _scan_group_map
from .callbacks import ArmEvalCallback, CardCurveCallback
from .config_card import CardRunConfig
from .data import ESMCSubstitutionCollator
from ..models.lora import apply_lora
from .modeling_esmc import ESMCMLMConfig
from .reg_model import LossComponentLogger, RegForMaskedLM
from .trainer import SubstitutionTrainer

# trellis eval arms (optional; only used when data.arm_dir is set — not part of the S9 clean path)
_ARM_NAMES = {
    "Train-indep": "arm_indep_train_effect.jsonl",
    "Train-phylo": "arm_phylo_train_effect.jsonl",
    "Heldout-clade": "arm_phylo_test_effect.jsonl",
    "Heldout-traj": "arm_indep_test_effect.jsonl",
    "Heldout-ligand": "heldout_effect.jsonl",
}


def _init_trunk(model: RegForMaskedLM, cfg: CardRunConfig, small_arch) -> None:
    """Start the trunk from a trained card checkpoint (``model.init_from``): only its ``trunk.*`` tensors load. The
    mu head, readout (mu, kappa) and optimizer start fresh at step 0 — unlike ``train.resume_from``, which restores
    a run's optimizer and step. The checkpoint's trunk must match this config's kind / geometry / z source."""
    import json

    from safetensors.torch import load_file

    d = Path(cfg.model.init_from)
    base = json.loads((d / "config.json").read_text())
    want = {"kind": cfg.model.kind, "z_source": cfg.model.z_source}
    want.update({"small_arch": small_arch} if small_arch else {"esmc_name": cfg.model.esmc_name})
    bad = {k: (base.get(k), v) for k, v in want.items() if base.get(k) != v}
    if bad:
        raise ValueError(f"model.init_from={d}: checkpoint != config (checkpoint, config): {bad}")
    sd = {k: v for k, v in load_file(str(d / "model.safetensors")).items() if k.startswith("trunk.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k.startswith("trunk.")]
    if missing or unexpected:
        raise ValueError(f"model.init_from={d}: trunk keys missing {missing[:5]} / unexpected {unexpected[:5]}")
    print(f"init_from={d} | loaded {len(sd)} trunk tensors (mu head / readout / optimizer fresh)", flush=True)


def run(cfg: CardRunConfig) -> None:
    os.environ.setdefault("WANDB_PROJECT", cfg.train.project)
    set_seed(cfg.train.seed)                                        # deterministic init (esp. the fresh mu-head)
    if cfg.train.tf32:                                              # fp32 storage, TF32 matmuls (Ampere+)
        torch.set_float32_matmul_precision("high")

    corpus = cfg.data.corpus
    if not corpus:
        raise ValueError("cfg.data.corpus (substitution corpus; .jsonl or .jsonl.zst) is required")

    gm = _scan_group_map(corpus)                               # groups over the whole corpus (both splits)
    n_groups = max(1, len(gm))
    small = cfg.model.kind == "small"
    small_arch = ({"d_model": cfg.model.d_model, "n_layers": cfg.model.n_layers, "n_heads": cfg.model.n_heads,
                   "mlp_ratio": cfg.model.mlp_ratio, "seq_len": cfg.model.seq_len} if small else None)
    if cfg.model.qk_norm:                                           # only when on: plain configs/checkpoints unchanged
        small_arch["qk_norm"] = True
    mu_kw = {"mu_qk_norm": True} if cfg.model.mu_qk_norm else {}   # likewise
    ec = ESMCMLMConfig(esmc_name=cfg.model.esmc_name, freeze=cfg.model.freeze, dim_z=cfg.model.dim_z,
                       n_groups=n_groups, lambda_subst=cfg.loss.lambda_subst, z_source=cfg.model.z_source,
                       pin_z=cfg.model.pin_z, mu_head=cfg.model.mu_head, fixation=cfg.model.fixation,
                       alphabet=cfg.data.alphabet, kind=cfg.model.kind, small_arch=small_arch, **mu_kw)
    model = RegForMaskedLM(ec, dropout=cfg.loss.dropout, label_smooth=cfg.loss.label_smooth,
                           parent_dropout=cfg.loss.parent_dropout)
    if cfg.model.init_from:                                         # before LoRA, which renames the wrapped
        _init_trunk(model, cfg, small_arch)                         # projections' weights
    n_lora = 0
    if cfg.model.lora:
        # after the trunk is built and frozen: LoRALinear freezes each base layer it wraps, so the
        # residuals end up the only trunk parameters still requiring grad
        tgt = [t.strip() for t in cfg.model.lora_targets.split(",") if t.strip()]
        n_lora = apply_lora(model.trunk, r=cfg.model.lora, alpha=cfg.model.lora_alpha,
                            last_n=cfg.model.lora_last,
                            **({"targets": tgt} if tgt else {}))
        if not n_lora:
            raise SystemExit("model.lora was set but no attention projection was wrapped")
        if cfg.model.freeze == "none":
            print("WARNING: model.lora with freeze='none' trains the whole trunk as well as the "
                  "adapters; freeze='all' is the configuration LoRA is for.", flush=True)
    gmap = dict(gm)                                            # one shared group->index map for both splits
    train_ds = SubstitutionDataset(corpus, model.trunk, group_map=gmap, split="train", alphabet=cfg.data.alphabet,
                                   lazy=cfg.data.lazy)
    test_ds = SubstitutionDataset(corpus, model.trunk, group_map=gmap, split="test", alphabet=cfg.data.alphabet,
                                  lazy=cfg.data.lazy)
    mask_fn = None
    if small:                                                       # contour's masking: >=1 selected per row and
        from ..models.small_mlm import mask_8010                    # random replacement from the 20 sense AAs
        mask_fn = mask_8010
    collator = ESMCSubstitutionCollator(model.trunk.tokenizer, mask_prob=ec.mask_prob, mask_fn=mask_fn)

    mlm_ds = mlm_coll = None                                        # broad MLM rehearsal stream (two-corpus co-train)
    if cfg.data.mlm_data:
        from ..data.mlm_data import read_sequences
        from .data import ESMCMLMCollator
        mlm_ds = read_sequences(cfg.data.mlm_data)
        mlm_coll = ESMCMLMCollator(model.trunk.tokenizer, mask_prob=ec.mask_prob, max_len=cfg.loss.mlm_max_len,
                                   mask_only=cfg.loss.mlm_mask_only, mask_fn=mask_fn)

    # LoRA adapters sit inside trunk.model but are freshly initialised, so they take the fresh LR:
    # the small backbone LR exists to avoid disturbing pretrained weights, and a residual starting
    # from zero has nothing to disturb.
    def _is_lora(name: str) -> bool:
        return name.endswith(".A") or name.endswith(".B")

    sep_kappa = cfg.optim.kappa_lr is not None                      # contour: kappa at its own LR, no decay
    is_kappa = lambda n: sep_kappa and n == "readout.log_kappa"     # noqa: E731
    bb = [p for n, p in model.named_parameters()
          if p.requires_grad and "trunk.model." in n and not _is_lora(n)]
    fresh = [p for n, p in model.named_parameters()
             if p.requires_grad and ("trunk.model." not in n or _is_lora(n)) and not is_kappa(n)]
    groups = [{"params": bb, "lr": cfg.optim.backbone_lr}, {"params": fresh, "lr": cfg.optim.lr}]
    if sep_kappa:
        groups.append({"params": [model.readout.log_kappa], "lr": cfg.optim.kappa_lr, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay,
                            fused=torch.cuda.is_available())

    targs = TrainingArguments(
        output_dir=str(Path(cfg.train.out_dir) / cfg.train.run_name), max_steps=cfg.train.steps,
        per_device_train_batch_size=cfg.train.batch_size, gradient_accumulation_steps=cfg.optim.grad_accum,
        learning_rate=cfg.optim.lr, lr_scheduler_type=cfg.optim.lr_scheduler, warmup_steps=cfg.optim.warmup,
        max_grad_norm=1.0, bf16=cfg.train.bf16 and torch.cuda.is_available(), logging_steps=cfg.train.logging_steps,
        save_steps=cfg.train.save_steps, save_total_limit=cfg.train.save_limit,
        dataloader_num_workers=cfg.train.num_workers, remove_unused_columns=False,
        ddp_find_unused_parameters=True, report_to=[cfg.train.report_to], run_name=cfg.train.run_name,
        seed=cfg.train.seed)                                   # data order + MLM masks follow train.seed (HF default 42)
    trainer = SubstitutionTrainer(model=model, args=targs, train_dataset=train_ds, data_collator=collator,
                                  optimizers=(opt, None), mlm_dataset=mlm_ds, mlm_collator=mlm_coll,
                                  mlm_batch_size=cfg.train.batch_size, balance_groups=cfg.train.balance_groups)
    trainer.add_callback(LossComponentLogger(model))

    arms = {}
    if cfg.data.arm_dir:
        arm = Path(cfg.data.arm_dir)
        arms = {k: str(arm / v) for k, v in _ARM_NAMES.items() if (arm / v).exists()}
    if arms:
        trainer.add_callback(ArmEvalCallback(model.trunk, dict(gm), arms, every=2000, limit=150))

    if cfg.train.card_eval_steps > 0:
        card_out = str(Path(cfg.train.out_dir) / cfg.train.run_name / "card_curve.jsonl")
        trainer.add_callback(CardCurveCallback(model, gmap, test_items=test_ds.items, train_items=train_ds.items,
                                               out_path=card_out, every=cfg.train.card_eval_steps,
                                               train_limit=cfg.train.card_eval_train_limit,
                                               dfe_train_limit=cfg.train.card_eval_dfe_train_limit,
                                               batch_size=cfg.train.card_eval_batch, tag=cfg.train.run_name,
                                               bf16=cfg.train.bf16))
        print(f"card-curve eval every {cfg.train.card_eval_steps} steps -> {card_out}", flush=True)

    trunk_desc = (f"small d{cfg.model.d_model}/L{cfg.model.n_layers} z={cfg.model.z_source}" if small
                  else f"esmc={cfg.model.esmc_name} freeze={cfg.model.freeze}")
    print(f"{cfg.train.run_name} | {trunk_desc} "
          f"mu_head={cfg.model.mu_head} fixation={cfg.model.fixation} alphabet={cfg.data.alphabet} "
          f"seed={cfg.train.seed} | train={len(train_ds)} test={len(test_ds)} | "
          f"lam={cfg.loss.lambda_subst} dropout={cfg.loss.dropout} mask_only={cfg.loss.mlm_mask_only} "
          f"n_groups={n_groups} | trainable={sum(p.numel() for p in bb + fresh):,}"
          f"{f' | lora r={cfg.model.lora} on {n_lora} layers' if cfg.model.lora else ''}"
          f" | arms={list(arms)} | matmul={torch.get_float32_matmul_precision()}", flush=True)
    trainer.train(resume_from_checkpoint=cfg.train.resume_from)
    trainer.save_model(str(Path(cfg.train.out_dir) / cfg.train.run_name))
