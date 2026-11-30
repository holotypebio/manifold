"""Typed config schema for the ``train-card`` / ``eval-card`` entry points (the v4 fixation-forecast path).

Loaded by :func:`manifold.utils.load_config` with ``schema=CardRunConfig``, so an experiment YAML composes a
base recipe via ``defaults:`` and overrides only what differs (see ``configs/experiments/s9.yaml`` and the
``s9_frozen.yaml`` arm). Defaults encode the clean S9 recipe (λ=0.5, block dropout OFF, mask-only MLM,
global μ head, per-stratum κ via ``group`` in the corpus).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


def _check(key: str, value: str, allowed: tuple) -> None:
    if value not in allowed:
        raise ValueError(f"{key}={value!r}; expected one of {allowed}")


@dataclass
class CardModelCfg:
    kind: str = "esmc"                           # "esmc" (pretrained ESM-C trunk) | "small" (from-scratch
                                                 # contour MaskedAAModel geometry, models/small_mlm.py)
    esmc_name: str = "esmc_600m"                 # esmc_300m | esmc_600m (kind="esmc" only)
    freeze: str = "none"                         # "none" (full FT) | "all" | "N" (unfreeze top-N blocks)
    z_source: str = "none"                       # FiLM source; "none" = unconditional ESM-C
    mu_head: str = "global"                      # v4 mutation spectrum: "global" 12-vector | "contextual" DNA head
                                                 # | "none" (mu = 1: every mutation equally likely; ablation)
    fixation: str = "kimura"                     # selection weight: "kimura" phi(gamma) | "loglinear" exp(gamma)
    dim_z: int = 32
    pin_z: bool = True                           # ignored when z_source="none"
    lora: int = 0                                # LoRA rank on the attention projections (0 = off);
                                                 # pair with freeze="all" -- shared frozen trunk, one
                                                 # rank-r residual per arm
    lora_alpha: int = 16                         # LoRA scaling, applied as alpha/r
    lora_last: int = 0                           # wrap only the top N blocks (0 = all)
    lora_targets: str = ""                       # comma list of per-block Linear paths to wrap;
                                                 # "" = attention only (models.lora.DEFAULT_TARGETS).
                                                 # ESM-C also has ffn.1 and ffn.3, which carry 2x the
                                                 # attention parameters -- include them to raise
                                                 # adapter capacity beyond what rank alone gives

    # kind="small" geometry (contour d256/L6 defaults); ignored for ESM-C. z_source="none" -> z = 0 (no params).
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    mlp_ratio: int = 4
    seq_len: int = 18
    qk_norm: bool = False                        # kind="small": QK-LayerNorm in every block (recorded in small_arch
                                                 # only when on, so plain configs and checkpoints are unchanged)
    mu_qk_norm: bool = False                     # mu_head="contextual": QK-LayerNorm in the mu head's attention too
                                                 # (recorded in the model config only when on)
    init_from: Optional[str] = None              # card checkpoint dir (model.safetensors + config.json) to start the
                                                 # trunk from; mu head / readout / optimizer start fresh at step 0

    def __post_init__(self) -> None:
        _check("model.kind", self.kind, ("esmc", "small"))
        _check("model.mu_head", self.mu_head, ("global", "contextual", "none"))
        _check("model.fixation", self.fixation, ("kimura", "loglinear"))
        if self.qk_norm and self.kind != "small":
            raise ValueError("model.qk_norm applies to kind='small' only")
        if self.mu_qk_norm and self.mu_head != "contextual":
            raise ValueError("model.mu_qk_norm applies to mu_head='contextual' only")


@dataclass
class CardDataCfg:
    corpus: str = ""                             # substitution corpus (one file; `split` is a per-record field;
                                                 # .jsonl or .jsonl.zst — read transparently via data.io.open_text)
    mlm_data: Optional[str] = None               # broad MLM rehearsal corpus (two-forward co-train); omit for single-corpus
    arm_dir: Optional[str] = None                # dir with trellis eval-arm *_effect.jsonl (optional; unused for S9)
    group: str = "actinoS9"                      # fallback group label when the corpus carries no `group` field
    alphabet: str = "nt"                         # "nt": single-nt candidates (syn + nonsyn) | "aa": all 19*L AA
                                                 # changes, nonsyn records only, no mu (amino-acid-only ablation)
    lazy: bool = False                           # parse records on access (multi-million-record corpora)

    def __post_init__(self) -> None:
        _check("data.alphabet", self.alphabet, ("nt", "aa"))


@dataclass
class CardLossCfg:
    lambda_subst: float = 0.5                    # 0=MLM, 1=subst-only, (0,1)=co-train (clean best: 0.5)
    parent_dropout: float = 0.0                  # prob. of flipping the subst-loss weight to 0 per step
    label_smooth: float = 0.0                    # substitution-target label smoothing
    dropout: float = 0.0                         # ESM-C block-output dropout (OFF for the clean recipe)
    mlm_mask_only: bool = True                   # ESM-C-style mask-only MLM (clean best); False = BERT 80/10/10
    mlm_max_len: int = 1024


@dataclass
class CardOptimCfg:
    lr: float = 2.0e-3                           # LR for fresh params (readout, μ head, FiLM)
    backbone_lr: float = 1.0e-4                  # LR for the pretrained ESM-C trunk
    weight_decay: float = 0.05
    warmup: int = 100
    lr_scheduler: str = "cosine"                 # HF lr_scheduler_type
    grad_accum: int = 1
    kappa_lr: Optional[float] = None             # own no-decay group for readout.log_kappa at this LR (None = in
                                                 # the fresh group at `lr`, the S9 behavior)


@dataclass
class CardBankCfg:
    """A bank of substitution-weight experts, trained sequentially and ensembled at inference."""
    lambdas: list[float] = field(default_factory=list)   # one member per value; empty = no bank


@dataclass
class CardTrainCfg:
    run_name: str = "s9"
    out_dir: str = "runs"
    batch_size: int = 16
    steps: int = 3000
    save_steps: int = 500
    save_limit: int = 20
    num_workers: int = 4
    logging_steps: int = 200
    card_eval_steps: int = 250                   # held-out fixation info-gain -> card_curve.jsonl every N steps (0 = off)
    card_eval_train_limit: int = 2000
    card_eval_dfe_train_limit: int = 0           # train nonsyn fixations for the card DFE (0 = those in the IG subsample)
    card_eval_batch: int = 64
    balance_groups: bool = False                 # gene-balanced sampling (multi-gene generalist)
    seed: int = 42                               # deterministic init so sweep arms share one init
    bf16: bool = True                            # bf16 autocast on CUDA (False = fp32 training)
    tf32: bool = False                           # TF32 matmuls for fp32 training (float32_matmul_precision "high")
    report_to: str = "wandb"                     # HF report_to ("none" disables W&B)
    project: str = "manifold-s9"                 # W&B project
    resume_from: Optional[str] = None            # HF resume_from_checkpoint dir


@dataclass
class CardRunConfig:
    model: CardModelCfg = field(default_factory=CardModelCfg)
    data: CardDataCfg = field(default_factory=CardDataCfg)
    loss: CardLossCfg = field(default_factory=CardLossCfg)
    optim: CardOptimCfg = field(default_factory=CardOptimCfg)
    train: CardTrainCfg = field(default_factory=CardTrainCfg)
    bank: CardBankCfg = field(default_factory=CardBankCfg)

    def __post_init__(self) -> None:
        if self.data.alphabet == "aa" and self.model.mu_head != "none":   # AA candidates carry no mutation type
            raise ValueError("data.alphabet=aa has no mutation spectrum; set model.mu_head=none")
