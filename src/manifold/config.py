"""Typed configuration schema (dataclasses). Loaded from YAML and overridable on the CLI via OmegaConf,
so ``manifold train --config configs/train_cotrain.yaml train.lambda_subst=0.27`` just works.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ModelCfg:
    kind: str = "hf"                             # "hf" (ESM-2/HF) | "esmc" (native ESM-C) | "small" (from-scratch)
    name: str = "facebook/esm2_t30_150M_UR50D"   # HF id, "esmc_300m", or "small"
    freeze: str = "none"                          # "none" (full FT) | "all" | "N" (top-N layers)
    trust_remote_code: bool = False              # True for ESM++ (ESM-C)
    conditioned: bool = False                    # FiLM-condition the trunk on a per-group code z
    dim_z: int = 32                              # conditioning code width (when conditioned)
    pin_z: bool = False                          # ligand-BLIND control: share one z across all ligands (no encoding)
    # from-scratch small model (kind="small") — contour MaskedAAModel geometry
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    mlp_ratio: int = 4
    seq_len: int = 18


@dataclass
class DataCfg:
    mode: str = "mlm"                            # "mlm" | "cotrain"
    sequences: Optional[str] = None             # mlm: FASTA / one-per-line text
    substitutions: Optional[str] = None         # cotrain: JSONL substitution corpus
    eval_substitutions: Optional[str] = None    # optional held-out JSONL for the report card
    eval_arms: Dict[str, str] = field(default_factory=dict)  # arm_name -> folded-effect JSONL (inline eval)
    eval_limit: int = 200                       # cap records/arm for the inline eval (speed)
    max_len: int = 1024
    mlm_probability: float = 0.15


@dataclass
class OptimCfg:
    lr: float = 3e-4                            # LR for fresh params (readout, heads, small model)
    backbone_lr: Optional[float] = 2e-5         # LR for the pretrained trunk (None -> use lr)
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    schedule: str = "cosine"                    # "cosine" | "constant"
    lr_floor: float = 0.05
    grad_clip: float = 1.0


@dataclass
class WandbCfg:
    enabled: bool = False
    project: str = "manifold"
    name: Optional[str] = None
    entity: Optional[str] = None
    mode: str = "online"                        # "online" | "offline" | "disabled"


@dataclass
class TrainCfg:
    steps: int = 10000
    batch_size: int = 16
    num_workers: int = 4                        # DataLoader workers (parallel collate)
    lambda_subst: float = 0.0                   # 0 = MLM, 1 = substitution-only, (0,1) = co-train
    kappa_init: float = 1.0
    eval_every: int = 1000                      # run the inline report-card eval every N steps
    save_every: int = 1000
    log_every: int = 50
    seed: int = 0
    out_dir: str = "runs/exp"
    bf16: bool = True


@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    wandb: WandbCfg = field(default_factory=WandbCfg)
