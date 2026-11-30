"""HuggingFace ``PretrainedConfig`` for the manifold conditioned masked-AA model.

Mirrors the Omni-DNA pattern: a config with ``model_type`` + ``auto_map`` so the model loads as a native
``AutoModelForMaskedLM`` (``trust_remote_code=True``) and pushes to the Hub self-describing. Geometry
matches the from-scratch ``SmallConditionedMLM`` (d256 / L6 / adaLN, per-ligand z).
"""
from __future__ import annotations

from transformers import PretrainedConfig


class ManifoldConfig(PretrainedConfig):
    model_type = "manifold-mlm"

    def __init__(self, d_model: int = 256, n_layers: int = 6, n_heads: int = 4, mlp_ratio: int = 4,
                 dim_z: int = 16, seq_len: int = 18, vocab_size: int = 21, n_groups: int = 1,
                 pin_z: bool = False, mask_prob: float = 0.15, lambda_subst: float = 0.0,
                 kappa_init: float = 1.0, **kwargs):
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.dim_z = dim_z
        self.seq_len = seq_len
        self.vocab_size = vocab_size          # 21 = 20 AA + <mask>
        self.n_groups = n_groups              # per-ligand codes (1 = ligand-blind)
        self.pin_z = pin_z
        self.mask_prob = mask_prob
        self.lambda_subst = lambda_subst      # 0 = MLM, 1 = substitution-only, (0,1) = co-train
        self.kappa_init = kappa_init
        # so `AutoModelForMaskedLM.from_pretrained(..., trust_remote_code=True)` finds our classes
        self.auto_map = {
            "AutoConfig": "configuration_manifold.ManifoldConfig",
            "AutoModelForMaskedLM": "modeling_manifold.ManifoldForMaskedLM",
        }
        super().__init__(**kwargs)
