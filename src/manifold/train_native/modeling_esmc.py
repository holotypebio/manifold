"""``ESMCForMaskedLM`` — native ESM-C (300M) as a HuggingFace ``PreTrainedModel`` for the Trainer path.

Wraps the existing ``ESMCConditionedPLM`` (native evolutionaryscale ESM-C + per-ligand FiLM) + the Kimura
readout, and computes the co-train loss in a single forward (DDP-correct, like ManifoldForMaskedLM). So the
300M model trains through the standard ``transformers.Trainer`` + ``SubstitutionTrainer`` with its
optimizations (bf16, fused AdamW, DDP/FSDP, W&B).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput

from ..losses.readout import KappaReadout
from ..losses.substitution import co_loss, substitution_log_odds
from ..models.esmc import ESMCConditionedPLM


class ESMCMLMConfig(PretrainedConfig):
    model_type = "esmc-mlm"

    def __init__(self, esmc_name: str = "esmc_300m", freeze: str = "6", dim_z: int = 32, n_groups: int = 1,
                 lambda_subst: float = 0.0, mask_prob: float = 0.15, kappa_init: float = 1.0,
                 pin_z: bool = False, keep_blocks=None, arch=None,
                 z_source: str = "ligand", graph_path=None, label_smooth: float = 0.1,
                 mu_head: str = "global", fixation: str = "kimura", alphabet: str = "nt", kind: str = "esmc",
                 small_arch=None, mu_qk_norm: bool = False, **kwargs):
        self.kind = kind                      # "esmc" (pretrained ESM-C) | "small" (from-scratch SmallTrunk)
        self.small_arch = small_arch          # kind="small": {d_model, n_layers, n_heads, mlp_ratio, seq_len}
        self.esmc_name = esmc_name
        self.freeze = freeze
        self.dim_z = dim_z
        self.n_groups = n_groups
        self.lambda_subst = lambda_subst
        self.mask_prob = mask_prob
        self.kappa_init = kappa_init
        self.pin_z = pin_z
        self.keep_blocks = keep_blocks        # reduce pretrained: keep first N transformer blocks
        self.arch = arch                      # or build a from-scratch narrow ESM-C: {d_model,n_heads,n_layers}
        self.z_source = z_source              # "ligand" (per-group embed) | "tree" (GNN over the tree graph)
        self.graph_path = graph_path          # cached tree-graph bundle for z_source="tree"
        self.label_smooth = label_smooth      # smoothing for the aggregated soft-target substitution loss
        self.mu_head = mu_head                # "global" (learned 12-vector) | "contextual" (per-parent DNA head)
                                              # | "none" (mu = 1)
        self.fixation = fixation              # "kimura" phi(gamma) | "loglinear" exp(gamma)
        self.alphabet = alphabet              # "nt" | "aa" (provenance; the dataset builds the candidates)
        if mu_qk_norm:                        # contextual head with QK-LayerNorm; only when on (plain configs as before)
            self.mu_qk_norm = True
        super().__init__(**kwargs)


class ESMCForMaskedLM(PreTrainedModel):
    config_class = ESMCMLMConfig
    supports_gradient_checkpointing = False

    def __init__(self, config: ESMCMLMConfig) -> None:
        super().__init__(config)
        if getattr(config, "kind", "esmc") == "small":                # from-scratch contour MaskedAAModel geometry
            from ..models.small_mlm import SmallTrunk
            self.trunk = SmallTrunk(config.n_groups, dim_z=config.dim_z, pin_z=config.pin_z,
                                    z_source=config.z_source, graph_path=config.graph_path,
                                    **(config.small_arch or {}))
        else:
            self.trunk = ESMCConditionedPLM(config.esmc_name, config.n_groups, dim_z=config.dim_z,
                                            freeze=config.freeze, pin_z=config.pin_z,
                                            keep_blocks=config.keep_blocks, arch=config.arch,
                                            z_source=config.z_source, graph_path=config.graph_path)
        self.readout = KappaReadout(kappa_init=config.kappa_init, n_groups=config.n_groups,
                                    law=getattr(config, "fixation", "kimura"))
        if getattr(config, "mu_head", "global") == "contextual":       # per-parent DNA mutation-spectrum head
            from ..models.mu_head import MuHead
            self.mu_head = MuHead(qk_norm=bool(getattr(config, "mu_qk_norm", False)))
        self.tokenizer = self.trunk.tokenizer                          # ESM alphabet (33, <cls>/<eos>) or TinyTokenizer

    def _mu(self, mu_type, dna_ids, dna_mask):
        """Per-candidate mu weights (B, C): the contextual DNA head when present + DNA given, else the global
        12-vector; None (mu = 1) when the corpus carries no mu_type (legacy, AA candidates) or mu_head="none"."""
        if mu_type is None or getattr(self.config, "mu_head", "global") == "none":
            return None
        if getattr(self, "mu_head", None) is not None and dna_ids is not None:
            return self.readout.mu_from_spectrum(self.mu_head(dna_ids, dna_mask), mu_type)
        return self.readout.mu_from_type(mu_type)

    def _init_weights(self, module):
        pass                                                            # keep pretrained ESM-C + FiLM zero-init

    def forward(self, input_ids, attention_mask=None, group=None, labels=None, seq_ids=None,
                pos=None, ref_id=None, var_id=None, target=None, valid=None, soft_target=None,
                mu_type=None, role=None, dna_ids=None, dna_mask=None, **kwargs):
        lam = float(self.config.lambda_subst)
        logits = self.trunk(input_ids, attention_mask, group)          # (B, L, V) on the masked input
        l_mlm = l_subst = None
        if labels is not None and lam < 1.0:
            l_mlm = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        if lam > 0.0 and seq_ids is not None:
            logp = torch.log_softmax(self.trunk(seq_ids, attention_mask, group).float(), dim=-1)
            ell = substitution_log_odds(logp, pos, ref_id, var_id)
            mu = self._mu(mu_type, dna_ids, dna_mask)                  # v4 mutation spectrum (global or contextual)
            if role is not None:
                valid = valid & (role != -2)                           # v4: exclude nonsense candidates (phi=0)
            if soft_target is not None:                                # denoised: soft empirical target
                eps = float(self.config.label_smooth)
                q = soft_target.float()
                if eps > 0:                                            # smooth toward uniform over valid candidates
                    nvalid = valid.float().sum(-1, keepdim=True).clamp_min(1.0)
                    q = (1.0 - eps) * q + eps * valid.float() / nvalid
                l_subst = self.readout.soft_nll(ell, q, mu=mu, valid=valid, group=group).mean()
            else:
                l_subst = self.readout.nll(ell, target, mu=mu, valid=valid, group=group).mean()
        loss = co_loss(l_mlm, l_subst, lam) if (l_mlm is not None or l_subst is not None) else None
        return MaskedLMOutput(loss=loss, logits=logits)
