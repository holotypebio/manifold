"""``ManifoldForMaskedLM`` — the conditioned masked-AA model as a native HuggingFace ``PreTrainedModel``.

Wrapping it this way (config_class + ``MaskedLMOutput`` forward + Auto-class registration) makes it a
first-class ``AutoModelForMaskedLM`` — so the standard ``transformers.Trainer`` (and all its optimizations:
gradient checkpointing, torch.compile, fused AdamW, DeepSpeed/FSDP, bf16) trains it, while the custom
substitution objective is supplied by ``SubstitutionTrainer.compute_loss`` (see trainer.py).

The transformer core + per-ligand z reuse the proven ``SmallConditionedMLM`` (adaLN-Zero). For a fully
self-contained Hub push, inline that architecture here; for in-repo training the import is fine.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForMaskedLM, PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput

from ..losses.readout import KappaReadout
from ..losses.substitution import co_loss, substitution_log_odds
from ..models.small_mlm import SmallConditionedMLM
from .configuration_manifold import ManifoldConfig


class ManifoldForMaskedLM(PreTrainedModel):
    config_class = ManifoldConfig
    supports_gradient_checkpointing = True

    def __init__(self, config: ManifoldConfig) -> None:
        super().__init__(config)
        self.core = SmallConditionedMLM(config.d_model, config.n_layers, config.n_heads,
                                        config.mlp_ratio, config.dim_z, config.seq_len)
        self.group_embed = nn.Embedding(1 if config.pin_z else config.n_groups, config.dim_z)
        nn.init.normal_(self.group_embed.weight, std=0.02)
        self.readout = KappaReadout(kappa_init=config.kappa_init, n_groups=config.n_groups)
        from ..models.small_mlm import AA_TO_ID
        self.aa_to_id = dict(AA_TO_ID)                                   # for SubstitutionDataset (eval)
        self.post_init()

    def _init_weights(self, module):
        pass                                                            # submodules self-initialize (keep the
        #                                                                 adaLN/FiLM zero-inits and readout)

    def _z(self, group):
        if self.config.pin_z:
            return self.group_embed.weight[0:1]
        if group is None:
            return self.group_embed.weight.mean(0, keepdim=True)
        return self.group_embed(group)

    def per_position_logits(self, input_ids, group=None):
        """(B, L, 20) logits over sense AAs — what the substitution readout reads."""
        return self.core(input_ids, self._z(group))

    @torch.no_grad()
    def log_probs(self, sequences, *, group=None, device=None):
        """(B, L, 20) log-probs for the report card (fit_kappa / report_card interface)."""
        from ..models.small_mlm import AA_TO_ID
        device = device or next(self.parameters()).device
        ids = torch.tensor([[AA_TO_ID[a] for a in s] for s in sequences], device=device)
        g = None if group is None else (group if torch.is_tensor(group)
                                        else torch.as_tensor([group] * len(sequences), device=device))
        return torch.log_softmax(self.per_position_logits(ids, g).float(), dim=-1)

    def forward(self, input_ids, attention_mask=None, group=None, labels=None, seq_ids=None,
                pos=None, ref_id=None, var_id=None, target=None, valid=None, **kwargs):
        """The co-training loss lives here (one forward) so DDP syncs every param — core, group_embed AND
        readout — in a single wrapped pass. ``input_ids`` are the masked tokens (MLM term); ``seq_ids`` the
        clean parent + candidate fields (substitution term). loss = (1-λ)·L_MLM + λ·L_subst."""
        lam = float(self.config.lambda_subst)
        logits = self.per_position_logits(input_ids, group)             # (B, L, 20) on the masked input
        l_mlm = l_subst = None
        if labels is not None and lam < 1.0:
            l_mlm = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
        if lam > 0.0 and seq_ids is not None:                           # fixation readout over candidates
            logp = torch.log_softmax(self.per_position_logits(seq_ids, group).float(), dim=-1)
            ell = substitution_log_odds(logp, pos, ref_id, var_id)
            l_subst = self.readout.nll(ell, target, valid=valid, group=group).mean()
        loss = co_loss(l_mlm, l_subst, lam) if (l_mlm is not None or l_subst is not None) else None
        return MaskedLMOutput(loss=loss, logits=logits)


# Register so `AutoModelForMaskedLM.from_pretrained(..., trust_remote_code=True)` and the Trainer resolve it.
AutoConfig.register("manifold-mlm", ManifoldConfig, exist_ok=True)
AutoModelForMaskedLM.register(ManifoldConfig, ManifoldForMaskedLM, exist_ok=True)
