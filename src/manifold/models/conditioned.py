"""ConditionedPLM: an ESM trunk modulated by a per-group code z (the ligand / gene analog).

Which substitution fixes depends on the *landscape* (the ligand, the gene, the selective context), so an
unconditioned trunk pools contradictory signals across groups and can underperform the raw ESM prior. This
wraps the ESM encoder with a learned per-group embedding z and a **FiLM** modulation of the per-residue
hidden states (``h -> h * (1 + gamma(z)) + beta(z)``), then reuses ESM's own masked-LM head. The FiLM layer
is zero-initialized, so at init the model is *exactly* the base ESM (unconditioned); training then learns
per-group modulation.

Held-out groups (no learned z) fall back to the MEAN training embedding, mirroring the lookup model's mean-z
fallback — so a never-seen ligand still gets a valid, if generic, conditioning code.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .plm import PLM


class ConditionedPLM(nn.Module):
    def __init__(self, name, n_groups: int, *, dim_z: int = 32, freeze="none",
                 trust_remote_code: bool = False, _plm: PLM | None = None) -> None:
        super().__init__()
        self.plm = _plm if _plm is not None else PLM(name, freeze=freeze, trust_remote_code=trust_remote_code)
        self.tokenizer = self.plm.tokenizer
        self.aa_to_id = self.plm.aa_to_id
        H = self.plm.model.config.hidden_size
        self.group_embed = nn.Embedding(n_groups, dim_z)
        nn.init.normal_(self.group_embed.weight, std=0.02)
        self.film = nn.Linear(dim_z, 2 * H)
        nn.init.zeros_(self.film.weight)             # FiLM starts as identity -> base ESM at init
        nn.init.zeros_(self.film.bias)

    @classmethod
    def from_plm(cls, plm: PLM, n_groups: int, *, dim_z: int = 32) -> "ConditionedPLM":
        """Wrap an already-loaded PLM (avoids reloading the ESM weights)."""
        return cls(plm.name, n_groups, dim_z=dim_z, _plm=plm)

    def _z(self, group: torch.Tensor | None) -> torch.Tensor:
        if group is None:                            # held-out group -> mean training code
            return self.group_embed.weight.mean(0, keepdim=True)
        return self.group_embed(group)

    def forward(self, input_ids, attention_mask=None, group=None):
        h = self.plm.model.esm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        gamma, beta = self.film(self._z(group)).chunk(2, dim=-1)      # (B|1, H) each
        h = h * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)          # FiLM over residues
        return self.plm.model.lm_head(h)                             # (B, L, V) tokenizer vocab

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def log_probs(self, sequences: list[str], *, group=None, device=None) -> torch.Tensor:
        """Per-residue log-probs (B, L, V), specials stripped, conditioned on ``group`` (int/tensor or None
        for the mean-z fallback)."""
        device = device or next(self.parameters()).device
        enc = self.tokenizer(sequences, return_tensors="pt", padding=True)
        input_ids, attn = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        g = None
        if group is not None:
            g = torch.as_tensor([group] * len(sequences), device=device) if not torch.is_tensor(group) else group
        logp = torch.log_softmax(self.forward(input_ids, attn, g).float(), dim=-1)
        special = torch.tensor(
            [self.tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True)
             for ids in input_ids.tolist()], device=device, dtype=torch.bool)
        keep = ~special
        L = int(keep[0].sum())
        return logp[keep].reshape(len(sequences), L, logp.size(-1))
