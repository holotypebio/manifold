"""ESM-C trunk (native evolutionaryscale `esm` package) with per-group FiLM conditioning.

ESM-C isn't a transformers ``AutoModel`` (ESM++ / Synthyra is transformers-native but currently pinned to an
older transformers), so this uses the official ``esm`` package: ``ESMC.from_pretrained("esmc_300m")``. Same
interface as ``ConditionedPLM`` (forward -> per-token logits, ``log_probs``, ``tokenizer``, ``aa_to_id``,
freeze), so the trainer/eval/losses are unchanged.

Structure: ``embed -> transformer -> sequence_head``. We take the transformer output (``.embeddings``),
FiLM-modulate it by the per-group code z, and apply ESM-C's own ``sequence_head``. FiLM is zero-init so init
== base ESM-C; ``freeze`` in {"none","all",N} unfreezes the top-N transformer blocks. Run under the contour
venv (which has ``esm`` + accelerate + omegaconf).
"""
from __future__ import annotations

import torch
import torch.nn as nn

AA = "ACDEFGHIKLMNPQRSTVWY"


class ESMCConditionedPLM(nn.Module):
    def __init__(self, name: str = "esmc_300m", n_groups: int = 1, *, dim_z: int = 32,
                 freeze="none", pin_z: bool = False, keep_blocks=None, arch=None,
                 z_source: str = "ligand", graph_path=None) -> None:
        """``keep_blocks=N`` truncates the pretrained ESM-C to its first N transformer blocks (drop layers,
        keep their weights). ``arch={d_model,n_heads,n_layers}`` builds a fresh, narrower ESM-C from scratch
        (for sizes below the ~12M single-block floor). FiLM adapts to whatever the hidden width is.

        ``z_source="tree"`` replaces the per-ligand embedding with a StructuralTreeEncoder (GNN over the
        evolutionary tree, loaded from the cached bundle at ``graph_path``) — the conditioning code becomes a
        function of tree structure, not ligand identity."""
        super().__init__()
        from esm.models.esmc import ESMC
        self.name = name
        self.pin_z = pin_z                                       # ligand-blind: one shared code, group ignored
        self.z_source = z_source
        if arch:                                                 # from-scratch narrow ESM-C
            from esm.tokenization import get_esmc_model_tokenizers
            self.model = ESMC(d_model=arch["d_model"], n_heads=arch["n_heads"], n_layers=arch["n_layers"],
                              tokenizer=get_esmc_model_tokenizers(), use_flash_attn=False).float()
        else:
            self.model = ESMC.from_pretrained(name).float()      # 'model' -> matches trainer's plm.model. split
            if keep_blocks:                                      # drop layers from the pretrained model
                self.model.transformer.blocks = nn.ModuleList(list(self.model.transformer.blocks)[:keep_blocks])
        self.tokenizer = self.model.tokenizer
        self.aa_to_id = {aa: self.tokenizer.convert_tokens_to_ids(aa) for aa in AA}
        self.mask_id = self.tokenizer.mask_token_id
        H = self.model.embed.weight.shape[1]                     # 960
        if z_source == "tree":                                   # GNN over the tree replaces the ligand lookup
            import torch as _torch
            from .tree_encoder import StructuralTreeEncoder
            if graph_path is None:
                raise ValueError("z_source='tree' requires graph_path (a cached tree-graph bundle)")
            self.tree_encoder = StructuralTreeEncoder(_torch.load(graph_path, weights_only=False), dim_z=dim_z)
        elif z_source == "none":                                 # unconditional: no z, no FiLM at all
            pass
        else:
            self.group_embed = nn.Embedding(1 if pin_z else n_groups, dim_z)
            nn.init.normal_(self.group_embed.weight, std=0.02)
        if z_source != "none":
            self.film = nn.Linear(dim_z, 2 * H)
            nn.init.zeros_(self.film.weight)                     # FiLM identity -> base ESM-C at init
            nn.init.zeros_(self.film.bias)
        self._apply_freeze(freeze)

    def _blocks(self):
        return self.model.transformer.blocks

    def _apply_freeze(self, freeze) -> None:
        if freeze == "none":
            return
        for p in self.model.parameters():
            p.requires_grad_(False)
        if freeze == "all":
            return
        for blk in list(self._blocks())[-int(freeze):]:          # unfreeze top-N transformer blocks
            for p in blk.parameters():
                p.requires_grad_(True)

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _z(self, group):
        if self.z_source == "tree":                              # GNN codes, one per group (from tree structure)
            codes = self.tree_encoder()                          # (n_groups, dim_z)
            return codes.mean(0, keepdim=True) if group is None else codes[group]
        if self.pin_z:
            return self.group_embed.weight[0:1]                  # single shared z, ligand identity ignored
        return self.group_embed.weight.mean(0, keepdim=True) if group is None else self.group_embed(group)

    def forward(self, input_ids, attention_mask=None, group=None):
        h = self.model(input_ids).embeddings                     # (B, L, 960) transformer output
        if self.z_source != "none":                              # "none" -> unconditional (no FiLM)
            gamma, beta = self.film(self._z(group)).chunk(2, dim=-1)
            h = h * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)  # FiLM by z
        return self.model.sequence_head(h)                       # (B, L, V) ESM-C's own head

    @torch.no_grad()
    def log_probs(self, sequences: list[str], *, group=None, device=None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        input_ids = self.tokenizer(sequences, return_tensors="pt", padding=True)["input_ids"].to(device)
        g = None
        if group is not None:
            g = torch.as_tensor([group] * len(sequences), device=device) if not torch.is_tensor(group) else group
        logp = torch.log_softmax(self.forward(input_ids, None, g).float(), dim=-1)
        special = torch.tensor(
            [self.tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True)
             for ids in input_ids.tolist()], device=device, dtype=torch.bool)
        keep = ~special
        L = int(keep[0].sum())
        return logp[keep].reshape(len(sequences), L, logp.size(-1))
