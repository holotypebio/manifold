"""The collaborator's original *from-scratch* landscape-conditioned masked-AA model, ported into manifold.

This is a faithful reimplementation of contour's ``MaskedAAModel`` ("ep72-d256-s0"): a small transformer
(~4.9M params, no pretrained backbone) over the 18-residue protein, conditioned on a per-ligand landscape
code ``z`` by adaLN-Zero (DiT-style). Reproduction target: Spearman(ell, true dg) ~ 0.51.

Vocabulary: the 20 sense amino acids in trellis canonical order (id == AA index), plus a MASK token at id 20
in the *input* vocabulary. The head predicts only the 20 sense AAs (never MASK). The variant score is the
wildtype-marginal log-odds  ell(p,v) = log p(v | context, z) - log p(r | context, z), read at one position on
the unmasked parent under identical context.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"          # matches contour.encode / trellis AA_INDEX
AA_TO_ID = {aa: i for i, aa in enumerate(AA_ORDER)}
VOCAB_SIZE = len(AA_ORDER)                 # 20 sense AAs (the head's output)
MASK_ID = VOCAB_SIZE                       # 20
MLM_VOCAB_SIZE = VOCAB_SIZE + 1            # 21 (20 AAs + mask), the input embedding size


def encode_protein(protein: str) -> list[int]:
    return [AA_TO_ID[aa] for aa in protein]


def _modulate(x, shift, scale):
    # x: (B, L, D); shift/scale: (B, D) -> broadcast over the sequence
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNBlock(nn.Module):
    """A transformer block with adaLN-Zero conditioning on z (identical to contour's).

    ``qk_norm=True`` adds QK-LayerNorm (Dehghani et al. 2023): each head's queries and keys pass through a LayerNorm
    with a learned gain (no bias) before the dot product, so the attention logits are bounded by the gains rather than
    growing with ||W_q|| ||W_k|| ||h||^2. Without it the lattice trunk's first-layer logits grow without bound under
    long lambda > 0 training until a saturated softmax makes the gradient explode (pinion
    ``notes/2026-11-23-trellis-instability.md``). The gains initialise to 1 without drawing random numbers, so a
    seed's other initial weights are the same with and without it. Off by default: the plain path is unchanged.
    """

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int, dim_z: int, qk_norm: bool = False) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = nn.LayerNorm(d_model // n_heads, elementwise_affine=True, bias=False)
            self.k_norm = nn.LayerNorm(d_model // n_heads, elementwise_affine=True, bias=False)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_ratio * d_model),
            nn.GELU(),
            nn.Linear(mlp_ratio * d_model, d_model),
        )
        # z -> (shift1, scale1, gate1, shift2, scale2, gate2); zero-init => block starts as identity
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim_z, 6 * d_model))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def _attend_qk_norm(self, h):
        """Self-attention with QK-LayerNorm, reusing ``self.attn``'s projections (same parameter layout)."""
        a = self.attn
        B, L, d = h.shape
        H = a.num_heads
        q, k, v = F.linear(h, a.in_proj_weight, a.in_proj_bias).chunk(3, dim=-1)
        q, k, v = (t.view(B, L, H, d // H).transpose(1, 2) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        o = F.scaled_dot_product_attention(q, k, v)              # scale 1/sqrt(d_head), as nn.MultiheadAttention
        return a.out_proj(o.transpose(1, 2).reshape(B, L, d))

    def forward(self, x, z):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(z).chunk(6, dim=-1)
        h = _modulate(self.norm1(x), shift1, scale1)
        if self.qk_norm:
            attn_out = self._attend_qk_norm(h)
        else:
            attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + gate1.unsqueeze(1) * attn_out
        h = _modulate(self.norm2(x), shift2, scale2)
        x = x + gate2.unsqueeze(1) * self.mlp(h)
        return x


class LigandConditioner(nn.Module):
    """A learned per-ligand embedding z (one row per ligand)."""

    def __init__(self, n_ligands: int, dim_z: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(n_ligands, dim_z)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, ligand_ids):
        return self.embed(ligand_ids)              # (B, dim_z)

    def mean_z(self):
        return self.embed.weight.mean(0, keepdim=True)   # held-out ligand fallback


class SmallConditionedMLM(nn.Module):
    """p_theta(a_p | a_{\\p}, z): z-conditional masked amino-acid model over the 18-mer (BERT MLM)."""

    def __init__(self, d_model: int = 256, n_layers: int = 6, n_heads: int = 4,
                 mlp_ratio: int = 4, dim_z: int = 16, seq_len: int = 18, qk_norm: bool = False) -> None:
        super().__init__()
        self.tok = nn.Embedding(MLM_VOCAB_SIZE, d_model)          # 21: 20 AAs + mask
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(AdaLNBlock(d_model, n_heads, mlp_ratio, dim_z, qk_norm=qk_norm)
                                    for _ in range(n_layers))
        self.norm_out = nn.LayerNorm(d_model, elementwise_affine=False)
        self.head = nn.Linear(d_model, VOCAB_SIZE)               # logits over the 20 sense AAs

    def forward(self, tokens, z):
        # tokens: (B, L) long in [0, 20] (20 = MASK); z: (B, dim_z)
        x = self.tok(tokens) + self.pos[:, : tokens.shape[1]]
        for block in self.blocks:
            x = block(x, z)
        return self.head(self.norm_out(x))                       # (B, L, 20)


class TinyTokenizer:
    """Minimal tokenizer over the 20-AA + MASK alphabet (no special tokens, fixed 18-mer), presenting just
    the surface the manifold data pipeline uses: __call__, get_special_tokens_mask, mask_token_id, len."""

    mask_token_id = MASK_ID

    def __len__(self):
        return MLM_VOCAB_SIZE                                    # 21

    def __call__(self, seqs, return_tensors="pt", padding=True, truncation=False, max_length=None):
        import torch
        if truncation and max_length is not None:
            seqs = [s[:max_length] for s in seqs]
        ids = torch.tensor([[AA_TO_ID.get(a, MASK_ID) for a in s] for s in seqs], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def get_special_tokens_mask(self, ids, already_has_special_tokens=True):
        return [0] * len(ids)                                    # no specials -> residue pos == token pos

    def convert_tokens_to_ids(self, aa):
        return AA_TO_ID.get(aa, MASK_ID)

    def save_pretrained(self, *args, **kwargs):
        return ()                                                # fixed alphabet: nothing to persist (HF Trainer hook)


def mask_8010(tokens: torch.Tensor, rate: float = 0.15, mask_only: bool = False):
    """contour's MLM masking for the small model (``contour.mlm.apply_mask_8010`` / ``apply_mask``): select
    each position w.p. ``rate`` plus one forced position per row (>=1 selected), then BERT 80/10/10 -- 80%
    MASK, 10% a random *sense* AA (ids 0..19, never MASK), 10% kept -- or all MASK when ``mask_only``.
    Returns ``(inputs, labels)`` with labels = -100 off the selected positions (the ``mask_tokens`` contract)."""
    device = tokens.device
    sel = torch.rand(tokens.shape, device=device) < rate
    rows = torch.arange(len(tokens), device=device)
    cols = torch.randint(tokens.size(1), (len(tokens),), device=device)
    sel[rows, cols] = True                                       # >=1 selected per row
    inputs = tokens.clone()
    if mask_only:
        inputs[sel] = MASK_ID
    else:
        r = torch.rand(tokens.shape, device=device)
        rand_pos = sel & (r >= 0.8) & (r < 0.9)                  # r >= 0.9 kept unchanged
        inputs[sel & (r < 0.8)] = MASK_ID
        inputs[rand_pos] = torch.randint(0, MASK_ID, (int(rand_pos.sum()),), device=device)
    labels = torch.full_like(tokens, -100)
    labels[sel] = tokens[sel]
    return inputs, labels


class SmallTrunk(nn.Module):
    """The from-scratch model as a self-contained conditioned trunk (owns its per-ligand z), matching the
    ESMCConditionedPLM interface (forward(input_ids, attention_mask, group) -> logits; tokenizer; log_probs;
    aa_to_id; mask_id) so the shared trainer / eval / losses work unchanged."""

    def __init__(self, n_groups: int = 1, *, dim_z: int = 16, d_model: int = 256, n_layers: int = 6,
                 n_heads: int = 4, mlp_ratio: int = 4, seq_len: int = 18, qk_norm: bool = False, freeze="none",
                 pin_z: bool = False, z_source: str = "ligand", graph_path=None) -> None:
        super().__init__()
        # named ``core`` (not ``model``) so the trainer's "plm.model." backbone-LR split leaves the whole
        # from-scratch model in the full-LR group.
        self.core = SmallConditionedMLM(d_model, n_layers, n_heads, mlp_ratio, dim_z, seq_len, qk_norm=qk_norm)
        self.pin_z = pin_z                                       # ligand-blind: one shared code, group ignored
        self.z_source = z_source                                 # "ligand" | "tree" (GNN) | "none" (z = 0)
        self.dim_z = dim_z
        if z_source == "none":
            pass                                                 # contour's NullConditioner: z = 0, no params
        elif z_source == "tree":
            from .tree_encoder import StructuralTreeEncoder
            if graph_path is None:
                raise ValueError("z_source='tree' requires graph_path (a cached tree-graph bundle)")
            self.tree_encoder = StructuralTreeEncoder(torch.load(graph_path, weights_only=False), dim_z=dim_z)
        else:
            self.group_embed = nn.Embedding(1 if pin_z else n_groups, dim_z)
            nn.init.normal_(self.group_embed.weight, std=0.02)
        self.tokenizer = TinyTokenizer()
        self.aa_to_id = dict(AA_TO_ID)
        self.mask_id = MASK_ID

    def _z(self, group):
        if self.z_source == "none":                             # ligand-blind z = 0 (adaLN reads only its bias)
            return self.core.pos.new_zeros(1, self.dim_z)
        if self.z_source == "tree":                             # GNN codes from tree structure, one per group
            codes = self.tree_encoder()
            return codes.mean(0, keepdim=True) if group is None else codes[group]
        if self.pin_z:
            return self.group_embed.weight[0:1]                 # single shared z, ligand identity ignored
        if group is None:
            return self.group_embed.weight.mean(0, keepdim=True)
        return self.group_embed(group)

    def forward(self, input_ids, attention_mask=None, group=None):
        return self.core(input_ids, self._z(group))              # (B, L, 20)

    @torch.no_grad()
    def log_probs(self, sequences, *, group=None, device=None):
        device = device or next(self.parameters()).device
        ids = torch.tensor([[AA_TO_ID[a] for a in s] for s in sequences], device=device)
        g = None
        if group is not None:
            g = group if torch.is_tensor(group) else torch.as_tensor([group] * len(sequences), device=device)
        return torch.log_softmax(self.forward(ids, None, g).float(), dim=-1)   # (B, L, 20)
