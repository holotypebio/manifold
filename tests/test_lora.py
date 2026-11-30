import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch
from torch import nn

from manifold.models.lora import (
    DEFAULT_TARGETS, LoRALinear, apply_lora, lora_rank_from_state_dict, verify_lora_loaded,
)


class _Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.layernorm_qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3 * d))
        self.out_proj = nn.Linear(d, d)


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.attn = _Attn(d)
        self.mlp = nn.Linear(d, d)                 # must be left alone


class _Trunk(nn.Module):
    """Minimal stand-in with the attribute path apply_lora walks."""

    def __init__(self, d=8, n=3):
        super().__init__()
        self.model = nn.Module()
        self.model.transformer = nn.Module()
        self.model.transformer.blocks = nn.ModuleList([_Block(d) for _ in range(n)])


def test_zero_init_is_identity_at_step_0():
    base = nn.Linear(6, 4)
    x = torch.randn(2, 6)
    lora = LoRALinear(base, r=2, alpha=4)
    # B is zero, so the residual contributes nothing until something is learned
    assert torch.allclose(lora(x), base(x))


def test_residual_is_nonzero_once_b_is_set():
    base = nn.Linear(6, 4)
    x = torch.randn(2, 6)
    lora = LoRALinear(base, r=2, alpha=4)
    with torch.no_grad():
        lora.B.normal_()
    assert not torch.allclose(lora(x), base(x))
    # and the module equals its merged single matrix
    merged = nn.Linear(6, 4)
    with torch.no_grad():
        merged.weight.copy_(lora.merged_weight())
        merged.bias.copy_(base.bias)
    assert torch.allclose(lora(x), merged(x), atol=1e-6)


def test_base_frozen_adapter_trainable():
    lora = LoRALinear(nn.Linear(6, 4), r=2)
    assert not any(p.requires_grad for p in lora.base.parameters())
    assert lora.A.requires_grad and lora.B.requires_grad


def test_rank_must_be_positive():
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), r=0)


def test_apply_lora_wraps_attention_only():
    t = _Trunk(d=8, n=3)
    n = apply_lora(t, r=4)
    assert n == 3 * len(DEFAULT_TARGETS)
    for blk in t.model.transformer.blocks:
        assert isinstance(blk.attn.layernorm_qkv[1], LoRALinear)
        assert isinstance(blk.attn.out_proj, LoRALinear)
        assert not isinstance(blk.mlp, LoRALinear)        # MLPs untouched


def test_apply_lora_last_n_and_idempotence():
    t = _Trunk(d=8, n=4)
    assert apply_lora(t, r=4, last_n=2) == 2 * len(DEFAULT_TARGETS)
    assert not isinstance(t.model.transformer.blocks[0].attn.out_proj, LoRALinear)
    assert isinstance(t.model.transformer.blocks[-1].attn.out_proj, LoRALinear)
    # re-applying must not stack an adapter on an adapter
    assert apply_lora(t, r=4, last_n=2) == 0


def test_wrapped_trunk_forward_unchanged_at_init():
    t = _Trunk(d=8, n=2)
    x = torch.randn(2, 5, 8)
    blk = t.model.transformer.blocks[0]
    before = blk.attn.out_proj(x)
    apply_lora(t, r=4)
    assert torch.allclose(blk.attn.out_proj(x), before)


def test_rank_round_trips_through_the_state_dict():
    t = _Trunk(d=8, n=2)
    apply_lora(t, r=6)
    assert lora_rank_from_state_dict(t.state_dict()) == 6
    assert lora_rank_from_state_dict(_Trunk(d=8, n=2).state_dict()) is None


def test_verify_catches_adapters_that_did_not_load():
    trained = _Trunk(d=8, n=2)
    apply_lora(trained, r=4)
    with torch.no_grad():
        for p in trained.parameters():
            if p.dim() == 2:
                p.normal_()
    sd = trained.state_dict()

    fresh = _Trunk(d=8, n=2)
    apply_lora(fresh, r=lora_rank_from_state_dict(sd))
    fresh.load_state_dict(sd, strict=False)
    verify_lora_loaded(fresh, sd)                      # loaded properly -> silent

    unwrapped = _Trunk(d=8, n=2)                       # forgot to re-wrap before loading
    unwrapped.load_state_dict(sd, strict=False)
    with pytest.raises(RuntimeError, match="did not load"):
        verify_lora_loaded(unwrapped, sd)
