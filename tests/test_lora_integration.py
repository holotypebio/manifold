"""LoRA against the real ESM-C trunk, not a stand-in.

``tests/test_lora.py`` uses a minimal module with the same attribute paths, which is fast and runs
anywhere but cannot catch the failure that matters most: ``apply_lora`` addresses
``attn.layernorm_qkv.1`` and ``attn.out_proj`` by name, so an upstream rename would leave the unit
tests green while wrapping nothing in production.

Skipped unless ESM-C and a GPU are both available, so it is an opt-in integration check rather than
part of the default run.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("esm")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

from manifold.models.lora import apply_lora, lora_rank_from_state_dict          # noqa: E402

ESMC = "esmc_300m"


@pytest.fixture(scope="module")
def trunk():
    from manifold.models.esmc import ESMCConditionedPLM
    return ESMCConditionedPLM(ESMC, 1, dim_z=32, freeze="all", z_source="none").to("cuda")


def test_target_paths_still_exist_on_the_real_model(trunk):
    blk = list(trunk._blocks())[0]
    assert isinstance(blk.attn.layernorm_qkv[1], torch.nn.Linear)
    assert isinstance(blk.attn.out_proj, torch.nn.Linear)


def test_wrapping_is_exactly_identity_and_adapters_are_all_that_trains(trunk):
    ids = trunk.tokenizer(["MKTAYIAKQRQISFVK"], return_tensors="pt")["input_ids"].to("cuda")
    with torch.no_grad():
        before = trunk(ids, None, None).clone()
    assert sum(p.numel() for p in trunk.parameters() if p.requires_grad) == 0   # freeze="all"

    n = apply_lora(trunk, r=8)
    trunk.to("cuda")
    assert n == 2 * len(list(trunk._blocks()))                                  # both projections

    with torch.no_grad():                                                       # bit-exact identity
        assert torch.equal(trunk(ids, None, None), before)

    names = [x for x, p in trunk.named_parameters() if p.requires_grad]
    assert names and all(x.endswith(".A") or x.endswith(".B") for x in names)
    assert lora_rank_from_state_dict(trunk.state_dict()) == 8


def test_a_starts_training_only_after_b_leaves_zero(trunk):
    """The consequence of the zero-init: dL/dA is proportional to B, so A is dormant on step 1.

    Worth pinning -- "half the adapters get no gradient" looks like a bug on first sight, and the
    real bug it would hide is A *never* training.
    """
    ids = trunk.tokenizer(["MKTAYIAKQRQISFVK"], return_tensors="pt")["input_ids"].to("cuda")
    if not any(x.endswith(".A") for x, _ in trunk.named_parameters()):
        apply_lora(trunk, r=8)
        trunk.to("cuda")
    opt = torch.optim.AdamW([p for p in trunk.parameters() if p.requires_grad], lr=1e-3)

    def with_grad(suffix):
        return sum(1 for x, p in trunk.named_parameters()
                   if x.endswith(suffix) and p.grad is not None and p.grad.abs().sum() > 0)

    opt.zero_grad()
    trunk(ids, None, None).sum().backward()
    assert with_grad(".A") == 0 and with_grad(".B") > 0        # step 1: A dormant, B moves
    opt.step()

    opt.zero_grad()
    trunk(ids, None, None).sum().backward()
    assert with_grad(".A") > 0 and with_grad(".B") > 0         # step 2: both train
