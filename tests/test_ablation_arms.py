"""Guards on the ablation flags: mu_head="none" really drops mu, and eval-card refuses a mismatched checkpoint.

Both are network-free. ``_mu`` is exercised against a stub holder rather than a built ESMCForMaskedLM (which
would download ESM-C), and the checkpoint guard is a pure state-dict check.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import pytest
import torch

from manifold.eval.card import _check_mu_keys
from manifold.losses.readout import KappaReadout
from manifold.train_native.modeling_esmc import ESMCForMaskedLM


class _Cfg:
    def __init__(self, mu_head: str) -> None:
        self.mu_head = mu_head


class _FakeMuHead:
    """The contextual DNA head: (B, 12) spectrum logits from the parent ORF."""

    def __call__(self, dna_ids, dna_mask):
        return torch.zeros(dna_ids.shape[0], 12) + torch.arange(12, dtype=torch.float)


class _Holder:
    """Just enough of the model for ``_mu``: a config, an optional mu head and the readout."""

    _mu = ESMCForMaskedLM._mu

    def __init__(self, mu_head: str, head=None) -> None:
        self.config = _Cfg(mu_head)
        self.mu_head = head
        self.readout = KappaReadout(n_mut_types=12)


MU_TYPE = torch.tensor([[0, 3, 7]])
DNA = torch.zeros(1, 9, dtype=torch.long)


def test_mu_head_none_drops_mu_entirely():
    # the uniform-mu arm: every mutation equally likely, even though the corpus carries mutation types
    m = _Holder("none")
    assert m._mu(MU_TYPE, DNA, None) is None
    assert m._mu(MU_TYPE, None, None) is None
    # ...and a contextual head that somehow survived the config is still not consulted
    assert _Holder("none", _FakeMuHead())._mu(MU_TYPE, DNA, None) is None


def test_mu_head_global_and_contextual_still_return_weights():
    g = _Holder("global")._mu(MU_TYPE, DNA, None)
    assert g is not None and g.shape == MU_TYPE.shape
    assert torch.allclose(g, torch.ones_like(g))             # log_mu starts at zeros -> uniform spectrum
    c = _Holder("contextual", _FakeMuHead())._mu(MU_TYPE, DNA, None)
    assert c is not None and c.shape == MU_TYPE.shape
    assert float(c[0, 2]) > float(c[0, 0])                   # type 7 outweighs type 0 under the fake head


def test_mu_type_none_means_no_mu():
    assert _Holder("global")._mu(None, DNA, None) is None    # amino-acid candidates: no mutation types


def test_checkpoint_guard_catches_a_flag_mismatch():
    # eval-card takes its flags from the YAML, not the checkpoint, and loads with strict=False -- so a
    # mismatch has to be an error here or it scores a silently different model
    trained = {"trunk.w": torch.zeros(1), "mu_head.lin.weight": torch.zeros(1), "readout.log_mu": torch.zeros(12)}
    plain = {"trunk.w": torch.zeros(1), "readout.log_mu": torch.zeros(12)}
    with pytest.raises(ValueError, match="no mu_head"):
        _check_mu_keys(plain, "contextual", "model.safetensors")
    for mu_head in ("none", "global"):
        with pytest.raises(ValueError, match="carries mu_head"):
            _check_mu_keys(trained, mu_head, "model.safetensors")
    _check_mu_keys(trained, "contextual", "model.safetensors")            # the primary
    _check_mu_keys(plain, "none", "model.safetensors")                    # the uniform-mu and aa arms
    _check_mu_keys(plain, "global", "model.safetensors")
