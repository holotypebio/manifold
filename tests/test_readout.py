import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import math
import torch

from manifold.losses.readout import KappaReadout, log_phi, phi


def test_phi_limits():
    # phi(0) = 1, phi(g) ~ g for large g, phi(g) -> 0 for very negative g, all finite & positive
    g = torch.tensor([-8.0, -1.0, 0.0, 1.0, 8.0])
    v = phi(g)
    assert torch.isfinite(v).all()
    assert (v > 0).all()
    assert abs(float(phi(torch.tensor([0.0]))) - 1.0) < 1e-4
    assert abs(float(phi(torch.tensor([8.0]))) - 8.0) < 0.1        # phi(g) ~ g for large g
    assert float(phi(torch.tensor([-8.0]))) < 0.02                 # deleterious -> ~0


def test_log_phi_matches_log_of_phi():
    g = torch.linspace(-6, 6, 50)
    g = g[g.abs() > 1e-3]
    assert torch.allclose(log_phi(g), torch.log(phi(g)), atol=1e-4)


def test_readout_nll_prefers_high_ell():
    # a peaked ell should give low NLL when the target is the peak, high when it is the trough
    ro = KappaReadout(kappa_init=1.0)
    ell = torch.tensor([[2.0, 0.5, -1.0]])
    nll_peak = ro.nll(ell, torch.tensor([0]))
    nll_trough = ro.nll(ell, torch.tensor([2]))
    assert float(nll_peak) < float(nll_trough)
    # probabilities normalize
    p = ro.prob(ell)
    assert abs(float(p.sum()) - 1.0) < 1e-5


def test_valid_mask_excludes_candidates():
    ro = KappaReadout()
    ell = torch.tensor([[1.0, 5.0, 1.0]])
    valid = torch.tensor([[True, False, True]])          # exclude the big one
    p = ro.prob(ell, valid=valid)
    assert float(p[0, 1]) == 0.0
    assert abs(float(p.sum()) - 1.0) < 1e-5


def test_loglinear_law_is_mu_times_exp_gamma():
    # the DASM-style ablation: logit = log mu + kappa*ell, i.e. a multiplicative selection factor exp(gamma)
    # in place of the Kimura fixation probability phi(gamma)
    ro = KappaReadout(kappa_init=1.7, law="loglinear")
    ell = torch.tensor([[2.0, 0.5, -1.0]])
    mu = torch.tensor([[1.0, 3.0, 0.5]])
    exp = torch.log_softmax(torch.log(mu) + 1.7 * ell, dim=-1)
    assert torch.allclose(ro.log_prob_full(ell, mu=mu), exp, atol=1e-6)
    assert torch.allclose(ro.prob(ell, mu=mu), exp.exp(), atol=1e-6)
    assert torch.allclose(ro.log_prob(ell, torch.tensor([1]), mu=mu), exp[:, 1], atol=1e-6)


def test_kimura_law_is_the_default_and_unchanged():
    ell = torch.tensor([[2.0, 0.5, -1.0]])
    mu = torch.tensor([[1.0, 3.0, 0.5]])
    base, named = KappaReadout(kappa_init=1.7), KappaReadout(kappa_init=1.7, law="kimura")
    exp = torch.log_softmax(torch.log(mu) + log_phi(1.7 * ell), dim=-1)
    assert base.law == "kimura"
    assert torch.allclose(base.log_prob_full(ell, mu=mu), exp, atol=1e-6)
    assert torch.allclose(named.log_prob_full(ell, mu=mu), exp, atol=1e-6)
    # the two laws are genuinely different models (same inputs, different distribution)
    other = KappaReadout(kappa_init=1.7, law="loglinear").log_prob_full(ell, mu=mu)
    assert not torch.allclose(other, exp, atol=1e-3)


def test_unknown_law_raises():
    import pytest
    with pytest.raises(ValueError):
        KappaReadout(law="logistic")
