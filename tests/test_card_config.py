"""The config-driven train-card path: the s9 recipe loads, and s9_frozen composes it.

Config-layer only (no torch/esm): imports load_config + CardRunConfig, which pull in the manifold package;
skipped gracefully where omegaconf isn't installed.
"""
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("omegaconf")

from manifold.train_native.config_card import CardRunConfig  # noqa: E402
from manifold.utils import load_config  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[1]
S9 = str(REPO / "configs" / "experiments" / "s9.yaml")
S9_FROZEN = str(REPO / "configs" / "experiments" / "s9_frozen.yaml")


def test_s9_base_recipe():
    cfg = load_config(S9, schema=CardRunConfig)
    assert cfg.data.corpus == "substitutions.jsonl.zst"   # one file; split is a per-record field
    assert cfg.model.esmc_name == "esmc_600m"
    assert cfg.model.z_source == "none" and cfg.model.mu_head == "global"
    assert cfg.loss.lambda_subst == 0.5          # co-train
    assert cfg.loss.dropout == 0                 # block dropout OFF (the clean recipe)
    assert cfg.loss.mlm_mask_only is True        # mask-only MLM
    assert cfg.optim.lr == 2e-3 and cfg.optim.backbone_lr == 1e-4
    assert cfg.train.card_eval_steps == 250


def test_s9_frozen_composes_base():
    cfg = load_config(S9_FROZEN, schema=CardRunConfig)
    assert cfg.model.freeze == "all"             # the only model override
    assert cfg.train.run_name == "s9_frozen"     # the only train override
    assert cfg.loss.lambda_subst == 0.5          # inherited from s9.yaml
    assert cfg.train.card_eval_steps == 250      # inherited from s9.yaml
    assert cfg.model.esmc_name == "esmc_600m"    # inherited from s9.yaml


def test_ablation_flag_defaults_are_the_committed_recipe():
    cfg = load_config(S9, schema=CardRunConfig)
    assert cfg.model.fixation == "kimura"        # the Kimura fixation law
    assert cfg.data.alphabet == "nt"             # codon-level candidates


def test_ablation_flags_accept_their_arms():
    cfg = load_config(S9, ["model.mu_head=none", "model.fixation=loglinear"], schema=CardRunConfig)
    assert cfg.model.mu_head == "none" and cfg.model.fixation == "loglinear"
    aa = load_config(S9, ["data.alphabet=aa", "model.mu_head=none"], schema=CardRunConfig)
    assert aa.data.alphabet == "aa" and aa.model.mu_head == "none"


def test_a_typo_in_an_arm_override_fails_the_load():
    # these flags select a model, and eval-card loads with strict=False -- a silent typo would score
    # a different model than the arm claims
    for bad in ("model.mu_head=uniform", "model.fixation=linear", "data.alphabet=codon"):
        with pytest.raises(ValueError):
            load_config(S9, [bad], schema=CardRunConfig)


def test_aa_alphabet_requires_no_mutation_spectrum():
    # amino-acid candidates carry no mutation type, so a mu head would silently be mu = 1
    with pytest.raises(ValueError):
        load_config(S9, ["data.alphabet=aa"], schema=CardRunConfig)
