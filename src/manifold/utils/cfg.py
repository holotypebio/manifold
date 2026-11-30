"""Config loading: merge base YAML(s) onto the dataclass defaults, then apply CLI dotlist overrides.

An experiment YAML may compose a base recipe via a top-level ``defaults:`` list (paths relative to the
file), so ablation points stay DRY — they only set what differs (e.g. ``train.lambda_subst``):

    # configs/experiments/esmc_l025.yaml
    defaults: [../esmc_cotrain.yaml]
    train: {lambda_subst: 0.25, out_dir: runs/esmc_50ep_l025}

    cfg = load_config("configs/experiments/esmc_l025.yaml")               # no CLI overrides needed
    cfg = load_config("configs/esmc_cotrain.yaml", ["train.lambda_subst=0.5"])
"""
from __future__ import annotations

import os

from ..config import Config


def _merge_file(base, path):
    from omegaconf import OmegaConf

    loaded = OmegaConf.load(path)
    defaults = loaded.pop("defaults", None) if "defaults" in loaded else None
    for d in defaults or []:                       # compose base recipes first (relative to this file)
        base = _merge_file(base, os.path.join(os.path.dirname(path), d))
    return OmegaConf.merge(base, loaded)


def load_config(path: str | None = None, overrides: list[str] | None = None, schema=Config):
    """Merge base YAML(s) + CLI dotlist overrides onto a dataclass ``schema``'s defaults.

    ``schema`` defaults to :class:`~manifold.config.Config` (the ``train``/``eval`` path); pass
    ``schema=CardRunConfig`` for the ``train-card``/``eval-card`` fixation-forecast path."""
    from omegaconf import OmegaConf

    base = OmegaConf.structured(schema)
    if path:
        base = _merge_file(base, path)
    if overrides:
        base = OmegaConf.merge(base, OmegaConf.from_dotlist(overrides))
    return OmegaConf.to_object(base)
