"""manifold — a clean, systematic training + evaluation repo for masked protein language models,
ESM finetuning, and the substitution (fixation) loss.

Layout:
    manifold.models        HF-native ESM trunk (ESM-2 / ESM-C via ESM++) with finetuning controls
    manifold.losses        masked-LM loss, the Kimura fixation readout, substitution + co-training loss
    manifold.data          MLM sequence data and the substitution corpus
    manifold.eval          info_gain / rank_quantile / spearman metrics + the substitution report card
    manifold.train         the Accelerate training loop (MLM and MLM+substitution)
    manifold.config        typed config schema (YAML + CLI overrides)
"""
from . import config, data, eval, losses, models, train

__all__ = ["config", "data", "eval", "losses", "models", "train"]
__version__ = "1.0.0"
