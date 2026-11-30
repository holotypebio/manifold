# manifold

Training and evaluation for protein language models that are co-trained on
masked language modeling and next-substitution prediction:

```
L = (1 − λ)·L_MLM + λ·L_subst
```

This is the code that trains and scores the Pinion models in

> Holotype. 2026. Next-substitution prediction maps protein fitness landscapes.
> [holotype.org/posts/pinion](https://holotype.org/posts/pinion/)

The analyses themselves are in
[github.com/holotypebio/pinion](https://github.com/holotypebio/pinion): their
configs, pinned data, runbooks and figure workflows. Pinion installs this
repository at a pinned release on a GPU host, runs `train-card` and `eval-card`
there, and commits the small evaluation bundle they write.

## What it does

For each parent sequence, manifold enumerates every single-nucleotide mutation
of the coding sequence. The trunk gives a per-site log-odds `ℓ` for each
amino-acid change, and a readout turns it into the probability that this
mutation is the next substitution: its mutation rate `μ` times the Kimura
fixation probability of its scaled fitness effect `γ = κ·ℓ`. The substitution
loss is the negative log-likelihood of the substitution observed on a branch of
a phylogeny, and it is mixed with a masked-language-modeling loss by `λ`.

- **Trunks.** A pretrained ESM-C (`esmc_300m` or `esmc_600m`, through the `esm`
  package), or a small transformer trained from scratch (`model.kind: small`).
- **Mutation spectrum.** One global 12-rate vector, or a head that reads the
  parent's nucleotides (`model.mu_head`).
- **Report card.** Held-out information gain and rank quantile of the observed
  substitution, split by synonymous and nonsynonymous, and the distribution of
  fitness effects of available and of observed mutations.

## Install

```bash
uv sync --extra esmc --python 3.11
```

The lock file pins the GPU stack to PyTorch 2.9.1 with CUDA 12.8. ESM-C weights
download from Hugging Face on first use and need no token.

## Use

```bash
manifold train-card --config configs/experiments/s9.yaml
manifold eval-card  --config configs/experiments/s9.yaml \
  --ckpt runs/s9_bb1e-4/checkpoint-<best> --out-dir bundle/
```

A config names the corpus of substitutions, an optional corpus of sequences for
masked language modeling, the trunk and the recipe. Settings can be overridden
on the command line as `key=value`. `eval-card` writes `strat.json` (the report
card), `dfe.json` (the distribution of fitness effects) and a copy of the
training run's `card_curve.jsonl`.

[docs/carded-analyses.md](docs/carded-analyses.md) walks through the whole path:
the data contract, bringing up a GPU host, choosing a checkpoint and reading
the card. The configs the paper used are in pinion, under `s9/`, `rubisco/`
and `trellis/`.

`manifold train` and `manifold eval` are an earlier training loop and scorer for
the same objective, with their configs in `configs/`. The paper's analyses don't
use them.

## Layout

```
src/manifold/
  data/           the substitution corpus, the genetic code, sequences for MLM
  models/         ESM-C and small trunks, the mutation-spectrum head, LoRA adapters
  losses/         masked-LM loss, the fixation readout, the substitution loss
  train_native/   train-card: config schema, model, data, callbacks, trainer
  eval/           eval-card and its metrics
  train/          the earlier training loop
  cli.py          the manifold command
configs/          example configs; experiments/s9.yaml is the reference recipe
docs/             the guide to train-card and eval-card
tests/            pytest suite, which needs no GPU and no downloaded weights
```

## Tests

```bash
uv sync --extra dev
uv run pytest
```

## This release

This repository opened with the paper, at release 1.0.0, and holds the part of
manifold the paper uses. Its history starts there. The paper's models were
trained from earlier commits of the same code, and pinion's READMEs record what
was run and where.

manifold was written by Zehui Li and Trevor Bedford.

## License

MIT. See [LICENSE.md](LICENSE.md).
