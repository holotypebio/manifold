# Carded analyses: the substitution-prediction co-train path

How to orchestrate a **substitution-prediction** analysis end-to-end with manifold's config-driven `train-card` /
`eval-card` workhorse. A "carded analysis" fine-tunes an ESM-C trunk — a **substitution predictor** — to predict
which single-nucleotide amino-acid substitution occurred on a branch of an evolutionary tree, co-trained against
a broad masked-LM rehearsal corpus, and scores it with a held-out **report card** (info-gain / rank-quantile / selection-info-gain
+ the DFE). S9 (bacterial ribosomal protein S9) is the running example here; the path is generic — a new analysis
is a new corpus + a new config arm.

This is the *reference how-to for the code path*. The analyses that use it, with their configs, pinned data and
figure workflows, live in [pinion](https://github.com/holotypebio/pinion), under `s9/`, `rubisco/` and `trellis/`.

## The path at a glance

```
pinion substitutions/ (data prep)             manifold (this repo, GPU box)                pinion
  <analysis>/substitutions.jsonl.zst ─────────┐
  rehearsal/atlas-*.faa.zst ──────────────────┼─► train-card ─► card_curve.jsonl ─► pick best ckpt
                                              │      (configs/experiments/<name>.yaml)        │
                                              └─► eval-card --ckpt <best> ─► bundle/ ─────────┴─► <name>/
                                                     strat.json · dfe.json · [site.json] · card_curve.jsonl   source-data/bundle/  (committed; the repro seam)
```

The GPU stage is the one heavy/credentialed boundary — run it out-of-band on a GPU box and **commit only the
small eval bundle**. Everything downstream of the bundle is a fast, fully-reproducible local DAG. Multi-GB
checkpoints stay on the box / S3, never in git.

## 1. Model + objective

Per parent ORF, `data/genetic_code.py` enumerates every single-nucleotide amino-acid candidate (≈3·L moves);
exactly one, `observed`, is the substitution that occurred on the branch. The trunk emits per-position
log-probs; the substitution log-odds is `ℓ(p,v) = log p(v|context) − log p(r|context)`, and the per-candidate
substitution probability is the Kimura readout `P ∝ μ · φ(κ·ℓ)` (μ = mutation spectrum, κ = per-group selection
scale, φ = Kimura selection factor). Co-training mixes the substitution NLL with masked-LM by a single weight λ:

```
L = (1 − λ)·L_MLM + λ·L_subst       # λ=0 pure MLM, λ=1 pure substitution, clean best λ=0.5
```

Trunk = native ESM-C (`esmc_600m` by default, via the `esm` package); FiLM conditioning is available
(`z_source`) but the clean recipe is unconditional (`z_source: none`).

## 2. Configs (`configs/experiments/*.yaml`)

Every arm is a YAML composed over a base recipe, loaded into the typed `CardRunConfig`
(`src/manifold/train_native/config_card.py`). The defaults encode the clean recipe, so an arm overrides only
what differs:

```yaml
# configs/experiments/s9.yaml — the clean recipe
model: { esmc_name: esmc_600m, freeze: none, z_source: none, mu_head: global }
data:  { corpus: substitutions.jsonl.zst, mlm_data: rehearsal_corpus.faa.zst, group: bac120-nt-full-actino-PF00380.20 }
loss:  { lambda_subst: 0.5, dropout: 0, mlm_mask_only: true }
optim: { lr: 2.0e-3, backbone_lr: 1.0e-4, warmup: 100 }
train: { run_name: s9_bb1e-4, steps: 3000, save_steps: 500, card_eval_steps: 250 }
```

```yaml
# configs/experiments/s9_frozen.yaml — the frozen-readout baseline arm
defaults: [s9.yaml]          # composes the clean recipe …
model: { freeze: all }       # … and flips only the freeze policy + run_name
train: { run_name: s9_frozen }
```

Dotlist overrides on the CLI win over the file (e.g. `data.mlm_data=atlas-500k.faa.zst`). Key knobs:

| knob | meaning | clean default |
|---|---|---|
| `loss.lambda_subst` | MLM↔subst mix | 0.5 |
| `model.freeze` | `none` (full FT) · `all` (frozen-readout) · `N` (top-N blocks) | none |
| `model.mu_head` | `global` 12-vector · `contextual` per-parent DNA head | global |
| `loss.mlm_mask_only` | mask-only MLM (not BERT 80/10/10) | true |
| `optim.backbone_lr` | trunk LR (separate group from fresh params) | 1e-4 |
| `train.card_eval_steps` | held-out card cadence → `card_curve.jsonl` | 250 |
| `train.card_eval_dfe_train_limit` | train nonsyn fixations for the card DFE (0 = those in the IG subsample) | 0 |
| `data.group` | corpus group tag → per-stratum κ (`n_groups` inferred) | analysis name |

## 3. Data contract

Two inputs, both produced by pinion's `substitutions/` data-prep stage, placed in the run cwd (config paths are
relative to cwd):

- **Corpus** `substitutions.jsonl.zst` — one file, the compact `substitutions-record/1` schema (one row per
  observed substitution: `orf_nt`, `sub_nt`, `sub_aa`, `role`, `parent_id`/`child_id`, `n_branch_subs`,
  `terminal`, **`split`** (per-record train/test field, not separate files), **`group`** (= analysis name),
  `child_date`). Candidates are derived on the fly; `.zst` is read transparently (`data/io.open_text`). The S9
  actino file is 1.5 MB / 115,257 records — small enough to commit.
- **MLM rehearsal** `atlas-*.faa.zst` — the broad, experiment-agnostic ESM-C-Atlas sample (AA FASTA, zstd,
  Atlas-ID headers; `read_sequences` strips headers). A shared, pinned asset reused across analyses; `atlas-500k`
  is the current default. Omit `data.mlm_data` for a single-corpus (λ-only) run.

The `group` field drives per-stratum κ: one group → one κ; a shared tag across pooled trees → one shared κ; a
per-tree tag → a κ per tree.

## 4. Running it

### 4a. Bring up a GPU box

The laptop has no GPU. On a fresh box: `git clone` this repo → `uv sync --extra esmc --python 3.11` → copy the
two data files over. ESM-C `esmc_600m` downloads ungated from HF on first use.

### 4b. `train-card`

```bash
cd <run-dir>                                   # holds substitutions.jsonl.zst + atlas-500k.faa.zst
WANDB_MODE=offline nohup .venv/bin/manifold train-card \
  --config configs/experiments/s9.yaml \
  data.mlm_data=atlas-500k.faa.zst \
  > train.log 2>&1 &
```

Writes `runs/<run_name>/checkpoint-*` and, every `card_eval_steps`, a row to `runs/<run_name>/card_curve.jsonl`
(held-out + train info-gain for `all`/`nonsyn`/`syn`, the fitted `kappa`, and the per-split DFE —
median/mean/fpos/n of γ = κ·ℓ over the observed-nonsyn fixations). Info-gain (a mean) is the bf16 forward; the
DFE **median** is a separate fp32 forward, because under bf16 γ lands on a ~κ·2⁻⁴ lattice and the median snaps a
grid step (the mean doesn't). Use `tmux`/`screen` or
expect the launch ssh channel to stay attached (nohup still detaches training from SIGHUP).

### 4c. Select the checkpoint

**Best-checkpointing is load-bearing** — a co-trained trunk can overfit past an early plateau. Pick the
checkpoint by **max held-out `test_nonsyn_ig`** in `card_curve.jsonl` (not the last step), then confirm on the
eval bundle's `nonsyn/all` selection-info-gain. `train_dfe_median` is the live DFE watch metric alongside it —
it should drift up from strongly purifying toward the drift barrier as the readout calibrates.

### 4d. `eval-card` → the bundle

```bash
.venv/bin/manifold eval-card \
  --config configs/experiments/s9.yaml \
  --ckpt runs/s9_bb1e-4/checkpoint-<best> \
  --out-dir bundle/
```

fp32 forward (smooth DFE, no bf16 lattice). Writes:

- **`strat.json`** — the stratified report card: `cells["<arm>/<split>/<bucket>"]` over
  arm`{pooled,nonsyn}` × split`{all,internal,terminal}` × bucket`{all,1,2,3,4-5,6-10}`, plus per-substitution `rows`.
- **`dfe.json`** — distribution of fitness effects γ = κ·ℓ, available-nonsyn (background) vs observed-nonsyn
  (foreground).
- **`site.json`** — observed-vs-expected per aligned residue. **Skipped** when the corpus carries no
  per-candidate alignment columns (the `substitutions` schema does not — it's a figure-time job in pinion,
  reconstructed from the analysis auspice by `parent_id`).
- **`card_curve.jsonl`** — copied from the run dir.

Copy `bundle/` to the laptop → it becomes pinion's `<name>/source-data/bundle/` (committed).

## 5. Reading the card 

- **Nonsynonymous info-gain uses a nonsyn-only denominator.** Scored against the *whole* candidate pool
  (~60% synonymous by readout weight), a mildly-deleterious nonsyn substitution is a below-average bet and reads as
  low info-gain *by construction* — never report that number. `strat_card`'s **`nonsyn` arm aggregates the
  nonsyn-only pool** (`ig_ns`/`sel_ns`/`rq_ns`, also on each `row`); the `pooled` arm is the full pool. The
  top-level `denominators` field records this.
- **`selection_info_gain` = joint − μ-only** isolates the selection (ℓ) contribution above the mutation
  spectrum, within each arm's pool.
- **κ interpretation:** κ ≈ 1 is the signature of a co-trained ℓ; κ ≪ 1 (≈0.3–0.8) is a raw/frozen ℓ that needs
  tempering. The DFE should show a purifying right-shift (available-nonsyn γ far negative → observed-nonsyn γ near
  the drift barrier).
- **Dereplicate before trusting magnitudes.** A non-dereplicated corpus is dominated by redundant tip contexts
  (terminal branches especially), which inflates the numbers and can over-focus the trunk. Add a
  `--max-per-parent`-style derep in data-prep for quantitative claims.

## 6. Adding a new carded analysis

1. Produce `<analysis>/substitutions.jsonl.zst` with pinion's `substitutions/` stage (pin + checksum if GB-scale;
   commit the bytes if small).
2. Add `configs/experiments/<name>.yaml` (set `data.corpus`, `data.group`, `train.run_name`; override only what
   differs from the S9 clean recipe). Optionally a `<name>_frozen.yaml` baseline arm via `defaults:`.
3. Run §4 on a GPU box; select the checkpoint; `eval-card` → bundle.
4. Land the bundle in pinion's `<name>/source-data/bundle/` and wire its figure rule.

No manifold code changes are needed for a new single-gene analysis — it is config + data only. New *features*
(a contextual μ per phylum, a new readout) are the exceptions.

## 7. Gotchas

1. **Install the `esmc` extra** — `esm` imports `httpx` at module load (its forge SDK) even for local weights, and
   the extra brings it.
2. **ESM-C weights are ungated** from HF `biohub` — no token needed; cached in `~/.cache/huggingface`.
3. **Pin Python 3.11** — the lock's `esm` pin splits at 3.12; 3.11 selects the validated `esm 3.2.1.post1`.
4. **`WANDB_MODE=offline`** on a fresh box — avoids an interactive login; `wandb sync wandb/offline-run-*` later.
5. **Best-checkpoint, don't take the last step** (§4c).
6. **Disk** — 600M checkpoints are ~3 GB each; `save_limit` × that per run. Keep the run dir on a big disk; only
   the (small) bundle is kept long-term.
