"""Inline arm-eval callback for the native Trainer path — the report card every ``eval_steps``.

Mirrors the Accelerate loop's ``_inline_eval``: every N steps, fit kappa on each pre-folded arm and log
``eval/<arm>/{spearman,info_gain,rank_quantile}`` to W&B + the Trainer log. DDP-safe: guarded by a barrier
so non-zero ranks wait while rank 0 evaluates (the eval is a no-grad forward on the unwrapped trunk, so it
has no collectives to desync).
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np
import torch
from transformers import TrainerCallback

from ..data.substitution_data import SubstitutionDataset, collate_substitutions
from ..eval.evaluator import fit_kappa, report_card
from ..eval import metrics
from ..losses.substitution import substitution_log_odds


class ArmEvalCallback(TrainerCallback):
    def __init__(self, trunk, group_map: dict, arms: dict, every: int = 2000, limit: int = 200,
                 per_epoch: bool = False) -> None:
        self.trunk = trunk
        self.group_map = group_map
        self.arms = arms                       # {display_name: folded-effect JSONL}
        self.every = every                     # step-based eval (0 = off)
        self.limit = limit
        self.per_epoch = per_epoch             # eval at each epoch boundary instead

    @torch.no_grad()
    def _evaluate(self) -> dict:
        device = next(self.trunk.parameters()).device
        was_training = self.trunk.training
        self.trunk.eval()
        out = {}
        for name, path in self.arms.items():
            ds = SubstitutionDataset(path, self.trunk, group_map=dict(self.group_map))
            items = ds.items[: self.limit]
            grp = [self.group_map.get(it.group_name) for it in items]
            readout = fit_kappa(self.trunk, [it.seq for it in items], items, groups=grp, device=device).to(device)
            card = report_card(self.trunk, readout,
                               {name: [(it.seq, it, it.effect, g) for it, g in zip(items, grp)]}, device=device)
            for m in ("spearman", "info_gain", "rank_quantile"):
                out[f"eval/{name}/{m}"] = card[name][m]["mean"]
        if was_training:
            self.trunk.train()
        return out

    def _run_and_log(self, step: int, is_main: bool):
        dist = torch.distributed if torch.distributed.is_available() and torch.distributed.is_initialized() else None
        if dist:
            dist.barrier()
        if is_main:
            metrics = self._evaluate()
            print(f"  [eval @ {step}] " + " ".join(f"{k.split('/',1)[1]}={v:.3f}"
                  for k, v in metrics.items()), flush=True)
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log(metrics, step=step)
            except Exception:  # noqa: BLE001
                pass
        if dist:
            dist.barrier()

    def on_train_begin(self, args, state, control, **kwargs):
        self._run_and_log(0, state.is_world_process_zero)      # untrained baseline at step 0

    def on_step_end(self, args, state, control, **kwargs):
        if self.every > 0 and state.global_step > 0 and state.global_step % self.every == 0:
            self._run_and_log(state.global_step, state.is_world_process_zero)

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.per_epoch:
            self._run_and_log(state.global_step, state.is_world_process_zero)


def _finite(x: float):
    """x, or None when NaN (e.g. the syn info-gain of an alphabet='aa' run, which has no synonymous rows)."""
    return None if x != x else x


def _nonsyn_fixed(items: list) -> list:
    """The items whose OBSERVED substitution is nonsynonymous (role 0) — the DFE foreground."""
    return [it for it in items if it.role is not None and int(it.role[int(it.observed)]) == 0]


class CardCurveCallback(TrainerCallback):
    """Held-out (and train-subsample) fixation info-gain vs training step, appended to a JSONL.

    Sweep-agnostic: the run/condition identity lives in the output-dir path, never here — so the same
    callback drives the lambda sweep, and later the derep / internal-vs-all sweeps (those change only the
    corpus). One batched no-grad forward per split per eval, mirroring eval_card_strat.py's fp32-readout
    path exactly (model master weights are fp32 under HF bf16=AMP). Reports three info-gains per split:
    all-substitution (full pool), nonsynonymous (nonsyn-ONLY pool), synonymous (full pool), plus kappa.

    Also reports the DFE of each split's observed nonsynonymous fixations (gamma = kappa_g * ell[observed]):
    mean, median, fraction gamma > 0 and n (``{train,test}_dfe_*``) plus ``gap_dfe_median`` (train - test).
    These come from a dedicated fp32 forward (``_dfe_split``) because the MEDIAN needs it: under the bf16
    info-gain forward the trunk logits land on a ~2^-4 grid, so gamma = kappa*ell collapses onto a
    kappa*2^-4 lattice (measured on s9 ckpt-2500: 341 distinct gamma vs 2227 in fp32) and the median snaps
    one grid step (+0.058 nat, -1.86 vs -1.92). The MEAN is bf16-robust (delta 4e-4), so info-gain stays bf16
    (a mean, kept comparable with ``eval_card_strat``); only the quantile-based DFE pays for fp32, and only
    over the nonsyn subset. See contour ``notes/2026-09-20-s9-cross-phylum.md`` §3. Each row uses its own
    group's kappa (for a single-group run this equals ``eval.card.dfe()``, which scores every row under one
    fixation-regime kappa).
    """

    def __init__(self, model, group_map: dict, test_items: list, train_items: list, out_path: str,
                 every: int = 250, train_limit: int = 2000, batch_size: int = 64, tag: str = "",
                 dfe_train_limit: int = 0, bf16: bool = True) -> None:
        # Takes pre-built item lists (no IO / split logic here): the caller selects the test and train
        # splits from the corpus and passes them in. `group_map` is the model's dense group index map.
        self.model = model                                     # RegForMaskedLM (needs readout / _mu)
        self.out_path = out_path
        self.every = every
        self.bs = batch_size
        self.tag = tag
        self.bf16 = bf16                                       # info-gain forward under bf16 autocast (CUDA only)
        self._test = test_items
        rng = np.random.default_rng(0)                         # fixed subsample: same rows every step & every lambda
        idx = rng.permutation(len(train_items))[:train_limit]
        self._train = [train_items[i] for i in sorted(idx.tolist())]
        self._inv = {v: k for k, v in group_map.items()}       # dense index -> group name
        # DFE foregrounds: every held-out nonsyn fixation; on train, those inside the fixed info-gain subsample
        # or (dfe_train_limit > 0) a separate fixed subsample of that many train nonsyn fixations.
        self._dfe_test = _nonsyn_fixed(test_items)
        if dfe_train_limit > 0:
            ns_train = _nonsyn_fixed(train_items)
            jdx = np.random.default_rng(1).permutation(len(ns_train))[:dfe_train_limit]
            self._dfe_train = [ns_train[j] for j in sorted(jdx.tolist())]
        else:
            self._dfe_train = _nonsyn_fixed(self._train)

    @torch.no_grad()
    def _eval_split(self, items):
        """(pooled, per_group). pooled = (all, nonsyn, syn) means over ALL items; per_group maps each dense
        group index -> (all, nonsyn, syn) means over that group's items. Per-group is the multi-gene channel:
        with one kappa per gene, per_group[gi][1] is gene gi's held-clade nonsyn info-gain."""
        dev = next(self.model.parameters()).device
        tok = self.model.trunk.tokenizer
        all_ig, ns_ig, syn_ig = [], [], []
        g_all, g_ns, g_syn = defaultdict(list), defaultdict(list), defaultdict(list)
        for s in range(0, len(items), self.bs):
            chunk = items[s:s + self.bs]
            b = collate_substitutions(chunk, tok).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16,            # match eval_card_strat; params are fp32
                                enabled=self.bf16 and dev.type == "cuda"):
                logp = torch.log_softmax(self.model.trunk(b.input_ids, b.attention_mask, b.group).float(), dim=-1)
                ell = substitution_log_odds(logp, b.pos, b.ref_id, b.var_id)
                mu = self.model._mu(b.mu_type, b.dna_ids, b.dna_mask)
                valid = b.valid if b.role is None else b.valid & (b.role != -2)   # role None: AA candidates
                P = self.model.readout.prob(ell, mu=mu, valid=valid, group=b.group).float().cpu().numpy()
            for i, it in enumerate(chunk):
                n = len(it.pos); t = int(it.observed); gi = int(it.group)
                ig = metrics.info_gain(P[i, :n], t)
                all_ig.append(ig); g_all[gi].append(ig)
                if int(it.role[t]) == 0:                                 # nonsyn fixation -> nonsyn-only pool
                    role_arr = np.asarray(it.role)[:n]
                    nm = role_arr == 0
                    if int(nm.sum()) >= 1:
                        sub = P[i, :n][nm]; tpos = int(nm[:t].sum())
                        v = metrics.info_gain(sub / max(sub.sum(), 1e-30), tpos)
                        ns_ig.append(v); g_ns[gi].append(v)
                elif int(it.role[t]) == -1:                              # synonymous fixation (full pool)
                    syn_ig.append(ig); g_syn[gi].append(ig)
        m = lambda xs: float(np.mean(xs)) if xs else float("nan")
        pooled = (m(all_ig), m(ns_ig), m(syn_ig))
        per_group = {gi: (m(g_all.get(gi, [])), m(g_ns.get(gi, [])), m(g_syn.get(gi, [])))
                     for gi in set(g_all) | set(g_ns) | set(g_syn)}
        return pooled, per_group

    @torch.no_grad()
    def _dfe_split(self, items):
        """(pooled, per_group) ``metrics.dfe_summary`` of gamma = kappa_g * ell[observed] over ``items`` (the
        observed-nonsyn fixations). fp32 forward with autocast off, as in ``eval.card.dfe()``: the bf16
        info-gain forward puts gamma on a kappa*2^-4 lattice (~0.058 nat here), so the median snaps to a grid
        step (verified +0.058 nat; see the class docstring). fp32 only over the nonsyn subset -> cheap."""
        if not items:
            return metrics.dfe_summary([]), {}
        dev = next(self.model.parameters()).device
        tok = self.model.trunk.tokenizer
        kap = self.model.readout.kappa().detach().float().flatten().to(dev)
        gam, by = [], defaultdict(list)
        for s in range(0, len(items), self.bs):
            chunk = items[s:s + self.bs]
            b = collate_substitutions(chunk, tok).to(dev)
            with torch.autocast(dev.type, enabled=False):
                logp = torch.log_softmax(self.model.trunk(b.input_ids, b.attention_mask, b.group).float(), dim=-1)
                ell = substitution_log_odds(logp, b.pos, b.ref_id, b.var_id).float()
            rows = torch.arange(len(chunk), device=dev)
            g = (kap[b.group] * ell[rows, b.target]).cpu().numpy()       # each row's own group kappa
            for it, v in zip(chunk, g):
                gam.append(float(v)); by[int(it.group)].append(float(v))
        return metrics.dfe_summary(gam), {gi: metrics.dfe_summary(v) for gi, v in by.items()}

    def _run(self, step: int, is_main: bool):
        if not is_main:
            return
        was_training = self.model.training
        self.model.eval()                                                # kill hook/DiT dropout during eval
        try:
            (te_all, te_ns, te_syn), te_g = self._eval_split(self._test)
            (tr_all, tr_ns, tr_syn), tr_g = self._eval_split(self._train)
            te_dfe, te_dfe_g = self._dfe_split(self._dfe_test)
            tr_dfe, tr_dfe_g = self._dfe_split(self._dfe_train)
            kap = self.model.readout.kappa().detach().float().cpu().numpy().ravel()   # (n_groups,) per-gene kappa
        finally:
            if was_training:
                self.model.train()
        rec = {"step": step, "tag": self.tag,
               "test_all_ig": te_all, "test_nonsyn_ig": te_ns, "test_syn_ig": _finite(te_syn),
               "train_all_ig": tr_all, "train_nonsyn_ig": tr_ns, "train_syn_ig": _finite(tr_syn),
               "gap_nonsyn_ig": tr_ns - te_ns, "kappa": float(kap.mean())}
        for split, d in (("test", te_dfe), ("train", tr_dfe)):           # DFE of observed nonsyn fixations
            rec.update({f"{split}_dfe_mean": d["mean"], f"{split}_dfe_median": d["median"],
                        f"{split}_dfe_fpos": d["fpos"], f"{split}_dfe_n": d["n"]})
        rec["gap_dfe_median"] = tr_dfe["median"] - te_dfe["median"]
        if len(self._inv) > 1:                                           # generalist: per-gene held-clade breakdown
            by = {}
            for gi, name in self._inv.items():
                if gi not in te_g and gi not in tr_g:
                    continue
                ta = te_g.get(gi, (float("nan"),) * 3); tra = tr_g.get(gi, (float("nan"),) * 3)
                by[name] = {"test_all_ig": ta[0], "test_nonsyn_ig": ta[1], "test_syn_ig": ta[2],
                            "train_nonsyn_ig": tra[1], "gap_nonsyn_ig": tra[1] - ta[1],
                            "kappa": float(kap[gi]) if gi < len(kap) else float(kap[0])}
                for split, dg in (("test", te_dfe_g), ("train", tr_dfe_g)):
                    d = dg.get(gi, metrics.dfe_summary([]))
                    by[name].update({f"{split}_dfe_mean": d["mean"], f"{split}_dfe_median": d["median"],
                                     f"{split}_dfe_fpos": d["fpos"], f"{split}_dfe_n": d["n"]})
            rec["by_group"] = by
        with open(self.out_path, "w" if step == 0 else "a") as fh:   # step-0 truncates: a fresh file per run
            fh.write(json.dumps(rec) + "\n")
        try:                                                         # mirror to W&B (JSONL stays the durable artifact)
            import wandb
            if wandb.run is not None:
                flat = {f"card/{k}": v for k, v in rec.items()
                        if isinstance(v, (int, float)) and k != "step"}
                for name, d in rec.get("by_group", {}).items():
                    flat.update({f"card/{name}/{k}": v for k, v in d.items()})
                wandb.log(flat, step=step)
        except Exception:  # noqa: BLE001
            pass
        print(f"  [card @ {step}] test_all={te_all:+.3f} test_ns={te_ns:+.3f} "
              f"train_ns={tr_ns:+.3f} gap_ns={tr_ns - te_ns:+.3f} kappa={float(kap.mean()):.3f} "
              f"dfe_med train/test={tr_dfe['median']:+.2f}/{te_dfe['median']:+.2f}"
              f"{' groups=' + str(len(self._inv)) if len(self._inv) > 1 else ''}", flush=True)

    def on_train_begin(self, args, state, control, **kwargs):
        # Baseline at the real step: a fresh run (global_step 0) truncates + writes the untrained-readout row
        # as before; a resume (global_step > 0) appends instead of wiping the existing card_curve.jsonl.
        self._run(state.global_step, state.is_world_process_zero)

    def on_step_end(self, args, state, control, **kwargs):
        if self.every > 0 and state.global_step > 0 and state.global_step % self.every == 0:
            self._run(state.global_step, state.is_world_process_zero)
