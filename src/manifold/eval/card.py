"""Repo-relative ``eval-card``: the standard S9 evaluation bundle from a trained checkpoint.

:func:`strat_card`, :func:`dfe` and :func:`site_forecast` are the packaged, de-hardcoded forms of the former
standalone evaluation scripts — the same forward + fp32/bf16 readout, but
with no ``sys.path`` hacks and no hard-coded path defaults. They take ONE corpus and a ``split``
selector (train/test is a per-record field), and read branch metadata (n_branch_subs/terminal/aln_pos) off
the loaded items rather than re-opening the JSONL. :func:`write_bundle` writes ``strat.json`` + ``dfe.json``
(+ ``site.json`` when the corpus carries per-candidate alignment columns).
"""
from __future__ import annotations

import contextlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from ..data.substitution_data import SubstitutionDataset, collate_substitutions
from ..losses.substitution import substitution_log_odds
from ..models.plm import AA
from ..train.trainer import _scan_group_map
from ..train_native.modeling_esmc import ESMCMLMConfig
from ..train_native.reg_model import RegForMaskedLM
from . import metrics


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _autocast(enabled: bool):
    """bf16 autocast on CUDA when enabled, else a no-op (fp32) — mirrors each source script."""
    if enabled and torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def group_map(corpus: str, group: str | None = None) -> dict:
    """The trainer's first-appearance group->index map, scanned from the corpus (the same scan training
    uses, so eval kappa indices align). Falls back to a single ``{group: 0}`` for a corpus with no group."""
    return _scan_group_map(corpus) or {group or "group": 0}


def load_model(ckpt: str, *, esmc_name: str = "esmc_600m", n_groups: int = 1,
               mu_head: str = "global", z_source: str = "none", fixation: str = "kimura",
               alphabet: str = "nt") -> RegForMaskedLM:
    """Build the eval model and load a checkpoint (``"init"`` = untrained baseline). fp32 weights: smooth
    per-fixation info_gain / ell (no bf16 comb).

    The flags come from the eval config, not from the checkpoint's ``config.json``, and the load is
    ``strict=False`` — so a mismatch would otherwise score a silently different model (an untrained mu head,
    or a trained one dropped). :func:`_check_mu_keys` turns that into an error.
    """
    cfg = ESMCMLMConfig(esmc_name=esmc_name, freeze="none", dim_z=32, n_groups=n_groups,
                        lambda_subst=1.0, z_source=z_source, pin_z=True, mu_head=mu_head,
                        fixation=fixation, alphabet=alphabet)
    model = RegForMaskedLM(cfg)
    if ckpt != "init":
        path = ckpt if ckpt.endswith(".safetensors") else ckpt.rstrip("/") + "/model.safetensors"
        sd = load_file(path)
        _check_mu_keys(sd, mu_head, path)
        model.load_state_dict(sd, strict=False)
    return model.float().to(_device()).eval()


def _check_mu_keys(state: dict, mu_head: str, path: str) -> None:
    """Fail loudly when the config's ``mu_head`` disagrees with the checkpoint's tensors."""
    has = any(k.startswith("mu_head.") for k in state)
    if mu_head == "contextual" and not has:
        raise ValueError(f"{path} has no mu_head.* tensors but model.mu_head=contextual — the contextual head "
                         "would be scored untrained (strict=False load). Check the eval config's overrides.")
    if mu_head != "contextual" and has:
        raise ValueError(f"{path} carries mu_head.* tensors but model.mu_head={mu_head} — the trained head "
                         "would be dropped (strict=False load). Check the eval config's overrides.")


def load_card_model(ckpt_dir: str, device: str | None = None) -> RegForMaskedLM:
    """Rebuild a train-card model of ANY kind from its saved checkpoint dir (the HF ``config.json`` written
    next to ``model.safetensors`` carries kind / geometry / mu_head / n_groups), then load the weights. fp32,
    eval mode. The from-scratch ``kind="small"`` loads strictly (its state dict is fully self-describing)."""
    d = ckpt_dir.rstrip("/")
    cfg = ESMCMLMConfig.from_pretrained(d)
    model = RegForMaskedLM(cfg)
    model.load_state_dict(load_file(d + "/model.safetensors"), strict=getattr(cfg, "kind", "esmc") == "small")
    return model.float().to(device or _device()).eval()


def _bucket(n: int) -> str:
    return "1" if n <= 1 else "2" if n == 2 else "3" if n == 3 else "4-5" if n <= 5 else "6-10"


def _aa_lut(plm) -> np.ndarray:
    """Token id -> index in the 20-letter alphabet (-1 elsewhere), for ``metrics.aa_cell``."""
    lut = np.full(max(plm.aa_to_id.values()) + 1, -1, dtype=np.int64)
    for i, a in enumerate(AA):
        lut[plm.aa_to_id[a]] = i
    return lut


@torch.no_grad()
def strat_card(model: RegForMaskedLM, corpus: str, gm: dict, *, group: str = "actinoS9",
               bs: int = 64, split: str = "test", alphabet: str = "nt") -> dict:
    """Stratified fixation card over the held-out split: arm{pooled,nonsyn} × split{all,internal,terminal}
    × bucket{all,1,2,3,4-5,6-10}, plus per-fixation ``rows``. The **pooled** arm scores each fixation against
    the full candidate pool; the **nonsyn** arm scores against the nonsynonymous-only pool
    (``ig_ns``/``sel_ns``/``rq_ns``) — the honest denominator. A full-pool number restricted to nonsyn records
    is dominated by the synonymous field and must never be reported (see contour
    ``notes/2026-09-20-s9-nonsyn-info-gain.md``). selection_info_gain = joint - mu-only within each arm's pool.

    Nonsynonymous rows also carry the **amino-acid-space** scores (``ig_aa``/``rq_aa``): the nonsyn candidate
    probabilities summed onto the 19*L grid of single amino-acid changes, which is the one denominator an
    amino-acid-only model (``alphabet="aa"``) shares with a codon-level one. ``ig_aa_code`` scores a flat
    distribution over the same candidates, so it is the part of the amino-acid-space gain that comes from the
    genetic code's reachability alone, with no model. In ``alphabet="aa"`` the candidate set already *is* the
    grid, so the projection is the identity: ``rq_aa`` equals ``rq_ns`` exactly, ``ig_aa`` equals ``ig_ns`` to
    float32 rounding (~1e-7: P arrives in float32 and the two normalizations promote differently), and
    ``ig_aa_code`` is 0."""
    dev = _device()
    kappa_arr = model.readout.kappa().flatten().detach().cpu().numpy()
    kappa_by_group = {g: float(kappa_arr[i]) for g, i in gm.items()}
    lut = _aa_lut(model.trunk)

    items_all = SubstitutionDataset(corpus, model.trunk, group_map=gm, split=split,
                                    alphabet=alphabet).items
    cells = defaultdict(list)                                       # (arm, split, bkt) -> [(ig, sel, rq)]
    rows_dump = []
    for s in range(0, len(items_all), bs):
        items = items_all[s:s + bs]
        b = collate_substitutions(items, model.trunk.tokenizer).to(dev)
        with _autocast(True):
            logp = torch.log_softmax(model.trunk(b.input_ids, b.attention_mask, b.group).float(), dim=-1)
            ell = substitution_log_odds(logp, b.pos, b.ref_id, b.var_id)
            mu = model._mu(b.mu_type, b.dna_ids, b.dna_mask)
            valid = b.valid if b.role is None else b.valid & (b.role != -2)   # role None: no nonsense to drop
            P = model.readout.prob(ell, mu=mu, valid=valid, group=b.group).float().cpu().numpy()
            P0 = model.readout.prob(torch.zeros_like(ell), mu=mu, valid=valid, group=b.group).float().cpu().numpy()
        for i, it in enumerate(items):
            n = len(it.pos)
            t = int(it.observed)
            ig = metrics.info_gain(P[i, :n], t)
            rq = metrics.rank_quantile(P[i, :n], t)
            rq0 = metrics.rank_quantile(P0[i, :n], t)               # mutation-only ranking (capture curve)
            sel = ig - metrics.info_gain(P0[i, :n], t)
            role_arr = np.asarray(it.role)[:n]
            nm = role_arr == 0                                      # valid nonsynonymous candidates
            is_ns = int(it.role[t]) == 0
            ig_ns = sel_ns = rq_ns = rq0_ns = None
            ig_aa = rq_aa = ig_aa_code = None
            if is_ns and int(nm.sum()) >= 1:            # nonsyn-ONLY pool — the honest nonsyn denominator
                sub = P[i, :n][nm]; sub0 = P0[i, :n][nm]; tpos = int(nm[:t].sum())
                ig_ns = metrics.info_gain(sub / max(sub.sum(), 1e-30), tpos)
                ig0_ns = metrics.info_gain(sub0 / max(sub0.sum(), 1e-30), tpos)
                sel_ns = ig_ns - ig0_ns                             # selection term WITHIN the nonsyn-only pool
                rq_ns = metrics.rank_quantile(sub, tpos)
                rq0_ns = metrics.rank_quantile(sub0, tpos)
                # amino-acid space: the same nonsyn probabilities summed onto the 19*L grid of AA changes
                cell = metrics.aa_cell(it.pos[:n][nm], lut[it.ref_id[:n][nm]], lut[it.var_id[:n][nm]])
                tcell = int(cell[tpos])
                p_aa = metrics.aa_marginal(sub, cell, len(it.seq))
                ig_aa = metrics.info_gain(p_aa, tcell)
                rq_aa = metrics.rank_quantile(p_aa, tcell)
                code = metrics.aa_marginal(np.ones(len(cell)), cell, len(it.seq))   # reachability alone
                ig_aa_code = metrics.info_gain(code, tcell)
            rows_dump.append({"rec": int(it.rec), "ig": ig, "sel": sel, "rq": rq, "rq0": rq0,
                              "ig_ns": ig_ns, "sel_ns": sel_ns, "rq_ns": rq_ns, "rq0_ns": rq0_ns,
                              "ig_aa": ig_aa, "rq_aa": rq_aa, "ig_aa_code": ig_aa_code,
                              "role": int(it.role[t]), "terminal": bool(it.terminal),
                              "nsub": int(it.n_branch_subs), "split": it.split})
            splits = ["all", "terminal" if it.terminal else "internal"]
            bkts = ["all", _bucket(it.n_branch_subs)]
            # pooled arm scores against the FULL candidate pool; the nonsyn arm scores against the NONSYN-ONLY
            # pool (ig_ns/sel_ns/rq_ns) — never the full-pool number restricted to nonsyn records, which is
            # dominated by the synonymous field (see contour notes/2026-09-20-s9-nonsyn-info-gain.md).
            arm_rows = [("pooled", (ig, sel, rq))]
            if is_ns and ig_ns is not None:
                arm_rows.append(("nonsyn", (ig_ns, sel_ns, rq_ns)))
            for arm, row in arm_rows:
                for sp in splits:
                    for bkt in bkts:
                        cells[(arm, sp, bkt)].append(row)

    def summ(rows):
        ig = np.array([r[0] for r in rows]); sel = np.array([r[1] for r in rows]); rq = np.array([r[2] for r in rows])
        return {"n": len(rows),
                "info_gain_mean": float(ig.mean()), "info_gain_std": float(ig.std()),
                "selection_info_gain_mean": float(sel.mean()), "selection_info_gain_std": float(sel.std()),
                "rank_quantile_mean": float(rq.mean()), "rank_quantile_median": float(statistics.median(rq))}

    out = {"model": "", "group": group, "kappa": float(kappa_arr[0]), "kappa_by_group": kappa_by_group,
           "group_map": gm, "corpus": corpus, "split": split, "alphabet": alphabet,
           "denominators": {"pooled": "full candidate pool",
                            "nonsyn": "nonsynonymous-only candidate pool (ig_ns/sel_ns/rq_ns)",
                            "aa": "19*L single amino-acid changes of the parent (ig_aa/rq_aa; row columns only)"},
           "cells": {}, "rows": rows_dump}
    for arm in ("pooled", "nonsyn"):
        for sp in ("all", "internal", "terminal"):
            for bkt in ("all", "1", "2", "3", "4-5", "6-10"):
                rows = cells.get((arm, sp, bkt))
                if rows:
                    out["cells"][f"{arm}/{sp}/{bkt}"] = summ(rows)
    return out


@torch.no_grad()
def dfe(model: RegForMaskedLM, corpus: str, gm: dict, *, kgroup: str | None = None, bs: int = 16,
        alphabet: str = "nt") -> dict:
    """Distribution of fitness effects gamma = kappa*ell over available-nonsyn (background) vs fixed-nonsyn
    (foreground), across the WHOLE corpus, scaled by ONE fixation-regime kappa (the ``*_internal`` stratum
    by default). fp32 forward."""
    dev = _device()
    kappa_arr = model.readout.kappa().flatten().detach().cpu().numpy()
    kappa_by_group = {g: float(kappa_arr[i]) for g, i in gm.items()}
    if kgroup is None:
        kgroup = next((g for g in gm if g.endswith("_internal")), None) or next(iter(gm))
    kdfe = float(kappa_arr[gm[kgroup]])

    items = SubstitutionDataset(corpus, model.trunk, group_map=gm, split=None,
                                alphabet=alphabet).items                               # whole corpus
    by_parent = {}                                                 # orf_dna -> representative item
    for it in items:
        by_parent.setdefault(it.orf_dna, it)
    uniq = list(by_parent.values())

    gamma_by_parent = {}
    bg_chunks = []
    for s in range(0, len(uniq), bs):
        chunk = uniq[s:s + bs]
        b = collate_substitutions(chunk, model.trunk.tokenizer).to(dev)
        with _autocast(False):                                     # fp32 forward: smooth ell, no bf16 comb
            logp = torch.log_softmax(model.trunk(b.input_ids, b.attention_mask, b.group).float(), dim=-1)
            ell = substitution_log_odds(logp, b.pos, b.ref_id, b.var_id).float().cpu().numpy()
        for i, it in enumerate(chunk):
            n = len(it.pos)
            g = kdfe * ell[i, :n]
            gamma_by_parent[it.orf_dna] = g
            bg_chunks.append(g[np.asarray(it.role)[:n] == 0])       # available nonsynonymous

    fg_g, fg_nsub, fg_term = [], [], []
    for it in items:
        o = int(it.observed)
        if int(it.role[o]) == 0:                                   # fixed nonsynonymous
            fg_g.append(float(gamma_by_parent[it.orf_dna][o]))
            fg_nsub.append(int(it.n_branch_subs)); fg_term.append(bool(it.terminal))

    bg = np.concatenate(bg_chunks) if bg_chunks else np.array([])
    fg_g = np.array(fg_g)
    rng = np.random.default_rng(0)
    bg_save = rng.choice(bg, 200000, replace=False) if len(bg) > 200000 else bg
    return {"kappa": kdfe, "kappa_group": kgroup, "kappa_by_group": kappa_by_group,
            "background": bg_save.tolist(),
            "foreground": fg_g.tolist(), "foreground_nsub": fg_nsub,
            "foreground_terminal": [int(x) for x in fg_term],
            "n_background_full": int(len(bg)), "n_foreground": int(len(fg_g))}


@torch.no_grad()
def site_forecast(model: RegForMaskedLM, corpus: str, gm: dict, *, group: str = "actinoS9",
                  bs: int = 64, split: str = "test", alphabet: str = "nt") -> dict | None:
    """Observed vs model-expected nonsynonymous substitutions per ALIGNED residue over the held-out split,
    scored under the fixation-scale (``*_internal``) kappa. Needs per-candidate alignment columns
    (``it.aln_pos``); returns ``None`` (panel skipped) when the corpus doesn't carry them. fp32."""
    dev = _device()
    kgroup = next((g for g in gm if g.endswith("_internal")), None) or next(iter(gm))
    internal_idx = gm[kgroup]

    items = SubstitutionDataset(corpus, model.trunk, group_map=gm, split=split, alphabet=alphabet).items
    if not items or items[0].aln_pos is None:
        print("site_forecast: no per-candidate alignment columns on these items — skipping the site panel. "
              "The substitutions schema's columns are analysis-scoped; build this panel in the figure driver "
              "from the chosen analysis's auspice (residue->column maps joined by parent_id).", flush=True)
        return None
    L = max(int(it.aln_pos.max()) for it in items) + 1

    obs_site = np.zeros(L); pred_joint = np.zeros(L); pred_mu = np.zeros(L)
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        b = collate_substitutions(chunk, model.trunk.tokenizer).to(dev)
        with _autocast(False):
            logp = torch.log_softmax(model.trunk(b.input_ids, b.attention_mask, b.group).float(), dim=-1)
            ell = substitution_log_odds(logp, b.pos, b.ref_id, b.var_id)
            mu = model._mu(b.mu_type, b.dna_ids, b.dna_mask)
            valid = b.valid if b.role is None else b.valid & (b.role != -2)
            ggrp = torch.full_like(b.group, internal_idx)          # score every fixation under the internal kappa
            P = model.readout.prob(ell, mu=mu, valid=valid, group=ggrp).float().cpu().numpy()
            P0 = model.readout.prob(torch.zeros_like(ell), mu=mu, valid=valid, group=ggrp).float().cpu().numpy()
        for i, it in enumerate(chunk):
            t = int(it.observed)
            if int(it.role[t]) != 0:                               # nonsynonymous fixations only
                continue
            n = len(it.pos)
            a = it.aln_pos
            nm = (np.asarray(it.role)[:n] == 0)
            pj = P[i, :n] * nm; pj = pj / max(pj.sum(), 1e-12)
            p0 = P0[i, :n] * nm; p0 = p0 / max(p0.sum(), 1e-12)
            np.add.at(pred_joint, a, pj)
            np.add.at(pred_mu, a, p0)
            obs_site[a[t]] += 1.0
    return {"group": group, "aligned_len": int(L), "n_fixations": int(obs_site.sum()),
            "observed_site": obs_site.tolist(), "predicted_site_joint": pred_joint.tolist(),
            "predicted_site_mu": pred_mu.tolist()}


def write_bundle(model: RegForMaskedLM, *, corpus: str, gm: dict, out_dir: str,
                 group: str = "actinoS9", bs: int = 64, run_dir: str | None = None,
                 alphabet: str = "nt") -> dict:
    """Write ``strat.json`` + ``dfe.json`` (+ ``site.json`` when available) into ``out_dir`` and copy
    ``card_curve.jsonl`` from ``run_dir`` if present. Returns the paths written."""
    import shutil
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    written = {}
    bundle = {"strat": strat_card(model, corpus, gm, group=group, bs=bs, split="test", alphabet=alphabet),
              "dfe": dfe(model, corpus, gm, bs=min(bs, 16), alphabet=alphabet),
              "site": site_forecast(model, corpus, gm, group=group, bs=bs, split="test", alphabet=alphabet)}
    for name, obj in bundle.items():
        if obj is None:                                            # e.g. site skipped (no aln_pos)
            continue
        p = out / f"{name}.json"
        json.dump(obj, open(p, "w"))
        written[name] = str(p)
    if run_dir:
        cc = Path(run_dir) / "card_curve.jsonl"
        if cc.exists():
            shutil.copy(cc, out / "card_curve.jsonl")
            written["card_curve"] = str(out / "card_curve.jsonl")
    return written
