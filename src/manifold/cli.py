"""Unified manifold CLI.

    manifold train      --config configs/small_cotrain.yaml train.lambda_subst=0.5
    manifold eval       --model runs/exp/model.pt --data data/arm_indep_test_effect.jsonl
    manifold train-card --config configs/experiments/s9.yaml
    manifold eval-card  --config configs/experiments/s9.yaml --ckpt runs/<run>/checkpoint-<best> --out-dir bundle/

`train` is config-based (YAML + dotlist overrides) and handles every model kind (hf / esmc / small) through
one code path; under `accelerate launch` it runs multi-GPU. `eval` scores a checkpoint on one substitution
arm with the info_gain / rank_quantile / spearman report card.
"""
from __future__ import annotations

import argparse
import json
import sys


def _eval_cmd(args) -> None:
    import torch

    from .data.substitution_data import SubstitutionDataset
    from .eval.evaluator import fit_kappa, load_trunk, report_card

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.model, map_location="cpu", weights_only=False)
    trunk, group_map = load_trunk(ck)
    trunk = trunk.to(device).eval()

    ds = SubstitutionDataset(args.data, trunk, group_map=dict(group_map))
    items = ds.items if args.limit is None else ds.items[: args.limit]
    grp = [None if args.blind else group_map.get(it.group_name) for it in items]
    n_seen = sum(g is not None for g in grp)
    print(f"scoring {len(items)} records | {n_seen} with a trained z, {len(items) - n_seen} on mean-z", flush=True)

    fit = items[: args.fit_n]
    readout = fit_kappa(trunk, [it.seq for it in fit], fit, groups=grp[: args.fit_n], device=device).to(device)
    card = report_card(trunk, readout,
                       {"arm": [(it.seq, it, it.effect, g) for it, g in zip(items, grp)]}, device=device)
    out = {m: card["arm"][m]["mean"] for m in ("spearman", "info_gain", "rank_quantile")}
    out["kappa"] = readout.kappa().item()
    print(json.dumps(out, indent=2))


def _eval_card_cmd(args, overrides) -> None:
    from pathlib import Path

    from .eval import card as C
    from .train_native.config_card import CardRunConfig
    from .utils import load_config

    cfg = load_config(args.config, overrides, schema=CardRunConfig)
    corpus = cfg.data.corpus
    gm = C.group_map(corpus, cfg.data.group)
    model = C.load_model(args.ckpt, esmc_name=cfg.model.esmc_name, n_groups=max(1, len(gm)),
                         mu_head=cfg.model.mu_head, z_source=cfg.model.z_source,
                         fixation=cfg.model.fixation, alphabet=cfg.data.alphabet)
    run_dir = str(Path(cfg.train.out_dir) / cfg.train.run_name)
    written = C.write_bundle(model, corpus=corpus, gm=gm, out_dir=args.out_dir,
                             group=cfg.data.group, bs=args.bs, run_dir=run_dir,
                             alphabet=cfg.data.alphabet)
    print(json.dumps({"bundle": written}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(prog="manifold")
    sub = ap.add_subparsers(dest="cmd", required=True)

    tp = sub.add_parser("train", help="train a model from a YAML config (+ dotlist overrides)")
    tp.add_argument("--config", default=None)

    ep = sub.add_parser("eval", help="score a checkpoint on one substitution arm")
    ep.add_argument("--model", required=True)
    ep.add_argument("--data", required=True)
    ep.add_argument("--blind", action="store_true", help="force mean-z for every record")
    ep.add_argument("--fit-n", type=int, default=200, help="records for kappa calibration")
    ep.add_argument("--limit", type=int, default=None)

    tc = sub.add_parser("train-card", help="train the v4 fixation-forecast (co-train) model from a YAML config")
    tc.add_argument("--config", required=True)

    ec = sub.add_parser("eval-card", help="write the standard eval bundle (strat/dfe/site[/card_curve]) for a checkpoint")
    ec.add_argument("--config", required=True, help="the same config the checkpoint was trained from")
    ec.add_argument("--ckpt", required=True, help="checkpoint dir | *.safetensors | 'init' (untrained baseline)")
    ec.add_argument("--out-dir", required=True, help="bundle output dir")
    ec.add_argument("--bs", type=int, default=64)

    args, overrides = ap.parse_known_args()
    if args.cmd == "train":
        from .train import train
        from .utils import load_config
        train(load_config(args.config, overrides))
    elif args.cmd == "eval":
        _eval_cmd(args)
    elif args.cmd == "train-card":
        from .train_native.config_card import CardRunConfig
        from .train_native.train_card import run
        from .utils import load_config
        run(load_config(args.config, overrides, schema=CardRunConfig))
    elif args.cmd == "eval-card":
        _eval_card_cmd(args, overrides)


if __name__ == "__main__":
    sys.exit(main())
