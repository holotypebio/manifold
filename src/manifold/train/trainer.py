"""The training loop, on HuggingFace Accelerate.

One entry point ``train(cfg)`` handles both regimes via ``data.mode`` + ``train.lambda_subst``:
  - ``mode="mlm"``            pure masked-LM finetuning on a sequence corpus.
  - ``mode="cotrain"``        MLM + substitution on a substitution corpus; each step masks the parent
                              sequences for L_MLM and scores their candidates for L_subst, mixed by lambda.

Accelerate provides DDP/FSDP, bf16, gradient accumulation, and checkpoint/resume (``save_state``); we keep
the loss, data, and readout fully in our own hands. Two LR groups (small for the pretrained trunk, full for
fresh params), linear-warmup + cosine schedule.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn

from ..losses.mlm import log_softmax_logits, mlm_loss_from_logits
from ..losses.readout import KappaReadout
from ..losses.substitution import co_loss, substitution_log_odds
from ..models.plm import build_plm


def mask_tokens(input_ids, tokenizer, mlm_prob=0.15, mask_only=False):
    """BERT 80/10/10 masking of a batch of token ids. Returns (masked_ids, labels) with labels = -100 off
    the masked positions and specials never masked. ``mask_only=True`` replaces ALL selected positions with
    [MASK] (no 80/10/10 keep/random) — the ESM-C-style mask-only policy; also avoids the random-replacement
    special-token path."""
    labels = input_ids.clone()
    special = torch.tensor(
        [tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True) for ids in input_ids.tolist()],
        device=input_ids.device, dtype=torch.bool)
    probs = torch.full(labels.shape, mlm_prob, device=input_ids.device)
    probs.masked_fill_(special, 0.0)
    masked = torch.bernoulli(probs).bool()
    labels[~masked] = -100
    ids = input_ids.clone()
    if mask_only:
        ids[masked] = tokenizer.mask_token_id
        return ids, labels
    # 80% -> [MASK]
    m80 = torch.bernoulli(torch.full(labels.shape, 0.8, device=input_ids.device)).bool() & masked
    ids[m80] = tokenizer.mask_token_id
    # 10% -> random AA token
    m10 = torch.bernoulli(torch.full(labels.shape, 0.5, device=input_ids.device)).bool() & masked & ~m80
    ids[m10] = torch.randint(len(tokenizer), labels.shape, device=input_ids.device)[m10]
    return ids, labels


class ManifoldModel(nn.Module):
    """Wraps the trunk + readout so one ``forward`` covers both losses -> clean DDP gradient sync."""

    def __init__(self, plm, readout: KappaReadout, mlm_prob: float = 0.15) -> None:
        super().__init__()
        self.plm, self.readout, self.mlm_prob = plm, readout, mlm_prob

    def forward(self, batch, lam: float, mode: str):
        if mode == "mlm":
            logits = self.plm(batch["input_ids"], batch.get("attention_mask"))
            loss = mlm_loss_from_logits(logits, batch["labels"])
            return loss, {"mlm": float(loss.detach())}
        # cotrain: mask parents for MLM, score candidates for substitution
        l_mlm = l_subst = None
        if lam < 1.0:
            ids, labels = mask_tokens(batch.input_ids, self.plm.tokenizer, self.mlm_prob)
            l_mlm = mlm_loss_from_logits(self.plm(ids, batch.attention_mask, batch.group), labels)
        if lam > 0.0:
            # fp32 log-softmax: under bf16 autocast an unlikely token's log-prob can hit -inf, which makes
            # ell = log p(var) - log p(ref) non-finite and seeds a NaN in the readout.
            logp = log_softmax_logits(self.plm(batch.input_ids, batch.attention_mask, batch.group).float())
            ell = substitution_log_odds(logp, batch.pos, batch.ref_id, batch.var_id)
            l_subst = self.readout.nll(ell, batch.target, valid=batch.valid, group=batch.group).mean()
        loss = co_loss(l_mlm, l_subst, lam)
        det = lambda x: float(x.detach()) if x is not None else float("nan")   # noqa: E731
        return loss, {"mlm": det(l_mlm), "subst": det(l_subst)}


def _scan_group_map(path):
    """Ligand-name -> dense index, by appearance order (matches SubstitutionDataset), without a model."""
    import json

    from ..data.io import open_text
    gm = {}
    with open_text(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                g = json.loads(line).get("group", 0)
                if isinstance(g, str):
                    gm.setdefault(g, len(gm))
    return gm


def _cycle(loader):
    while True:
        for b in loader:
            yield b


def _lr_factor(step, warmup, total, schedule, floor):
    if step < warmup:
        return step / max(1, warmup)
    if schedule == "constant":
        return 1.0
    prog = (step - warmup) / max(1, total - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))


class _SubstCollate:
    """Picklable substitution collate (so DataLoader workers > 0 can use it)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, items):
        from ..data.substitution_data import collate_substitutions
        return collate_substitutions(items, self.tokenizer)


def build_loader(cfg, plm):
    from torch.utils.data import DataLoader

    from ..data.mlm_data import SequenceDataset, mlm_collator, read_sequences
    from ..data.substitution_data import SubstitutionDataset
    if cfg.data.mode == "mlm":
        ds = SequenceDataset(read_sequences(cfg.data.sequences), plm.tokenizer, cfg.data.max_len)
        coll = mlm_collator(plm.tokenizer, cfg.data.mlm_probability)
        n_groups, group_map = 1, {}
    else:
        ds = SubstitutionDataset(cfg.data.substitutions, plm)
        coll = _SubstCollate(plm.tokenizer)
        group_map = dict(ds.group_map)
        n_groups = max(1, len(group_map))
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True, collate_fn=coll,
                        drop_last=True, num_workers=cfg.train.num_workers,
                        persistent_workers=cfg.train.num_workers > 0)
    return loader, n_groups, group_map


def train(cfg) -> str:
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs, set_seed

    set_seed(cfg.train.seed)
    ddp_kw = DistributedDataParallelKwargs(find_unused_parameters=True)   # ESM heads may be unused
    accelerator = Accelerator(mixed_precision="bf16" if cfg.train.bf16 else "no", kwargs_handlers=[ddp_kw])

    kind = getattr(cfg.model, "kind", "hf")
    if kind == "esmc" or cfg.model.name.startswith("esmc"):      # native ESM-C trunk (FiLM-conditioned)
        from ..models.esmc import ESMCConditionedPLM
        gm = _scan_group_map(cfg.data.substitutions) if cfg.data.mode == "cotrain" else {}
        trunk = ESMCConditionedPLM(cfg.model.name, max(1, len(gm)), dim_z=cfg.model.dim_z,
                                   freeze=cfg.model.freeze)
        loader, n_groups, group_map = build_loader(cfg, trunk)
    elif kind == "small":                                        # from-scratch conditioned MLM (contour ep72)
        from ..models.small_mlm import SmallTrunk
        gm = _scan_group_map(cfg.data.substitutions) if cfg.data.mode == "cotrain" else {}
        trunk = SmallTrunk(max(1, len(gm)), dim_z=cfg.model.dim_z, d_model=cfg.model.d_model,
                           n_layers=cfg.model.n_layers, n_heads=cfg.model.n_heads,
                           mlp_ratio=cfg.model.mlp_ratio, seq_len=cfg.model.seq_len,
                           pin_z=cfg.model.pin_z)
        loader, n_groups, group_map = build_loader(cfg, trunk)
    else:
        plm = build_plm(cfg.model.name, freeze=cfg.model.freeze,
                        trust_remote_code=cfg.model.trust_remote_code)
        loader, n_groups, group_map = build_loader(cfg, plm)
        if cfg.model.conditioned:
            from ..models import ConditionedPLM
            trunk = ConditionedPLM.from_plm(plm, n_groups, dim_z=cfg.model.dim_z)   # FiLM per-group z
        else:
            trunk = plm
    readout = KappaReadout(kappa_init=cfg.train.kappa_init, n_groups=n_groups)
    model = ManifoldModel(trunk, readout, cfg.data.mlm_probability)
    # Native ESM-C (evolutionaryscale `esm`) isn't reliably migrated to the GPU by accelerator.prepare in
    # this stack (params silently stay on CPU -> forward runs on CPU, GPUs idle). Place it explicitly.
    model = model.to(accelerator.device)
    if accelerator.is_main_process:
        print(f"[device] accelerator.device={accelerator.device} "
              f"first_param={next(model.parameters()).device}", flush=True)

    # pretrained ESM backbone (small LR) vs fresh params (conditioning + readout + from-scratch, full LR)
    bb = [p for n, p in model.named_parameters() if p.requires_grad and "plm.model." in n]
    fresh = [p for n, p in model.named_parameters() if p.requires_grad and "plm.model." not in n]
    bb_lr = cfg.optim.backbone_lr if cfg.optim.backbone_lr is not None else cfg.optim.lr
    groups = [g for g in ({"params": bb, "base_lr": bb_lr}, {"params": fresh, "base_lr": cfg.optim.lr})
              if g["params"]]                                    # drop the empty group (small model has no bb)
    opt = torch.optim.AdamW(groups, lr=cfg.optim.lr, weight_decay=cfg.optim.weight_decay)

    model, opt, loader = accelerator.prepare(model, opt, loader)
    it = _cycle(loader)
    os.makedirs(cfg.train.out_dir, exist_ok=True)
    if accelerator.is_main_process:                              # persist the resolved config per run
        from omegaconf import OmegaConf
        OmegaConf.save(OmegaConf.structured(cfg), os.path.join(cfg.train.out_dir, "config.yaml"))

    run = None
    if getattr(cfg, "wandb", None) and cfg.wandb.enabled and accelerator.is_main_process:
        import wandb
        run = wandb.init(project=cfg.wandb.project, name=cfg.wandb.name, entity=cfg.wandb.entity,
                         mode=cfg.wandb.mode, config=_asdict(cfg))

    import json
    import time
    log_path = os.path.join(cfg.train.out_dir, "train.log.jsonl")
    logf = open(log_path, "a") if accelerator.is_main_process else None
    t0 = time.time()
    for step in range(1, cfg.train.steps + 1):
        batch = next(it)
        if cfg.data.mode == "cotrain":
            batch = batch.to(accelerator.device)
        fac = _lr_factor(step, cfg.optim.warmup_steps, cfg.train.steps, cfg.optim.schedule, cfg.optim.lr_floor)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * fac
        with accelerator.accumulate(model):
            loss, parts = model(batch, cfg.train.lambda_subst, cfg.data.mode)
            if not torch.isfinite(loss):                        # skip a non-finite step, don't poison weights
                opt.zero_grad()
                if accelerator.is_main_process:
                    print(f"step {step:6d} | non-finite loss ({float(loss)}) — skipped", flush=True)
                continue
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
            opt.step(); opt.zero_grad()
        if accelerator.is_main_process and (step % cfg.train.log_every == 0 or step == 1):
            rec = {"step": step, "loss": float(loss), **parts, "it_s": step / (time.time() - t0)}
            logf.write(json.dumps(rec) + "\n"); logf.flush()
            print(f"step {step:6d} | loss {float(loss):.4f} | "
                  + " ".join(f"{k}={v:.3f}" for k, v in parts.items()), flush=True)
            if run is not None:
                run.log({"train/loss": float(loss), "train/lr": opt.param_groups[0]["lr"],
                         **{f"train/{k}": v for k, v in parts.items()}}, step=step)
        # inline report-card eval on the pre-folded arms (barrier-guarded so DDP ranks stay in sync)
        if cfg.data.eval_arms and step % cfg.train.eval_every == 0:
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                em = _inline_eval(accelerator.unwrap_model(model), cfg, group_map, accelerator.device)
                logf.write(json.dumps({"step": step, "eval": em}) + "\n"); logf.flush()
                print(f"  [eval @ {step}] " + " ".join(f"{k}={v:.3f}" for k, v in em.items()), flush=True)
                if run is not None:
                    run.log({f"eval/{k}": v for k, v in em.items()}, step=step)
            accelerator.wait_for_everyone()
        if step % cfg.train.save_every == 0:
            _save_model(accelerator, model, cfg, n_groups, group_map, step)   # periodic evaluable ckpt
    _save_model(accelerator, model, cfg, n_groups, group_map, cfg.train.steps)
    if run is not None:
        run.finish()
    return cfg.train.out_dir


@torch.no_grad()
def _inline_eval(model, cfg, group_map, device) -> dict:
    """Score the pre-folded eval arms (data.eval_arms) with the current trunk: fit kappa on the arm slice,
    then the info_gain / rank_quantile / spearman report card. Returns {"arm/metric": mean}."""
    from ..data.substitution_data import SubstitutionDataset
    from ..eval.evaluator import fit_kappa, report_card
    trunk = model.plm
    was_training = trunk.training
    trunk.eval()
    out = {}
    for name, path in cfg.data.eval_arms.items():
        ds = SubstitutionDataset(path, trunk, group_map=dict(group_map))
        items = ds.items[: cfg.data.eval_limit]
        grp = [group_map.get(it.group_name) for it in items]          # trained z, or None (mean-z)
        readout = fit_kappa(trunk, [it.seq for it in items], items, groups=grp, device=device).to(device)
        card = report_card(trunk, readout,
                           {name: [(it.seq, it, it.effect, g) for it, g in zip(items, grp)]}, device=device)
        for m in ("spearman", "info_gain", "rank_quantile"):
            out[f"{name}/{m}"] = card[name][m]["mean"]
    if was_training:
        trunk.train()
    return out


def _save_model(accelerator, model, cfg, n_groups, group_map, step):
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        unwrapped = accelerator.unwrap_model(model)
        tmp = os.path.join(cfg.train.out_dir, "model.pt.tmp")
        torch.save({"kind": getattr(cfg.model, "kind", "hf"), "plm_name": cfg.model.name,
                    "trust_remote_code": cfg.model.trust_remote_code,
                    "conditioned": cfg.model.conditioned, "dim_z": cfg.model.dim_z,
                    "d_model": cfg.model.d_model, "n_layers": cfg.model.n_layers,
                    "n_heads": cfg.model.n_heads, "mlp_ratio": cfg.model.mlp_ratio, "seq_len": cfg.model.seq_len,
                    "pin_z": cfg.model.pin_z,
                    "model": unwrapped.state_dict(), "cfg": _asdict(cfg), "n_groups": n_groups,
                    "group_map": group_map, "step": step}, tmp)
        os.replace(tmp, os.path.join(cfg.train.out_dir, "model.pt"))   # atomic
        print(f"  [checkpoint @ step {step} -> {cfg.train.out_dir}/model.pt]", flush=True)


def _asdict(cfg):
    from dataclasses import asdict, is_dataclass
    return asdict(cfg) if is_dataclass(cfg) else dict(cfg)
