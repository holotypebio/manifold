"""The from-scratch small model through the train-card path (``model.kind: small``): contour masking, a z = 0
ligand-blind trunk, the contextual mu head, a separate no-decay kappa group, and a checkpoint that reloads by
kind. Tiny geometry + CPU, a few steps (needs omegaconf + transformers; no esm)."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("omegaconf")
torch = pytest.importorskip("torch")

from manifold.data.genetic_code import codon_aa  # noqa: E402
from manifold.models.small_mlm import MASK_ID, SmallTrunk, mask_8010  # noqa: E402

_SENSE = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if codon_aa(a + b + c) != "*"]


def _translate(nt):
    return "".join(codon_aa(nt[i:i + 3]) for i in range(0, len(nt), 3))


def _corpus(path, n, rng, split_every=4):
    """``n`` compact substitutions records over random 18-codon sense ORFs, each a non-nonsense single-nt move."""
    recs = []
    while len(recs) < n:
        orf = "".join(rng.choice(_SENSE) for _ in range(18))
        k = int(rng.integers(54))
        alt = rng.choice([b for b in "ACGT" if b != orf[k]])
        child = orf[:k] + alt + orf[k + 1:]
        if "*" in _translate(child):
            continue
        recs.append({"orf_nt": orf, "orf_aa": _translate(orf), "sub_nt": f"{orf[k]}{k + 1}{alt}",
                     "group": "lattice", "split": "test" if len(recs) % split_every == 0 else "train"})
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs


def test_mask_8010_contract():
    torch.manual_seed(0)
    tok = torch.randint(0, 20, (512, 18))
    inp, lab = mask_8010(tok, 0.15)
    sel = lab != -100
    assert sel.any(1).all()                                   # >=1 selected per row
    assert torch.equal(lab[sel], tok[sel])                    # labels are the true tokens at selected positions
    assert torch.equal(inp[~sel], tok[~sel])                  # unselected positions untouched
    assert (inp[sel] <= MASK_ID).all() and (inp[sel] == MASK_ID).float().mean() > 0.7
    changed = sel & (inp != tok) & (inp != MASK_ID)            # random replacements are sense AAs only
    assert changed.any() and (inp[changed] < MASK_ID).all()
    inp2, lab2 = mask_8010(tok, 0.15, mask_only=True)
    assert (inp2[lab2 != -100] == MASK_ID).all()


def test_small_trunk_z_none_is_parameter_free_zero():
    t = SmallTrunk(5, dim_z=4, d_model=16, n_layers=1, n_heads=2, seq_len=18, pin_z=True, z_source="none")
    assert not hasattr(t, "group_embed")
    assert torch.equal(t._z(torch.tensor([0, 3])), torch.zeros(1, 4))
    assert t(torch.randint(0, 20, (3, 18))).shape == (3, 18, 20)


@pytest.mark.parametrize("lazy", [False, True])
def test_train_card_small_end_to_end(tmp_path, monkeypatch, lazy):
    from manifold.eval.card import load_card_model
    from manifold.train_native.config_card import CardRunConfig
    from manifold.train_native.train_card import run
    from manifold.utils import load_config

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    rng = np.random.default_rng(0)
    corpus = tmp_path / "subs.jsonl"
    recs = _corpus(corpus, 48, rng)
    mlm = tmp_path / "mlm.faa"
    mlm.write_text("".join(f">s{i}\n{r['orf_aa']}\n" for i, r in enumerate(recs)))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"""
model: {{kind: small, d_model: 32, n_layers: 1, n_heads: 2, mlp_ratio: 2, seq_len: 18, dim_z: 4,
        pin_z: true, z_source: none, mu_head: contextual}}
data: {{corpus: {corpus}, mlm_data: {mlm}, lazy: {str(lazy).lower()}}}
loss: {{lambda_subst: 0.3, mlm_mask_only: false, dropout: 0, mlm_max_len: 18}}
optim: {{lr: 1.0e-3, backbone_lr: 1.0e-3, weight_decay: 1.0e-4, warmup: 0, lr_scheduler: constant,
        kappa_lr: 3.0e-4}}
train: {{run_name: smoke, out_dir: {tmp_path / 'runs'}, batch_size: 8, steps: 4, save_steps: 2,
        save_limit: 5, card_eval_steps: 2, card_eval_train_limit: 16, card_eval_batch: 16,
        num_workers: 0, bf16: false, report_to: none, seed: 0}}
""")
    cfg = load_config(str(cfg_path), schema=CardRunConfig)
    assert cfg.model.kind == "small" and cfg.optim.kappa_lr == 3e-4 and cfg.data.lazy is lazy
    run(cfg)

    run_dir = tmp_path / "runs" / "smoke"
    rows = [json.loads(l) for l in (run_dir / "card_curve.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [0, 2, 4]
    assert all(np.isfinite(r["test_all_ig"]) for r in rows)

    opt = torch.load(run_dir / "checkpoint-4" / "optimizer.pt", weights_only=False)
    lrs = sorted((g["lr"], g["weight_decay"]) for g in opt["param_groups"] if g["params"])
    assert (3e-4, 0.0) in lrs                                  # kappa: own LR, no decay
    assert (1e-3, 1e-4) in lrs                                 # trunk + mu head

    m = load_card_model(str(run_dir / "checkpoint-4"), device="cpu")
    final = load_card_model(str(run_dir), device="cpu")
    assert type(m.trunk).__name__ == "SmallTrunk" and m.trunk.z_source == "none"
    assert getattr(m, "mu_head", None) is not None
    sd_m, sd_f = m.state_dict(), final.state_dict()
    assert sd_m.keys() == sd_f.keys() and all(torch.equal(sd_m[k], sd_f[k]) for k in sd_m)


def test_lazy_dataset_matches_eager(tmp_path):
    from manifold.data.substitution_data import SubstitutionDataset
    from manifold.models.small_mlm import SmallTrunk

    rng = np.random.default_rng(1)
    corpus = tmp_path / "subs.jsonl"
    _corpus(corpus, 40, rng)
    trunk = SmallTrunk(1, dim_z=4, d_model=16, n_layers=1, n_heads=2, z_source="none", pin_z=True)
    for split in ("train", "test", None):
        eager = SubstitutionDataset(str(corpus), trunk, group_map={"lattice": 0}, split=split)
        lazy = SubstitutionDataset(str(corpus), trunk, group_map={"lattice": 0}, split=split, lazy=True)
        assert len(eager) == len(lazy) == len(lazy.items) > 0
        for a, b in zip(eager.items, list(lazy.items)):
            assert a.seq == b.seq and a.observed == b.observed and a.split == b.split and a.orf_dna == b.orf_dna
            for f in ("pos", "ref_id", "var_id", "mu_type", "role"):
                assert np.array_equal(getattr(a, f), getattr(b, f))
        assert [it.seq for it in lazy.items[2:5]] == [it.seq for it in eager.items[2:5]]
        assert lazy[len(lazy) - 1].seq == lazy.items[-1].seq == eager.items[-1].seq
