"""QK-LayerNorm in the small trunk (``model.qk_norm``) and the contextual mu head (``model.mu_qk_norm``): off by default
and then unchanged; when on, the attention logits no longer scale with the query/key weights, padding is still
ignored, and checkpoints rebuild with it. Tiny geometry, CPU."""
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("omegaconf")
torch = pytest.importorskip("torch")

from manifold.models.mu_head import MuHead, QKNormEncoderLayer  # noqa: E402
from manifold.models.small_mlm import AdaLNBlock, SmallConditionedMLM  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_small_card import _corpus  # noqa: E402


def _trunk(qk_norm):
    return SmallConditionedMLM(d_model=32, n_layers=2, n_heads=4, mlp_ratio=2, dim_z=4, qk_norm=qk_norm)


def _dna(B=3, L=40):
    ids = torch.randint(0, 4, (B, L), generator=torch.Generator().manual_seed(0))
    mask = torch.ones(B, L, dtype=torch.bool)
    mask[1, 30:] = False                                   # ragged batch: rows 1 and 2 padded
    mask[2, 12:] = False
    return ids.masked_fill(~mask, 4), mask


@pytest.mark.parametrize("build,norm_key,d_head", [
    (_trunk, "blocks.{i}.{n}_norm.weight", 8),                          # d_model 32 / 4 heads
    (lambda q: MuHead(qk_norm=q), "layers.layers.{i}.{n}_norm.weight", 32),  # 128 / 4
])
def test_qk_norm_adds_unit_gains_and_moves_no_other_initial_weight(build, norm_key, d_head):
    torch.manual_seed(0)
    plain = build(False).state_dict()
    torch.manual_seed(0)
    qkn = build(True).state_dict()
    extra = sorted(set(qkn) - set(plain))
    assert extra == sorted(norm_key.format(i=i, n=n) for i in range(2) for n in "qk")
    assert all(torch.equal(qkn[k], torch.ones(d_head)) for k in extra)
    assert all(torch.equal(plain[k], qkn[k]) for k in plain)           # no random draw moved


def test_trunk_attention_with_identity_norms_is_the_plain_attention():
    torch.manual_seed(0)
    blk = AdaLNBlock(32, 4, 2, 4, qk_norm=True)
    blk.q_norm, blk.k_norm = torch.nn.Identity(), torch.nn.Identity()
    h = torch.randn(3, 18, 32)
    with torch.no_grad():
        ref, _ = blk.attn(h, h, h, need_weights=False)
        assert torch.allclose(blk._attend_qk_norm(h), ref, atol=1e-5)


def test_mu_head_with_identity_norms_is_the_plain_head():
    """Padding mask included (nn.TransformerEncoder may hand the layers an additive float mask)."""
    torch.manual_seed(0)
    plain, qkn = MuHead(), MuHead(qk_norm=True)
    qkn.load_state_dict(plain.state_dict(), strict=False)
    for lyr in qkn.layers.layers:
        lyr.q_norm, lyr.k_norm = torch.nn.Identity(), torch.nn.Identity()
    ids, mask = _dna()
    for train in (True, False):
        plain.train(train), qkn.train(train)
        with torch.no_grad():
            assert torch.allclose(qkn(ids, mask), plain(ids, mask), atol=1e-5)


def test_trunk_logits_do_not_scale_with_the_query_key_weights():
    torch.manual_seed(0)
    blk = AdaLNBlock(32, 4, 2, 4, qk_norm=True)
    x, z = torch.randn(3, 18, 32), torch.zeros(1, 4)
    with torch.no_grad():
        blk.ada[1].bias.normal_()                          # open the adaLN gates
        blk.attn.in_proj_bias.zero_()                      # QK biases off, so W_q, W_k set q and k up to scale
        base = blk(x, z)
        blk.attn.in_proj_weight[:64].mul_(1e3)             # W_q and W_k x 1000: plain logits would grow 1e6-fold
        assert torch.allclose(blk(x, z), base, atol=1e-4)


def test_mu_head_logits_do_not_scale_with_the_query_key_weights():
    torch.manual_seed(0)
    head = MuHead(qk_norm=True).eval()
    ids, mask = _dna()
    with torch.no_grad():
        for lyr in head.layers.layers:
            lyr.self_attn.in_proj_bias.zero_()
        base = head(ids, mask)
        for lyr in head.layers.layers:
            lyr.self_attn.in_proj_weight[:256].mul_(1e3)
        assert torch.allclose(head(ids, mask), base, atol=1e-4)


def test_config_refuses_qk_norm_where_there_is_no_such_attention():
    from manifold.train_native.config_card import CardModelCfg

    with pytest.raises(ValueError, match="qk_norm applies"):
        CardModelCfg(kind="esmc", qk_norm=True)
    with pytest.raises(ValueError, match="mu_qk_norm applies"):
        CardModelCfg(kind="small", mu_head="global", mu_qk_norm=True)


def _cfg(tmp_path, name, *, qk, init_from=None):
    from manifold.train_native.config_card import CardRunConfig
    from manifold.utils import load_config

    corpus = tmp_path / "subs.jsonl"
    if not corpus.exists():
        recs = _corpus(corpus, 48, np.random.default_rng(0))
        (tmp_path / "mlm.faa").write_text("".join(f">s{i}\n{r['orf_aa']}\n" for i, r in enumerate(recs)))
    init = f", init_from: {init_from}" if init_from else ""
    p = tmp_path / f"{name}.yaml"
    p.write_text(f"""
model: {{kind: small, d_model: 32, n_layers: 1, n_heads: 2, mlp_ratio: 2, seq_len: 18, dim_z: 4, pin_z: true,
        z_source: none, mu_head: contextual, qk_norm: {str(qk).lower()}, mu_qk_norm: {str(qk).lower()}{init}}}
data: {{corpus: {corpus}, mlm_data: {tmp_path / 'mlm.faa'}}}
loss: {{lambda_subst: 0.4, mlm_mask_only: false, dropout: 0, mlm_max_len: 18}}
optim: {{lr: 1.0e-3, backbone_lr: 1.0e-3, weight_decay: 1.0e-4, warmup: 0, lr_scheduler: constant,
        kappa_lr: 3.0e-4}}
train: {{run_name: {name}, out_dir: {tmp_path / 'runs'}, batch_size: 8, steps: 2, save_steps: 2,
        save_limit: 2, card_eval_steps: 0, num_workers: 0, bf16: false, report_to: none, seed: 0}}
""")
    return load_config(str(p), schema=CardRunConfig)


def test_train_card_round_trip_and_init_guard(tmp_path, monkeypatch):
    from manifold.eval.card import load_card_model
    from manifold.train_native.train_card import run

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    runs = tmp_path / "runs"
    run(_cfg(tmp_path, "qkn", qk=True))
    conf = json.loads((runs / "qkn" / "config.json").read_text())
    assert conf["small_arch"]["qk_norm"] is True and conf["mu_qk_norm"] is True
    m = load_card_model(str(runs / "qkn"), device="cpu")              # strict load: rebuilt with both
    assert m.trunk.core.blocks[0].qk_norm
    assert all(isinstance(lyr, QKNormEncoderLayer) for lyr in m.mu_head.layers.layers)

    run(_cfg(tmp_path, "plain", qk=False))
    conf = json.loads((runs / "plain" / "config.json").read_text())
    assert "qk_norm" not in conf["small_arch"] and "mu_qk_norm" not in conf     # plain configs as before
    m = load_card_model(str(runs / "plain"), device="cpu")
    assert not any(isinstance(lyr, QKNormEncoderLayer) for lyr in m.mu_head.layers.layers)

    run(_cfg(tmp_path, "ft-ok", qk=True, init_from=runs / "qkn"))     # QK-norm base -> QK-norm fine-tune
    with pytest.raises(ValueError, match="checkpoint != config"):      # never across architectures
        run(_cfg(tmp_path, "ft-bad", qk=True, init_from=runs / "plain"))
