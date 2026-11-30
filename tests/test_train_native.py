"""Native HF-Trainer path: AutoModel wrapping (config auto_map + PreTrainedModel forward) + collator."""
import torch

from manifold.train_native import (
    ManifoldConfig, ManifoldForMaskedLM, SubstitutionMLMCollator,
)


def test_config_auto_map():
    c = ManifoldConfig(n_groups=950)
    assert c.model_type == "manifold-mlm"
    assert c.auto_map["AutoModelForMaskedLM"].endswith("ManifoldForMaskedLM")
    assert c.auto_map["AutoConfig"].endswith("ManifoldConfig")


def test_model_forward_is_masked_lm_output():
    m = ManifoldForMaskedLM(ManifoldConfig(n_groups=10)).eval()
    ids = torch.randint(0, 20, (2, 18))
    labels = ids.clone(); labels[:, 10:] = -100
    out = m(input_ids=ids, group=torch.tensor([1, 3]), labels=labels)
    assert out.logits.shape == (2, 18, 20)                 # per-position over the 20 sense AAs
    assert torch.isfinite(out.loss)


def test_pin_z_is_ligand_blind():
    m = ManifoldForMaskedLM(ManifoldConfig(n_groups=950, pin_z=True))
    assert m.group_embed.weight.shape[0] == 1
    assert torch.equal(m._z(torch.tensor([5])), m._z(torch.tensor([700])))


def test_collator_batch_shape():
    batch = [{"tokens": list(range(18)), "pos": [0, 5], "ref": [1, 2], "alt": [3, 4],
              "observed": 1, "group": 7}] * 3
    b = SubstitutionMLMCollator()(batch)
    for k in ("input_ids", "labels", "seq_ids", "pos", "ref_id", "var_id", "valid", "target", "group"):
        assert k in b
    assert b["input_ids"].shape == (3, 18) and b["pos"].shape == (3, 2)
    assert (b["labels"] == b["seq_ids"]).logical_or(b["labels"] == -100).all()   # labels = tokens or -100
