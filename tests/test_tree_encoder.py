"""StructuralTreeEncoder: graph reconstruction from branches + GNN conditioning wired into a trunk."""
import json

import torch

from manifold.models.small_mlm import AA_ORDER, SmallTrunk
from manifold.models.tree_encoder import StructuralTreeEncoder, build_tree_graph


def _write_records(path, seq_len=18):
    """Two groups, a few single-substitution branches each (parent -> parent with observed alt applied)."""
    base = (AA_ORDER * 2)[:seq_len]                 # a valid 18-mer of canonical AAs
    recs = []
    for gi, g in enumerate(["A", "B"]):
        seq = base
        for step in range(5):                       # a little trajectory: mutate position `step`
            p = step
            alt = AA_ORDER[(AA_ORDER.index(seq[p]) + 1 + gi) % 20]
            recs.append({"sequence": seq, "group": g, "observed": 0,
                         "candidates": [{"pos": p, "ref": seq[p], "alt": alt}]})
            seq = seq[:p] + alt + seq[p + 1:]       # walk to the child so branches chain into a tree
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_build_graph_and_encoder(tmp_path):
    path = tmp_path / "recs.jsonl"
    _write_records(path)
    gm = {"A": 0, "B": 1}
    bundle = build_tree_graph(str(path), gm, n_groups=2, seq_len=18, cap_nodes=32)
    assert bundle["node_tokens"].shape[1] == 18
    assert bundle["node_group"].max().item() < 2
    assert bundle["edge_index"].shape[0] == 2
    assert bundle["edge_index"].shape[1] % 2 == 0          # undirected -> edges added both ways
    assert bundle["node_tokens"].shape[0] == bundle["node_group"].shape[0]

    enc = StructuralTreeEncoder(bundle, dim_z=8, hidden=16, layers=2)
    codes = enc()
    assert codes.shape == (2, 8)
    assert torch.isfinite(codes).all()
    assert not torch.allclose(codes[0], codes[1])          # different trees -> different codes


def test_tree_conditioning_forward_and_grad(tmp_path):
    path = tmp_path / "recs.jsonl"
    _write_records(path)
    gm = {"A": 0, "B": 1}
    from manifold.models.tree_encoder import build_and_cache_tree_graph
    cache = tmp_path / "graph.pt"
    build_and_cache_tree_graph(str(path), gm, 2, str(cache), cap_nodes=32)

    trunk = SmallTrunk(n_groups=2, dim_z=8, d_model=32, n_layers=2, z_source="tree", graph_path=str(cache))
    assert not hasattr(trunk, "group_embed")                # ligand lookup is gone
    ids = torch.randint(0, 20, (4, 18))
    group = torch.tensor([0, 1, 0, 1])
    assert trunk(ids, None, group).shape == (4, 18, 20)

    # adaLN-Zero bootstrap: the gate weights move first (step 1), then gradient reaches the GNN (step 2+).
    opt = torch.optim.SGD(trunk.parameters(), lr=0.5)
    for _ in range(2):
        opt.zero_grad()
        trunk(ids, None, group).float().pow(2).mean().backward()
        opt.step()
    g = trunk.tree_encoder.aa_embed.weight.grad
    assert g is not None and g.abs().sum() > 0              # tree structure now drives conditioning
