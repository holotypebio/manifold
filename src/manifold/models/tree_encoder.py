"""Structural tree encoder — a GNN that replaces the per-ligand code ``z`` with a graph embedding of the
evolutionary tree the sequence lives on.

Motivation: in a *real* trajectory there is no ligand to look up. Instead of a free per-group embedding
(``nn.Embedding(n_groups, dim_z)``), we reconstruct the tree/trajectory each group's branches trace out —
nodes are the observed sequences, edges are the single-substitution transitions (parent -> parent with the
*observed* mutation applied) — and a graph neural network reads that tree into a ``dim_z`` code. The code is
therefore a function of *tree structure*, so it transfers to any trajectory (including held-out ones) rather
than being tied to a ligand id.

The graph is self-contained: it is rebuilt from the same substitution JSONL the trainer consumes (no external
genealogy dependency). Nodes are featurised on the canonical 20-AA order so the encoder is independent of the
trunk's tokenizer. The final projection is zero-initialised, so at init ``z == 0`` -> FiLM/adaLN identity ->
base trunk, matching the rest of the codebase.
"""
from __future__ import annotations

import json

import torch
import torch.nn as nn
import torch.nn.functional as F

AA_CANON = "ACDEFGHIKLMNPQRSTVWY"                       # node featurisation order (trunk-independent)
_AA_IDX = {a: i for i, a in enumerate(AA_CANON)}
N_AA = len(AA_CANON)


def _seq_to_idx(seq: str, seq_len: int) -> list[int]:
    return [_AA_IDX.get(a, 0) for a in seq[:seq_len]]


def build_tree_graph(records_path: str, group_map: dict, n_groups: int, *, seq_len: int = 18,
                     cap_nodes: int = 64) -> dict:
    """Reconstruct a per-group tree from the substitution branches and pack all groups into one block-diagonal
    graph. Each record contributes an edge parent -> child, where child = parent with the *observed* candidate
    substitution applied. Nodes are deduplicated per group (first-seen order) and capped at ``cap_nodes``.

    Returns a bundle of CPU tensors: node_tokens (N, seq_len) canonical-AA ids, edge_index (2, E) global node
    ids (already made undirected), node_group (N,) group id per node, plus n_groups / seq_len."""
    per_group_nodes: list[dict[str, int]] = [dict() for _ in range(n_groups)]   # seq -> local node id
    per_group_edges: list[list[tuple[int, int]]] = [[] for _ in range(n_groups)]

    def node_id(g: int, seq: str) -> int | None:
        d = per_group_nodes[g]
        if seq in d:
            return d[seq]
        if len(d) >= cap_nodes:                          # graph is full — drop nodes beyond the cap
            return None
        d[seq] = len(d)
        return d[seq]

    for line in open(records_path):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        g = rec.get("group", 0)
        gi = group_map.get(g, 0) if isinstance(g, str) else int(g)
        if not (0 <= gi < n_groups):
            continue
        parent = rec["sequence"]
        cands = rec.get("candidates")
        if not cands:
            continue
        c = cands[int(rec["observed"])]
        p = int(c["pos"])
        child = parent[:p] + c["alt"] + parent[p + 1:]   # apply the fixed substitution
        u = node_id(gi, parent)
        v = node_id(gi, child)
        if u is None or v is None:
            continue
        per_group_edges[gi].append((u, v))

    node_tokens, node_group, edges = [], [], []
    offset = 0
    for gi in range(n_groups):
        seqs = list(per_group_nodes[gi])                 # insertion order == local id order
        for seq in seqs:
            node_tokens.append(_seq_to_idx(seq, seq_len))
            node_group.append(gi)
        for u, v in per_group_edges[gi]:
            edges.append((offset + u, offset + v))
            edges.append((offset + v, offset + u))       # undirected: info flows up and down the tree
        offset += len(seqs)

    N = len(node_tokens)
    edge_index = (torch.tensor(edges, dtype=torch.long).t().contiguous()
                  if edges else torch.zeros(2, 0, dtype=torch.long))
    return {
        "node_tokens": torch.tensor(node_tokens, dtype=torch.long) if N else torch.zeros(0, seq_len, dtype=torch.long),
        "edge_index": edge_index,
        "node_group": torch.tensor(node_group, dtype=torch.long) if N else torch.zeros(0, dtype=torch.long),
        "n_groups": n_groups,
        "seq_len": seq_len,
    }


def build_and_cache_tree_graph(records_path: str, group_map: dict, n_groups: int, out_path: str,
                               *, seq_len: int = 18, cap_nodes: int = 64) -> str:
    bundle = build_tree_graph(records_path, group_map, n_groups, seq_len=seq_len, cap_nodes=cap_nodes)
    torch.save(bundle, out_path)
    return out_path


def _scatter_mean(src: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Mean of ``src`` rows grouped by ``index`` into ``dim_size`` bins (0 for empty bins)."""
    out = src.new_zeros(dim_size, src.size(-1))
    out.index_add_(0, index, src)
    cnt = src.new_zeros(dim_size).index_add_(0, index, src.new_ones(src.size(0)))
    return out / cnt.clamp_min(1.0).unsqueeze(-1)


class StructuralTreeEncoder(nn.Module):
    """GraphSAGE-style GNN over the per-group trees -> one ``dim_z`` code per group.

    Node feature = mean over positions of (canonical-AA embedding + positional embedding). ``layers`` rounds of
    mean-neighbour aggregation (undirected edges), then a per-group mean pool + zero-init projection to dim_z."""

    def __init__(self, bundle: dict, *, dim_z: int = 32, hidden: int = 64, layers: int = 2) -> None:
        super().__init__()
        self.n_groups = int(bundle["n_groups"])
        self.seq_len = int(bundle["seq_len"])
        self.register_buffer("node_tokens", bundle["node_tokens"], persistent=False)
        self.register_buffer("edge_index", bundle["edge_index"], persistent=False)
        self.register_buffer("node_group", bundle["node_group"], persistent=False)

        self.aa_embed = nn.Embedding(N_AA, hidden)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.seq_len, hidden))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.lin_self = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.lin_neigh = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.out = nn.Linear(hidden, dim_z)
        # small (not zero) init, like the original group_embed: the "base trunk at init" guarantee comes from
        # the trunk's zero-init FiLM/adaLN, so z must stay non-zero here or no gradient reaches the GNN.
        nn.init.normal_(self.out.weight, std=0.02)
        nn.init.zeros_(self.out.bias)
        self.empty_code = nn.Parameter(torch.zeros(dim_z))   # learned code for groups with no tree nodes

    def forward(self) -> torch.Tensor:
        """-> (n_groups, dim_z) codes; recomputed each call so codes track the GNN weights."""
        if self.node_tokens.numel() == 0:
            return self.empty_code.unsqueeze(0).expand(self.n_groups, -1)
        h = (self.aa_embed(self.node_tokens) + self.pos_embed).mean(dim=1)     # (N, hidden)
        src, dst = self.edge_index[0], self.edge_index[1]
        N = h.size(0)
        for lin_s, lin_n in zip(self.lin_self, self.lin_neigh):
            agg = _scatter_mean(h.index_select(0, src), dst, N) if src.numel() else torch.zeros_like(h)
            h = F.relu(lin_s(h) + lin_n(agg))
        pooled = _scatter_mean(h, self.node_group, self.n_groups)             # (n_groups, hidden)
        codes = self.out(pooled)
        # groups with no nodes get the (zero-init) learned fallback instead of a spurious pooled 0
        has_node = torch.zeros(self.n_groups, device=h.device, dtype=torch.bool)
        has_node[self.node_group] = True
        return torch.where(has_node.unsqueeze(-1), codes, self.empty_code.unsqueeze(0))
