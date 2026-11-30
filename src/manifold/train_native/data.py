"""Dataset + collator for native (Trainer-based) co-training on the substitution corpus.

Each batch carries what both loss terms need: masked ``input_ids`` + ``labels`` for the masked-LM term,
the clean ``seq_ids`` + candidate structure (pos / ref_id / var_id / target / valid) + ``group`` for the
substitution term. The collator does BERT 80/10/10 masking so the Trainer path stays standard.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import Dataset

from ..models.small_mlm import AA_TO_ID, MASK_ID, encode_protein


class SubstitutionMLMDataset(Dataset):
    def __init__(self, path: str, ligand_map: dict) -> None:
        self.recs = []
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            cands = r["candidates"]
            self.recs.append({
                "tokens": encode_protein(r["sequence"]),
                "pos": [c["pos"] for c in cands],
                "ref": [AA_TO_ID[c["ref"]] for c in cands],
                "alt": [AA_TO_ID[c["alt"]] for c in cands],
                "observed": int(r["observed"]),
                "group": int(ligand_map.get(r["group"], 0)),
            })

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        return self.recs[i]


class SubstitutionMLMCollator:
    def __init__(self, mask_prob: float = 0.15, seed: int = 0) -> None:
        self.mask_prob = mask_prob
        self.gen = torch.Generator().manual_seed(seed)

    def _mask_8010(self, tokens):
        sel = torch.rand(tokens.shape, generator=self.gen) < self.mask_prob
        rows = torch.arange(len(tokens)); cols = torch.randint(tokens.size(1), (len(tokens),), generator=self.gen)
        sel[rows, cols] = True                                          # >=1 masked per row
        r = torch.rand(tokens.shape, generator=self.gen)
        inp = tokens.clone()
        inp[sel & (r < 0.8)] = MASK_ID
        rp = sel & (r >= 0.8) & (r < 0.9)
        inp[rp] = torch.randint(0, MASK_ID, (int(rp.sum()),), generator=self.gen)
        labels = torch.full_like(tokens, -100)
        labels[sel] = tokens[sel]
        return inp, labels

    def __call__(self, batch):
        B = len(batch)
        seq = torch.tensor([b["tokens"] for b in batch], dtype=torch.long)     # (B, L) clean
        cmax = max(len(b["pos"]) for b in batch)
        pos = torch.zeros(B, cmax, dtype=torch.long); ref = torch.zeros(B, cmax, dtype=torch.long)
        alt = torch.zeros(B, cmax, dtype=torch.long); valid = torch.zeros(B, cmax, dtype=torch.bool)
        for b, r in enumerate(batch):
            n = len(r["pos"])
            pos[b, :n] = torch.tensor(r["pos"]); ref[b, :n] = torch.tensor(r["ref"])
            alt[b, :n] = torch.tensor(r["alt"]); valid[b, :n] = True
        masked, labels = self._mask_8010(seq)
        return {"input_ids": masked, "labels": labels, "seq_ids": seq,
                "attention_mask": torch.ones_like(seq),
                "pos": pos, "ref_id": ref, "var_id": alt, "valid": valid,
                "target": torch.tensor([b["observed"] for b in batch], dtype=torch.long),
                "group": torch.tensor([b["group"] for b in batch], dtype=torch.long)}


class ESMCSubstitutionCollator:
    """ESM-C collator over ``SubstItem``s: tokenize with the ESM alphabet (<cls>/<eos>) + map candidate
    positions via ``collate_substitutions``, then BERT-mask for the MLM term. Reuses the existing pipeline
    so the ESM-C native path matches the Accelerate path bit-for-bit."""

    def __init__(self, tokenizer, mask_prob: float = 0.15, mask_fn=None) -> None:
        self.tokenizer = tokenizer
        self.mask_prob = mask_prob
        self.mask_fn = mask_fn                                         # e.g. small_mlm.mask_8010 (contour masking)

    def __call__(self, items):
        from ..data.substitution_data import collate_substitutions
        from ..train.trainer import mask_tokens
        b = collate_substitutions(items, self.tokenizer)               # clean input_ids + candidate fields
        if self.mask_fn is not None:
            masked, labels = self.mask_fn(b.input_ids, self.mask_prob)
        else:
            masked, labels = mask_tokens(b.input_ids, self.tokenizer, self.mask_prob)
        out = {"input_ids": masked, "labels": labels, "seq_ids": b.input_ids,
               "attention_mask": b.attention_mask, "pos": b.pos, "ref_id": b.ref_id, "var_id": b.var_id,
               "valid": b.valid, "target": b.target, "group": b.group}
        if b.soft_target is not None:                                  # denoised (aggregated) soft targets
            out["soft_target"] = b.soft_target
        if b.mu_type is not None:                                      # v4: mutation-spectrum type + role per candidate
            out["mu_type"] = b.mu_type
            out["role"] = b.role
        if b.dna_ids is not None:                                      # v4: parent ORF nt for the contextual mu head
            out["dna_ids"] = b.dna_ids
            out["dna_mask"] = b.dna_mask
        return out


class ESMCMLMCollator:
    """MLM-only collator for the native ESM-C tokenizer over a batch of raw sequence STRINGS: tokenize
    (<cls>/<eos>, padded) then BERT 80/10/10-mask (reusing ``mask_tokens``). Used for the broad
    "rehearsal" corpus in two-corpus co-training. Deliberately avoids ``DataCollatorForLanguageModeling``,
    whose ``tokenizer.pad()`` expects the ESM-C ``sequence_tokens`` key rather than ``input_ids``."""

    def __init__(self, tokenizer, mask_prob: float = 0.15, max_len: int = 1024, mask_only: bool = False,
                 mask_fn=None) -> None:
        self.tokenizer = tokenizer
        self.mask_prob = mask_prob
        self.max_len = max_len
        self.mask_only = mask_only                                # True = ESM-C-style mask-only (no 80/10/10)
        self.mask_fn = mask_fn                                    # e.g. small_mlm.mask_8010 (contour masking)

    def __call__(self, seqs):
        from ..train.trainer import mask_tokens
        enc = self.tokenizer(list(seqs), return_tensors="pt", padding=True,
                             truncation=True, max_length=self.max_len)
        if self.mask_fn is not None:
            masked, labels = self.mask_fn(enc["input_ids"], self.mask_prob, mask_only=self.mask_only)
        else:
            masked, labels = mask_tokens(enc["input_ids"], self.tokenizer, self.mask_prob,
                                         mask_only=self.mask_only)
        return {"input_ids": masked, "attention_mask": enc["attention_mask"], "labels": labels}
