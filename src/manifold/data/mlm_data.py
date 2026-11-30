"""Masked-LM data: a sequence dataset + the HuggingFace masking collator.

Sequences come from a FASTA or a plain-text (one-per-line) file — a single file, a directory of shards,
or a glob (shards concatenated in sorted order) — with ``.zst`` decompressed on the fly. Masking (BERT
80/10/10) is delegated to ``transformers.DataCollatorForLanguageModeling``, so the trunk sees standard
masked inputs and ``labels`` with -100 on unmasked positions.
"""
from __future__ import annotations

import glob
import os

import torch
from torch.utils.data import Dataset

from .io import open_text

# Sequence-file suffixes recognized when a corpus path is a directory of shards (skips meta.json etc.).
_SEQ_SUFFIXES = (".faa.zst", ".faa", ".fasta.zst", ".fasta", ".fa.zst", ".fa",
                 ".seqs.zst", ".seqs", ".txt.zst", ".txt")


def _resolve_corpus_files(path: str) -> list[str]:
    """A corpus path may be a single file, a directory of shards, or a glob -> sorted file list."""
    if any(c in path for c in "*?["):
        files = sorted(glob.glob(path))
    elif os.path.isdir(path):
        files = [f for f in sorted(glob.glob(os.path.join(path, "*"))) if f.endswith(_SEQ_SUFFIXES)]
    else:
        files = [path]
    if not files:
        raise FileNotFoundError(f"no sequence shards found for MLM corpus path: {path}")
    return files


def _read_one(path: str) -> list[str]:
    with open_text(path) as fh:
        text = fh.read()
    if text.lstrip().startswith(">"):                            # FASTA (headers stripped)
        seqs, cur = [], []
        for line in text.splitlines():
            if line.startswith(">"):
                if cur:
                    seqs.append("".join(cur)); cur = []
            else:
                cur.append(line.strip())
        if cur:
            seqs.append("".join(cur))
        return seqs
    return [ln.strip() for ln in text.splitlines() if ln.strip()]  # one sequence per line


def read_sequences(path: str) -> list[str]:
    """MLM sequences from a FASTA or one-per-line file, a directory of such shards, or a glob (shards
    read sorted and concatenated). ``.zst`` is decompressed transparently; FASTA headers are stripped."""
    seqs: list[str] = []
    for f in _resolve_corpus_files(path):
        seqs.extend(_read_one(f))
    return seqs


class SequenceDataset(Dataset):
    """Tokenizes sequences on the fly for MLM. Returns dicts the LM collator consumes."""

    def __init__(self, sequences: list[str], tokenizer, max_len: int = 1024) -> None:
        self.sequences = sequences
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, i: int) -> dict:
        enc = self.tokenizer(self.sequences[i], truncation=True, max_length=self.max_len)
        return {k: torch.tensor(v) for k, v in enc.items()}


def mlm_collator(tokenizer, mlm_probability: float = 0.15):
    """BERT 80/10/10 masking collator (pads + masks a batch of tokenized sequences)."""
    from transformers import DataCollatorForLanguageModeling

    return DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=mlm_probability)
