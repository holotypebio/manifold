"""Tiny IO helper: open a text file for line iteration, transparently decompressing ``.zst``.

The substitution corpus ships zstd-compressed (e.g. ``substitutions.jsonl.zst``), so every corpus reader
(``SubstitutionDataset``, ``_scan_group_map``) goes through ``open_text`` rather than bare ``open``.
"""
from __future__ import annotations


def open_text(path):
    """Return a text-mode file object (line-iterable). ``.zst`` paths are decompressed on the fly.

    Use as a context manager::

        with open_text(path) as fh:
            for line in fh:
                ...
    """
    p = str(path)
    if p.endswith(".zst"):
        import zstandard
        return zstandard.open(p, "rt", encoding="utf-8")
    return open(p, "rt", encoding="utf-8")
