"""open_text transparently reads .zst; SubstitutionDataset loads a .zst corpus and filters by `split`."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import zstandard  # noqa: E402

from manifold.data.io import open_text  # noqa: E402
from manifold.data.mlm_data import read_sequences  # noqa: E402
from manifold.data.substitution_data import SubstitutionDataset  # noqa: E402

AA20 = "ACDEFGHIKLMNPQRSTVWY"


class _StubPLM:
    aa_to_id = {c: 5 + i for i, c in enumerate(AA20)}


_REC = {"orf_nt": "ATGGCC", "orf_aa": "MA", "sub_nt": "G4A", "sub_aa": "A2T",
        "role": "nonsynonymous", "n_branch_subs": 1, "terminal": False, "group": "g"}


def _write(tmp_path, recs):
    text = "".join(json.dumps(r) + "\n" for r in recs)
    (tmp_path / "c.jsonl").write_text(text)
    (tmp_path / "c.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(text.encode()))


def test_open_text_zst_matches_plain(tmp_path):
    _write(tmp_path, [{**_REC, "split": "train"}, {**_REC, "split": "test"}])
    with open_text(tmp_path / "c.jsonl.zst") as a, open_text(tmp_path / "c.jsonl") as b:
        assert [l for l in a] == [l for l in b]


def test_dataset_reads_zst_and_split(tmp_path):
    _write(tmp_path, [{**_REC, "split": "train"}, {**_REC, "split": "train"}, {**_REC, "split": "test"}])
    z = str(tmp_path / "c.jsonl.zst")
    assert len(SubstitutionDataset(z, _StubPLM())) == 3                       # whole corpus
    assert len(SubstitutionDataset(z, _StubPLM(), split="train")) == 2
    assert len(SubstitutionDataset(z, _StubPLM(), split="test")) == 1
    it = SubstitutionDataset(z, _StubPLM(), split="train").items[0]
    assert len(it.pos) == 18 and it.split == "train" and it.aln_pos is None   # candidates derived from orf_nt


def _faa_zst(path, headers_seqs):
    text = "".join(f">{h}\n{s}\n" for h, s in headers_seqs)
    path.write_bytes(zstandard.ZstdCompressor().compress(text.encode()))


def test_read_sequences_faa_zst_strips_headers(tmp_path):
    p = tmp_path / "corpus.faa.zst"
    _faa_zst(p, [("atlas|c1|m", "MVAET"), ("atlas|c2|m", "MKQHK")])
    assert read_sequences(str(p)) == ["MVAET", "MKQHK"]           # FASTA headers stripped, .zst decompressed


def test_read_sequences_dir_and_glob_concat_sorted(tmp_path):
    d = tmp_path / "rehearsal"
    d.mkdir()
    _faa_zst(d / "part-0000.faa.zst", [("a", "AAAA")])
    _faa_zst(d / "part-0001.faa.zst", [("b", "CCCC"), ("c", "DDDD")])
    (d / "meta.json").write_text("{}")                           # non-sequence file must be ignored
    expected = ["AAAA", "CCCC", "DDDD"]                          # shards read in sorted order, concatenated
    assert read_sequences(str(d)) == expected                    # directory
    assert read_sequences(str(d / "part-*.faa.zst")) == expected  # glob


def test_read_sequences_one_per_line_plain(tmp_path):
    p = tmp_path / "seqs.txt"
    p.write_text("MVAET\nMKQHK\n")
    assert read_sequences(str(p)) == ["MVAET", "MKQHK"]          # legacy one-per-line still works
