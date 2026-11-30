"""Standard genetic code + single-nucleotide candidate enumeration for the compact ``substitutions.jsonl``
corpus (substitutions-record/1, from the data-prep repo).

That corpus stores one record per *observed* substitution (parent ``orf_nt`` + the one sub); the candidate
set manifold's readout normalizes over — the 3L single-nucleotide moves off the parent ORF — is a
deterministic function of ``orf_nt`` and is regenerated here, matching contour's v4 card
(``cand_pos``/``cand_alt``/``mu_type``/``role``). No Biopython dependency: the standard table is built inline.
"""
from __future__ import annotations

# Standard genetic code, built in the canonical TCAG codon order (stops -> '*').
_BASES = "TCAG"
_AAS = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE = {a + b + c: _AAS[i] for i, (a, b, c) in enumerate(
    (a, b, c) for a in _BASES for b in _BASES for c in _BASES)}

# Nucleotide-change types, contour.readout.MUT_ORDER order: (from, to) over ACGT, from-major.
MUT_ORDER = ("AC", "AG", "AT", "CA", "CG", "CT", "GA", "GC", "GT", "TA", "TC", "TG")
_MUT_IDX = {m: i for i, m in enumerate(MUT_ORDER)}
_ACGT = "ACGT"

NONSYN, SYN, NONSENSE = 0, -1, -2


def codon_aa(codon: str) -> str:
    """Amino acid for one 3-nt codon ('*' stop, 'X' if any non-ACGT base)."""
    return CODON_TABLE.get(codon, "X")


def translate(orf_nt: str) -> str:
    """Translate an in-frame ORF; codons with any non-ACGT base -> 'X'."""
    return "".join(codon_aa(orf_nt[i:i + 3]) for i in range(0, len(orf_nt) - 2, 3))


def enumerate_nt_candidates(orf_nt: str):
    """All 3L single-nucleotide moves off the parent ORF, in (residue, codon-pos, alt-base) order.

    Returns ``(cand_pos, cand_alt, mu_type, role, keymap)``:
      * ``cand_pos[c]`` — 0-based residue index of candidate c
      * ``cand_alt[c]`` — variant AA letter; the *reference* AA for synonymous/nonsense (so var==ref -> ell=0)
      * ``mu_type[c]``  — index into MUT_ORDER of the nucleotide change
      * ``role[c]``     — 0 nonsyn / -1 synonymous / -2 nonsense
      * ``keymap``      — (0-based ORF-nt index, alt base) -> candidate index, to locate the observed sub
    """
    L = len(orf_nt) // 3
    cand_pos, cand_alt, mu_type, role = [], [], [], []
    keymap = {}
    for k in range(L):
        codon = orf_nt[3 * k:3 * k + 3]
        ref_aa = codon_aa(codon)
        for p in range(3):
            ref_b = codon[p]
            for alt_b in _ACGT:
                if alt_b == ref_b:
                    continue
                alt_aa = codon_aa(codon[:p] + alt_b + codon[p + 1:])
                if alt_aa == "X":                      # non-ACGT parent codon (shouldn't occur in an ORF)
                    continue
                r = NONSENSE if alt_aa == "*" else (SYN if alt_aa == ref_aa else NONSYN)
                keymap[(3 * k + p, alt_b)] = len(cand_pos)
                cand_pos.append(k)
                cand_alt.append(alt_aa if r == NONSYN else ref_aa)   # syn/nonsense: alt == ref
                mu_type.append(_MUT_IDX[ref_b + alt_b])
                role.append(r)
    return cand_pos, cand_alt, mu_type, role, keymap
