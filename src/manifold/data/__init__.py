"""Data: MLM sequences (+ masking collator) and the substitution corpus."""
from .io import open_text
from .mlm_data import SequenceDataset, mlm_collator, read_sequences
from .substitution_data import (SubstBatch, SubstitutionDataset, all_single_aa_candidates,
                                collate_substitutions)

__all__ = [
    "SequenceDataset", "mlm_collator", "read_sequences", "open_text",
    "SubstitutionDataset", "SubstBatch", "collate_substitutions", "all_single_aa_candidates",
]
