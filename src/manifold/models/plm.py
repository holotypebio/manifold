"""Protein-LM trunk: a thin, HuggingFace-native wrapper around an ESM-style masked model.

Supports any ``AutoModelForMaskedLM`` protein encoder:
  - ESM-2            ``facebook/esm2_t30_150M_UR50D`` (and other sizes) — native transformers, no extra deps.
  - ESM-C (via ESM++) ``Synthyra/ESMplusplus_small`` (~300M) / ``ESMplusplus_large`` (~600M), a faithful
                      HF-native reimplementation of ESM-C — pass ``trust_remote_code=True``. (The official
                      EvolutionaryScale ``ESMC-*`` repos also work but require their ``esm`` git package.)

Finetuning is controlled by ``freeze``: ``"none"`` (full finetune), ``"all"`` (frozen trunk, train only a
grafted head elsewhere), or an int N (finetune the top-N encoder layers). ``log_probs`` returns per-residue
log-probabilities aligned 1:1 to the input sequence (special tokens stripped) — the interface the
substitution readout and the evaluator consume.
"""
from __future__ import annotations

import torch
import torch.nn as nn

AA = "ACDEFGHIKLMNPQRSTVWY"


class PLM(nn.Module):
    def __init__(self, name: str = "facebook/esm2_t30_150M_UR50D", *, freeze="none",
                 trust_remote_code: bool = False, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.name = name
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
        self.model = AutoModelForMaskedLM.from_pretrained(
            name, trust_remote_code=trust_remote_code, torch_dtype=dtype)
        self.aa_to_id = {aa: self.tokenizer.convert_tokens_to_ids(aa) for aa in AA}
        self.mask_id = self.tokenizer.mask_token_id
        self._apply_freeze(freeze)

    # -- finetuning controls -------------------------------------------------
    def _encoder_layers(self):
        for path in ("esm.encoder.layer", "encoder.layer", "encoder.layers", "transformer.blocks", "layers"):
            obj, ok = self.model, True
            for a in path.split("."):
                if hasattr(obj, a):
                    obj = getattr(obj, a)
                else:
                    ok = False
                    break
            if ok and isinstance(obj, (nn.ModuleList, list)):
                return obj
        for m in self.model.modules():
            if isinstance(m, nn.ModuleList) and len(m) > 1:
                return m
        raise RuntimeError(f"could not locate encoder layers in {self.name}")

    def _apply_freeze(self, freeze) -> None:
        if freeze == "none":
            return                                                     # full finetune (default)
        for p in self.model.parameters():
            p.requires_grad_(False)
        if freeze == "all":
            return
        n = int(freeze)                                                # finetune the top-N layers
        for layer in list(self._encoder_layers())[-n:]:
            for p in layer.parameters():
                p.requires_grad_(True)

    def trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]

    # -- forward -------------------------------------------------------------
    def forward(self, input_ids, attention_mask=None, group=None):   # group ignored (unconditioned)
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    @torch.no_grad()
    def log_probs(self, sequences: list[str], *, group=None, device=None) -> torch.Tensor:  # group ignored
        """Per-residue log p(token | context) (B, L, V), specials stripped so index p is residue p.

        Sequences must be equal length here (the eval path scores one keyframe's variants, so length is the
        parent's); for ragged batches score per-sequence.
        """
        device = device or next(self.model.parameters()).device
        enc = self.tokenizer(sequences, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        logits = self.forward(input_ids, attn)                         # (B, T, V)
        logp = torch.log_softmax(logits.float(), dim=-1)
        # strip special tokens position-wise (assumes a leading CLS and trailing EOS, ESM convention)
        special = torch.tensor(
            [self.tokenizer.get_special_tokens_mask(ids, already_has_special_tokens=True)
             for ids in input_ids.tolist()], device=device, dtype=torch.bool)
        keep = ~special
        # for equal-length sequences the kept count is identical per row -> reshape to (B, L, V)
        L = int(keep[0].sum())
        return logp[keep].reshape(len(sequences), L, logp.size(-1))


def build_plm(name: str, *, freeze="none", trust_remote_code: bool = False, dtype=None) -> PLM:
    return PLM(name, freeze=freeze, trust_remote_code=trust_remote_code, dtype=dtype)
