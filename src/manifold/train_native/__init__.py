"""Native HuggingFace-``Trainer`` training path for the manifold conditioned masked-AA model.

The model is wrapped as a real ``AutoModelForMaskedLM`` (config + modeling + Auto-class registration, the
Omni-DNA pattern), and the custom substitution / co-training objective is supplied by overriding
``Trainer.compute_loss`` (``SubstitutionTrainer``). This unlocks the Trainer's optimizations — bf16,
torch.compile, fused AdamW, gradient checkpointing, DeepSpeed/FSDP, W&B — for the MLM/substitution loss.
"""
from .configuration_manifold import ManifoldConfig
from .data import SubstitutionMLMCollator, SubstitutionMLMDataset
from .modeling_esmc import ESMCForMaskedLM, ESMCMLMConfig
from .modeling_manifold import ManifoldForMaskedLM
from .trainer import SubstitutionTrainer

__all__ = ["ManifoldConfig", "ManifoldForMaskedLM", "SubstitutionTrainer",
           "SubstitutionMLMDataset", "SubstitutionMLMCollator", "ESMCForMaskedLM", "ESMCMLMConfig"]
