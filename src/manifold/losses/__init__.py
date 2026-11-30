"""Losses: masked-LM, the fixation readout, and the substitution / co-training objective."""
from .mlm import log_softmax_logits, mlm_loss_from_logits
from .readout import KappaReadout, log_phi, phi
from .substitution import co_loss, substitution_log_odds, substitution_nll

__all__ = [
    "KappaReadout", "phi", "log_phi",
    "mlm_loss_from_logits", "log_softmax_logits",
    "substitution_log_odds", "substitution_nll", "co_loss",
]
