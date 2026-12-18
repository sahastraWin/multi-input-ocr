"""The loss for reading."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.ocr.data.vocab import BLANK


def ctc_loss(log_probs: torch.Tensor, labels: torch.Tensor, label_lengths: torch.Tensor) -> torch.Tensor:
    """-log of the probability of all paths that read as the label, per character.

    A label that needs more steps than there are has no path, and its loss is infinite.
    `zero_infinity` leaves such an image out of the gradient instead of ruining the whole batch.
    """
    n, steps, _ = log_probs.shape
    lengths = torch.full((n,), steps, dtype=torch.long)
    # PyTorch wants [T, B, vocabulary].
    return F.ctc_loss(log_probs.transpose(0, 1), labels, lengths, label_lengths, blank=BLANK, zero_infinity=True)
