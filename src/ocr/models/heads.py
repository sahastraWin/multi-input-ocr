"""What the model answers: the text, the quality of the image and the language."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class CTCHead(nn.Module):
    """Log probabilities of every character at every step. CTC adds up probabilities of whole
    paths, and products of 64 of them are only safe as sums of logarithms."""

    def __init__(self, features: int, vocab_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(features, vocab_size)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.log_softmax(self.linear(features), dim=-1)


class LineHead(nn.Module):
    """One answer for the whole line, from the mean over all steps."""

    def __init__(self, features: int, classes: int) -> None:
        super().__init__()
        self.classify = nn.Sequential(
            nn.Linear(features, features // 4), nn.ReLU(), nn.Dropout(0.3), nn.Linear(features // 4, classes)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.classify(features.mean(dim=1))
