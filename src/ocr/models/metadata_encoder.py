"""From the facts about an image to one vector."""

from __future__ import annotations

import torch
from torch import nn


class MetadataEncoder(nn.Module):
    """A small MLP, and a learned vector for images that come without metadata.

    LayerNorm works on each sample alone, so a single image at inference is treated exactly like
    one in a batch.
    """

    def __init__(self, inputs: int, features: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(inputs, features // 4),
            nn.LayerNorm(features // 4),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(features // 4, features // 2),
            nn.LayerNorm(features // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(features // 2, features),
            nn.LayerNorm(features),
        )
        self.unknown = nn.Parameter(torch.zeros(features))

    def forward(self, metadata: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        """[B, inputs] and a mask [B] to [B, features]."""
        return torch.where(known.unsqueeze(1), self.mlp(metadata), self.unknown)
