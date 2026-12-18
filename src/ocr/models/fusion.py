"""Three ways to bring the metadata into the image features. All keep the shape [B, T, features]."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
from torch import nn


class Fused(NamedTuple):
    features: torch.Tensor
    # Only for cross-attention: how much each step was looked at, [B, T].
    attention: Optional[torch.Tensor] = None


class ConcatFusion(nn.Module):
    """Puts the metadata next to the features of every step and mixes them with one linear layer."""

    def __init__(self, features: int, metadata: int) -> None:
        super().__init__()
        self.project = nn.Linear(features + metadata, features)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> Fused:
        repeated = metadata.unsqueeze(1).expand(-1, image.shape[1], -1)
        return Fused(self.project(torch.cat([image, repeated], dim=-1)))


class FiLMFusion(nn.Module):
    """The metadata chooses a factor and an offset for each feature: gamma * x + beta.

    The layer gives gamma - 1 and starts at zero. Training then begins with the image features as
    they are. With gamma itself starting near zero, almost nothing of the image would get through.
    """

    def __init__(self, features: int, metadata: int) -> None:
        super().__init__()
        self.generate = nn.Linear(metadata, 2 * features)
        nn.init.zeros_(self.generate.weight)
        nn.init.zeros_(self.generate.bias)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> Fused:
        change, beta = self.generate(metadata).unsqueeze(1).chunk(2, dim=-1)
        return Fused((1 + change) * image + beta)


class CrossAttentionFusion(nn.Module):
    """The metadata asks one question to the whole line, and the answer is added to every step.

    There is one query, so the added vector is the same at every step. It can say something about
    the line as a whole, but not about single characters.
    """

    def __init__(self, features: int, metadata: int, heads: int = 8) -> None:
        super().__init__()
        self.query = nn.Linear(metadata, features)
        self.attention = nn.MultiheadAttention(features, heads, batch_first=True)

    def forward(self, image: torch.Tensor, metadata: torch.Tensor) -> Fused:
        answer, weights = self.attention(self.query(metadata).unsqueeze(1), image, image)
        return Fused(image + answer, weights.squeeze(1))


FUSIONS: dict[str, type[nn.Module]] = {"concat": ConcatFusion, "film": FiLMFusion, "cross_attention": CrossAttentionFusion}


def build_fusion(strategy: str, features: int, metadata: int) -> nn.Module:
    return FUSIONS[strategy](features, metadata)
