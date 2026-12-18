"""From grey pixels to what the network is given."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def normalize(images: torch.Tensor) -> torch.Tensor:
    """Bytes [B, 32, 256] to numbers from -1 to 1, [B, 1, 32, 256].

    Colour says nothing about the text, so there is one channel and not three.
    """
    return images.unsqueeze(1).float() / 127.5 - 1


def augment(images: torch.Tensor) -> torch.Tensor:
    """Changes contrast and brightness of each image, and blurs some. For training only."""
    n = len(images)
    contrast = 1 + 0.4 * (torch.rand(n, 1, 1, 1) - 0.5)
    brightness = 0.4 * (torch.rand(n, 1, 1, 1) - 0.5)
    out = images * contrast + brightness
    line = torch.tensor([0.25, 0.5, 0.25])
    soft = F.conv2d(F.pad(out, (1, 1, 1, 1), mode="replicate"), (line[:, None] * line)[None, None])
    return torch.where(torch.rand(n, 1, 1, 1) < 0.2, soft, out).clamp(-1, 1)
