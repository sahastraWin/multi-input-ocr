"""From an image to a sequence of features, read from left to right."""

from __future__ import annotations

import torch
from torch import nn

STEPS = 64


def scaled(channels: int, width: float) -> int:
    return max(8, round(channels * width / 8) * 8)


class ImageEncoder(nn.Module):
    """Seven convolutions, then two bidirectional LSTM layers.

    The pooling halves the height four times, but the width only twice. Width is the direction of
    reading, and CTC needs at least one step per character, so 256 columns become 64 steps.

        32 x 256  -> 16 x 128 -> 8 x 64 -> 4 x 64 -> 2 x 64  -> 1 x 64
                pool 1     pool 2    pool 4     pool 6      last convolution

    Four poolings leave a height of 2. The last convolution is 2 high and has no padding in that
    direction, which turns the 2 rows into 1 without throwing one away.
    """

    CHANNELS = (64, 128, 256, 256, 512, 512, 512)
    POOLS = {0: (2, 2), 1: (2, 2), 3: (2, 1), 5: (2, 1)}

    def __init__(self, width: float = 1.0, lstm_layers: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        before = 1
        for i, full in enumerate(self.CHANNELS):
            channels, last = scaled(full, width), i == len(self.CHANNELS) - 1
            kernel, padding = ((2, 3), (0, 1)) if last else ((3, 3), (1, 1))
            # BatchNorm has its own offset, so the convolution needs none.
            layers += [nn.Conv2d(before, channels, kernel, padding=padding, bias=False), nn.BatchNorm2d(channels), nn.ReLU()]
            if i in self.POOLS:
                layers.append(nn.MaxPool2d(self.POOLS[i]))
            before = channels
        self.cnn = nn.Sequential(*layers)
        self.features = before
        self.lstm = nn.LSTM(
            before,
            before // 2,
            lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """[B, 1, 32, 256] to [B, 64, features]."""
        columns = self.cnn(images).squeeze(2).transpose(1, 2)
        return self.lstm(columns)[0]
