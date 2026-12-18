"""The learning rate over a training."""

from __future__ import annotations

import math


def warmup_cosine(step: int, total: int, warmup: float = 0.1, floor: float = 0.01) -> float:
    """A factor for the learning rate: up in a straight line, then down along a cosine.

    An LSTM with a large rate from the first step on often gets stuck in an answer of blanks only.
    """
    rising = max(1, round(total * warmup))
    if step < rising:
        return (step + 1) / rising
    done = min(1.0, (step - rising) / max(1, total - rising))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * done))
