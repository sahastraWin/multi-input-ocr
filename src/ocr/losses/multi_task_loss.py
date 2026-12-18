"""Three ways to add up the losses of several tasks."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

TASKS = ("text", "quality", "language")


class FixedWeights(nn.Module):
    """Weights chosen by hand. The text is what matters, so the others count less."""

    def __init__(self, weights: Sequence[float]) -> None:
        super().__init__()
        self.values = torch.tensor(list(weights))

    def forward(self, losses: torch.Tensor) -> torch.Tensor:
        return (self.values[: len(losses)] * losses).sum()

    def weights(self) -> list[float]:
        return self.values.tolist()


class UncertaintyWeights(nn.Module):
    """One learned sigma per task (Kendall et al., 2018): L / (2 sigma^2) + log(sigma).

    For a fixed L, the sum is smallest at sigma^2 = L, so a task is weighted with about 1 / (2 L):
    a task that cannot be solved well counts less. Without log(sigma), an endless sigma would make
    every loss vanish. The parameter is log(sigma), which may be any number while sigma stays
    positive.
    """

    LIMIT = 4.0

    def __init__(self, tasks: int) -> None:
        super().__init__()
        self.log_sigma = nn.Parameter(torch.zeros(tasks))

    def forward(self, losses: torch.Tensor) -> torch.Tensor:
        return (0.5 * torch.exp(-2 * self.log_sigma) * losses + self.log_sigma).sum()

    @torch.no_grad()
    def keep_in_range(self) -> None:
        """After a step. Clamping inside `forward` would also cut off the gradient that leads back."""
        self.log_sigma.clamp_(-self.LIMIT, self.LIMIT)

    def weights(self) -> list[float]:
        return (0.5 * torch.exp(-2 * self.log_sigma)).tolist()


class GradNormWeights(nn.Module):
    """Weights that let every task pull equally hard (Chen et al., 2018).

    The pull of a task is the length of its gradient. A task that has improved less than the others
    since the start may pull a little harder. The gradient is taken at the features that all tasks
    share and not at the weights of a layer, which needs one pass through the small heads only.
    """

    def __init__(self, tasks: int, alpha: float = 0.5, learning_rate: float = 0.01) -> None:
        super().__init__()
        self.values = nn.Parameter(torch.ones(tasks))
        self.alpha = alpha
        self.optimizer = torch.optim.Adam([self.values], lr=learning_rate)
        self.first: torch.Tensor | None = None

    def forward(self, losses: torch.Tensor) -> torch.Tensor:
        return (self.values.detach() * losses).sum()

    def update(self, losses: torch.Tensor, shared: torch.Tensor) -> None:
        """Call this before the backward pass of the model."""
        pulls = torch.stack([torch.autograd.grad(loss, shared, retain_graph=True)[0].norm() for loss in losses])
        now = losses.detach()
        if self.first is None:
            self.first = now.clamp_min(1e-8)
        speed = now / self.first
        wanted = (self.values.detach() * pulls).mean() * (speed / speed.mean().clamp_min(1e-8)) ** self.alpha
        self.optimizer.zero_grad()
        (self.values * pulls - wanted).abs().sum().backward()
        self.optimizer.step()
        with torch.no_grad():
            self.values.clamp_min_(1e-3)
            self.values.mul_(len(self.values) / self.values.sum())

    def weights(self) -> list[float]:
        return self.values.tolist()


Weighting = FixedWeights | UncertaintyWeights | GradNormWeights


def build_weighting(strategy: str, quality_weight: float, language_weight: float) -> Weighting:
    if strategy == "uncertainty":
        return UncertaintyWeights(len(TASKS))
    if strategy == "gradnorm":
        return GradNormWeights(len(TASKS))
    return FixedWeights((1.0, quality_weight, language_weight))
