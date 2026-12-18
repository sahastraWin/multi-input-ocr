"""Plots for a run."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments import store
from experiments.store import RunResult
from src.ocr.data.synthetic_generator import make_sample
from src.ocr.inference.predictor import predict
from src.ocr.losses.multi_task_loss import TASKS


def _save(figure: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(figure)
    return path


def training(result: RunResult, path: Path) -> Path:
    """Losses, error rate and task weights over the epochs."""
    epochs = [e.epoch for e in result.epochs]
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for i, task in enumerate(TASKS[: len(result.epochs[0].losses)]):
        axes[0].plot(epochs, [e.losses[i] for e in result.epochs], label=task)
        axes[2].plot(epochs, [e.weights[i] for e in result.epochs], label=task)
    axes[0].set(title="Training loss", yscale="log", xlabel="epoch")
    axes[1].plot(epochs, [100 * e.val_cer for e in result.epochs], color="black")
    axes[1].set(title="Wrong characters, validation (%)", xlabel="epoch", ylim=(0, None))
    axes[2].set(title="Weight of each task", xlabel="epoch", ylim=(0, None))
    axes[0].legend(frameon=False)
    return _save(figure, path)


def steps(result: RunResult, path: Path, index: int = 0) -> Path:
    """One test image, and what the model emits at each of the 64 steps."""
    sample, image = make_sample("test", index)
    found = predict(*store.load_model(result.id), image, sample.metadata)
    figure, axes = plt.subplots(2, 1, figsize=(10, 2.6), sharex=True, layout="constrained")
    n = len(found.steps)
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255, extent=(0, n, 0, 1), aspect="auto")
    axes[0].set(yticks=[], title=f"Read: {found.text}")
    for i, step in enumerate(found.steps):
        axes[1].bar(i + 0.5, step.probability, width=0.8, color="#e8432e" if step.character else "#cfd6de")
        if step.character:
            axes[1].text(i + 0.5, 1.04, step.character, ha="center", va="bottom", fontsize=9)
    axes[1].set(ylim=(0, 1.35), xlabel="step (grey: blank)", ylabel="probability")
    return _save(figure, path)


def save_all(result: RunResult, folder: Path) -> list[Path]:
    return [training(result, folder / f"training-{result.id}.png"), steps(result, folder / f"steps-{result.id}.png")]
