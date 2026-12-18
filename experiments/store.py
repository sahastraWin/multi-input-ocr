"""Finished runs on disk: one folder with result.json and weights.pt.

Runs come from two places. `experiments/pretrained` is part of the project, so that there is
something to look at before anything has been trained. New runs go to `var/runs`.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import torch
from pydantic import BaseModel, ValidationError

from src.config import PROJECT_ROOT, ExperimentConfig, get_settings
from src.logger import get_logger
from src.ocr.data.vocab import CharVocab
from src.ocr.models.multi_input_ocr import MultiInputOCR
from src.ocr.training.analysis import Confusion, DamageGroup
from src.ocr.training.trainer import EpochRecord

logger = get_logger(__name__)

PRETRAINED = PROJECT_ROOT / "experiments" / "pretrained"
RUN_ID = re.compile(r"[a-z0-9_]+(-[a-z0-9_]+)*")


class RunNotFound(Exception):
    """There is no run with this id."""


class Reading(BaseModel):
    cer: float
    wer: float
    exact: float


class SplitScores(BaseModel):
    """The same images, read with three kinds of metadata."""

    true: Reading
    unknown: Reading
    # Every image gets the metadata of the image before it.
    swapped: Reading
    quality_accuracy: float | None
    language_accuracy: float | None


class RunResult(BaseModel):
    id: str
    created_at: datetime
    config: ExperimentConfig
    characters: str
    training_images: int
    epochs: list[EpochRecord]
    best_epoch: int
    cancelled: bool
    seconds: float
    parameters: int
    test: SplitScores
    new_fonts: SplitScores
    by_damage: list[DamageGroup]
    confusions: list[Confusion]
    warning: str | None


def _folders() -> Iterator[Path]:
    for root in (get_settings().runs, PRETRAINED):
        if root.exists():
            yield from (f for f in root.iterdir() if (f / "result.json").exists())


def _folder(run_id: str) -> Path:
    # The id comes from a web address, so it must not be able to point anywhere else.
    if RUN_ID.fullmatch(run_id):
        for root in (get_settings().runs, PRETRAINED):
            if (root / run_id / "result.json").exists():
                return root / run_id
    raise RunNotFound(f"There is no run {run_id!r}.")


def is_pretrained(run_id: str) -> bool:
    return _folder(run_id).parent == PRETRAINED


def save(result: RunResult, model: MultiInputOCR, root: Path | None = None) -> Path:
    folder = (root or get_settings().runs) / result.id
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "weights.pt")
    # Written last and in one move: a folder with a result is always complete.
    partial = folder / "result.part"
    partial.write_text(result.model_dump_json(), encoding="utf-8")
    os.replace(partial, folder / "result.json")
    return folder


def load(run_id: str) -> RunResult:
    try:
        return RunResult.model_validate_json((_folder(run_id) / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValidationError) as exc:
        raise RunNotFound(f"The run {run_id!r} cannot be read.") from exc


def load_model(run_id: str) -> tuple[MultiInputOCR, CharVocab]:
    """The model with the weights that were trained, ready to read."""
    result = load(run_id)
    vocab = CharVocab(result.characters)
    model = MultiInputOCR(result.config, vocab.size)
    # weights_only: a file with weights must not be able to run code.
    model.load_state_dict(torch.load(_folder(run_id) / "weights.pt", map_location="cpu", weights_only=True))
    return model.eval(), vocab


def list_runs() -> list[RunResult]:
    """Newest first."""
    runs = []
    for folder in _folders():
        try:
            runs.append(load(folder.name))
        except RunNotFound:
            logger.warning("unreadable_run", folder=str(folder))
    return sorted(runs, key=lambda r: r.created_at, reverse=True)


def delete(run_id: str) -> None:
    shutil.rmtree(_folder(run_id))
