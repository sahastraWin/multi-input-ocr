"""Runs one experiment from a config to a saved result."""

from __future__ import annotations

import secrets
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import torch

from experiments.store import Reading, RunResult, SplitScores, save
from src.config import ExperimentConfig, get_settings
from src.logger import get_logger
from src.ocr.data.dataset import OCRDataset
from src.ocr.data.synthetic_generator import SPLITS, SplitName
from src.ocr.data.vocab import CharVocab
from src.ocr.models.multi_input_ocr import MultiInputOCR
from src.ocr.training.analysis import by_damage, confusions
from src.ocr.training.evaluator import Evaluation, MetadataMode, evaluate
from src.ocr.training.trainer import EpochRecord, OCRTrainer

logger = get_logger(__name__)

# The batches are small. On 8 fast and 8 slow cores, 16 threads needed 40% longer than 8.
MAX_THREADS = 8

Datasets = dict[SplitName, OCRDataset]


class Cancelled(Exception):
    """Stopped before there was anything to keep."""


@lru_cache(maxsize=1)
def get_datasets() -> Datasets:
    data = {split: OCRDataset.from_folder(get_settings().samples, split, CharVocab()) for split in SPLITS}
    counted = Counter(item.quality for item in data["train"])  # type: ignore[attr-defined]
    if max(counted.values()) > 0.6 * len(data["train"]):
        logger.warning("one_quality_class_dominates", counts=dict(counted))
    return data


def _run_id(config: ExperimentConfig, now: datetime) -> str:
    name = "".join(c if c.isascii() and c.isalnum() else "_" for c in config.name.lower()).strip("_") or "run"
    return f"{name}-{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


def score(model: MultiInputOCR, data: OCRDataset, vocab: CharVocab) -> tuple[SplitScores, Evaluation]:
    """Read a split three times. A model without metadata gives the same answer each time."""
    modes: tuple[MetadataMode, ...] = ("true",) if model.fusion is None else ("true", "unknown", "swapped")
    found = {mode: evaluate(model, data, vocab, mode) for mode in modes}
    readings = {mode: Reading(**asdict(e.reading)) for mode, e in found.items()}
    true = found["true"]
    scores = SplitScores(
        true=readings["true"],
        unknown=readings.get("unknown", readings["true"]),
        swapped=readings.get("swapped", readings["true"]),
        quality_accuracy=true.quality_accuracy,
        language_accuracy=true.language_accuracy,
    )
    return scores, true


def run_experiment(
    config: ExperimentConfig,
    on_epoch: Callable[[EpochRecord], None] = lambda record: None,
    should_stop: Callable[[], bool] = lambda: False,
    on_stage: Callable[[str], None] = lambda stage: None,
    root: Path | None = None,
    keep: bool = True,
) -> RunResult:
    """Train and test. With `keep`, the result and the weights are saved."""
    on_stage("loading")
    data = get_datasets()
    vocab = CharVocab()
    torch.set_num_threads(min(MAX_THREADS, torch.get_num_threads()))
    torch.manual_seed(config.seed)
    model = MultiInputOCR(config, vocab.size)
    on_stage("training")
    history = OCRTrainer(model, config, vocab).fit(data["train"], data["val"], on_epoch, should_stop)
    if not history.epochs:
        raise Cancelled("The run was stopped before the first epoch was finished.")

    on_stage("measuring")
    test, read = score(model, data["test"], vocab)
    new_fonts, _ = score(model, data["new_fonts"], vocab)
    now = datetime.now(timezone.utc)
    result = RunResult(
        id=_run_id(config, now),
        created_at=now,
        config=config,
        characters=vocab.characters,
        training_images=len(data["train"]),
        epochs=history.epochs,
        best_epoch=history.best_epoch,
        cancelled=history.cancelled,
        seconds=history.seconds,
        parameters=model.size,
        test=test,
        new_fonts=new_fonts,
        by_damage=by_damage(data["test"].samples, read.predicted),
        confusions=confusions(read.predicted, [s.text for s in data["test"].samples]),
        warning="The model has not learned to read yet. Train it for more epochs." if test.true.cer > 0.5 else None,
    )
    if keep:
        save(result, model, root)
    logger.info("run_done", id=result.id, cer=test.true.cer, epochs=len(result.epochs))
    return result
