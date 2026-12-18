"""The training loop."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import ExperimentConfig
from src.logger import get_logger
from src.ocr.data.dataset import OCRBatch, OCRDataset, collate
from src.ocr.data.transforms import augment, normalize
from src.ocr.data.vocab import CharVocab
from src.ocr.losses.ctc_loss import ctc_loss
from src.ocr.losses.multi_task_loss import GradNormWeights, UncertaintyWeights, build_weighting
from src.ocr.models.multi_input_ocr import MultiInputOCR
from src.ocr.training.evaluator import evaluate
from src.ocr.training.lr_scheduler import warmup_cosine

logger = get_logger(__name__)


class TrainingDiverged(Exception):
    """The loss became infinite or NaN. Nothing learned after that point is usable."""


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    # Means over the epoch: text, quality, language
    losses: list[float]
    weights: list[float]
    val_loss: float
    val_cer: float
    val_wer: float
    learning_rate: float
    grad_norm: float
    seconds: float


@dataclass
class TrainingHistory:
    epochs: list[EpochRecord] = field(default_factory=list)
    best_epoch: int = 0
    cancelled: bool = False
    seconds: float = 0.0


class OCRTrainer:
    def __init__(self, model: MultiInputOCR, config: ExperimentConfig, vocab: CharVocab) -> None:
        self.model, self.config, self.vocab = model, config, vocab
        self.weighting = build_weighting(config.loss, config.quality_weight, config.language_weight)
        groups = [{"params": list(model.parameters())}]
        if isinstance(self.weighting, UncertaintyWeights):
            # Weight decay would pull every sigma towards 1.
            groups.append({"params": list(self.weighting.parameters()), "weight_decay": 0.0})  # type: ignore[dict-item]
        self.optimizer = torch.optim.AdamW(groups, lr=config.learning_rate, weight_decay=config.weight_decay)

    def losses(self, batch: OCRBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """The loss of each task, and the features they share."""
        known = torch.rand(len(batch.images)) >= self.config.metadata_dropout
        out = self.model(augment(normalize(batch.images)), batch.metadata, known)
        found = [ctc_loss(out.log_probs, batch.labels, batch.label_lengths)]
        if out.quality is not None and out.language is not None:
            found += [F.cross_entropy(out.quality, batch.quality), F.cross_entropy(out.language, batch.language)]
        return torch.stack(found), out.shared

    def train_step(self, batch: OCRBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """One update. Returns the losses and the length of the gradient before clipping."""
        self.model.train()
        losses, shared = self.losses(batch)
        if isinstance(self.weighting, GradNormWeights):
            self.weighting.update(losses, shared)
        self.optimizer.zero_grad()
        self.weighting(losses).backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.clip_norm)
        self.optimizer.step()
        if isinstance(self.weighting, UncertaintyWeights):
            self.weighting.keep_in_range()
        return losses.detach(), norm

    def fit(
        self,
        train: OCRDataset,
        val: OCRDataset,
        on_epoch: Callable[[EpochRecord], None] = lambda record: None,
        should_stop: Callable[[], bool] = lambda: False,
    ) -> TrainingHistory:
        """Train, then go back to the weights with the lowest validation CER."""
        order = torch.Generator().manual_seed(self.config.seed)
        # A last batch of one image would be too small for BatchNorm.
        loader = DataLoader(
            train, self.config.batch_size, shuffle=True, collate_fn=collate, generator=order, drop_last=len(train) % self.config.batch_size == 1
        )
        total, step = self.config.epochs * len(loader), 0
        history, best_cer = TrainingHistory(), math.inf
        best = copy.deepcopy(self.model.state_dict())
        began = time.perf_counter()
        for epoch in range(1, self.config.epochs + 1):
            started = time.perf_counter()
            losses, norms = [], []
            for batch in loader:
                if should_stop():
                    history.cancelled = True
                    break
                rate = self.config.learning_rate * warmup_cosine(step, total)
                for group in self.optimizer.param_groups:
                    group["lr"] = rate
                loss, norm = self.train_step(batch)
                losses.append(loss)
                norms.append(norm)
                step += 1
            if history.cancelled:
                break  # a half-finished epoch is dropped
            mean, norm = torch.stack(losses).mean(dim=0), torch.stack(norms).mean()
            if not (torch.isfinite(mean).all() and torch.isfinite(norm)):
                raise TrainingDiverged(f"The loss was no longer a number in epoch {epoch}. Try a lower learning rate.")
            found = evaluate(self.model, val, self.vocab)
            record = EpochRecord(
                epoch=epoch,
                losses=mean.tolist(),
                weights=self.weighting.weights()[: len(mean)],
                val_loss=found.loss,
                val_cer=found.reading.cer,
                val_wer=found.reading.wer,
                learning_rate=rate,
                grad_norm=float(norm),
                seconds=time.perf_counter() - started,
            )
            history.epochs.append(record)
            logger.info("epoch_done", epoch=epoch, losses=record.losses, val_cer=record.val_cer, weights=record.weights)
            on_epoch(record)
            if record.val_cer < best_cer:
                best_cer, history.best_epoch = record.val_cer, epoch
                best = copy.deepcopy(self.model.state_dict())
        self.model.load_state_dict(best)
        history.seconds = time.perf_counter() - began
        return history
