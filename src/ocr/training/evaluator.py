"""Measures a model on a split."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Literal, NamedTuple

import torch

from src.ocr.data.dataset import OCRBatch, OCRDataset, collate
from src.ocr.data.transforms import normalize
from src.ocr.data.vocab import CharVocab
from src.ocr.inference.ctc_decoder import greedy_decode
from src.ocr.losses.ctc_loss import ctc_loss
from src.ocr.models.multi_input_ocr import ModelOutput, MultiInputOCR
from src.ocr.training.metrics import ReadingScore

# What the model is told about the images: the truth, nothing, or the truth about another image.
MetadataMode = Literal["true", "unknown", "swapped"]


class Evaluation(NamedTuple):
    reading: ReadingScore
    loss: float
    quality_accuracy: float | None
    language_accuracy: float | None
    predicted: list[str]


@torch.inference_mode()
def all_log_probs(model: MultiInputOCR, data: OCRDataset, mode: MetadataMode = "true", batch_size: int = 64) -> torch.Tensor:
    """[N, T, vocabulary] for every image of a split."""
    return torch.cat([out.log_probs for out, _ in _outputs(model, data, mode, batch_size)])


def _outputs(model: MultiInputOCR, data: OCRDataset, mode: MetadataMode, batch_size: int) -> Iterator[tuple[ModelOutput, OCRBatch]]:
    model.eval()
    metadata = data.metadata.roll(1, dims=0) if mode == "swapped" else data.metadata
    for start in range(0, len(data), batch_size):
        chosen = range(start, min(start + batch_size, len(data)))
        batch = collate([data[i] for i in chosen])
        told = None if mode == "unknown" else metadata[chosen.start : chosen.stop]
        yield model(normalize(batch.images), told), batch


@torch.inference_mode()
def evaluate(
    model: MultiInputOCR, data: OCRDataset, vocab: CharVocab, mode: MetadataMode = "true", batch_size: int = 64
) -> Evaluation:
    predicted: list[str] = []
    loss = 0.0
    right = {"quality": 0, "language": 0}
    extra = model.quality_head is not None
    for out, batch in _outputs(model, data, mode, batch_size):
        loss += float(ctc_loss(out.log_probs, batch.labels, batch.label_lengths)) * len(batch.images)
        predicted += [greedy_decode(p, vocab) for p in out.log_probs]
        if out.quality is not None and out.language is not None:
            right["quality"] += int((out.quality.argmax(1) == batch.quality).sum())
            right["language"] += int((out.language.argmax(1) == batch.language).sum())
    return Evaluation(
        reading=ReadingScore.of(predicted, [s.text for s in data.samples]),
        loss=loss / len(data),
        quality_accuracy=right["quality"] / len(data) if extra else None,
        language_accuracy=right["language"] / len(data) if extra else None,
        predicted=predicted,
    )
