"""The images of one split as a PyTorch dataset, and the batches that CTC needs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.ocr.data.synthetic_generator import MAX_BLUR, MAX_NOISE, MAX_ROTATION, Metadata, Sample, SplitName, read_samples
from src.ocr.data.texts import LANGUAGES
from src.ocr.data.vocab import CharVocab

QUALITIES = ("low", "medium", "high")
# These two limits cut the generated images into three groups of about the same size.
QUALITY_LIMITS = (0.42, 0.575)
METADATA_FIELDS = ("font size", "blur", "noise", "rotation", "underline", "strikethrough", "brightness")


class DataMissing(Exception):
    """The samples have not been generated yet."""


class OCRItem(NamedTuple):
    image: torch.Tensor
    metadata: torch.Tensor
    label: torch.Tensor
    quality: int
    language: int
    sample: Sample


class OCRBatch(NamedTuple):
    images: torch.Tensor  # [B, 32, 256] bytes
    metadata: torch.Tensor  # [B, 7]
    labels: torch.Tensor  # [sum of all lengths]
    label_lengths: torch.Tensor  # [B]
    quality: torch.Tensor  # [B]
    language: torch.Tensor  # [B]
    texts: list[str]


def metadata_to_tensor(meta: Metadata) -> torch.Tensor:
    """Seven numbers of about the same size.

    The quality score is not among them. It is calculated from the others, and the quality head
    would only have to pass it on.
    """
    values = [
        np.clip(meta.font_size / 48, 0, 1),
        np.clip(meta.blur_sigma / MAX_BLUR, 0, 1),
        np.clip(meta.noise_rate / MAX_NOISE, 0, 1),
        np.clip(meta.rotation_deg / MAX_ROTATION, -1, 1),
        float(meta.has_underline),
        float(meta.has_strikethrough),
        np.clip(meta.brightness_factor, 0, 2) - 1,
    ]
    return torch.tensor(values, dtype=torch.float32)


def quality_class(score: float) -> int:
    return sum(score >= limit for limit in QUALITY_LIMITS)


class OCRDataset(Dataset[OCRItem]):
    """Keeps the images in memory. 8,000 of them need 66 MB, and decoding PNG files each epoch would cost more."""

    def __init__(self, samples: Sequence[tuple[Sample, np.ndarray]], vocab: CharVocab) -> None:
        self.samples = [s for s, _ in samples]
        self.images = torch.from_numpy(np.stack([image for _, image in samples]))
        self.metadata = torch.stack([metadata_to_tensor(s.metadata) for s in self.samples])
        self.labels = [torch.tensor(vocab.encode(s.text)) for s in self.samples]

    @classmethod
    def from_folder(cls, folder: Path, split: SplitName, vocab: CharVocab) -> OCRDataset:
        try:
            loaded = []
            for sample, path in read_samples(folder, split):
                with Image.open(path) as image:
                    loaded.append((sample, np.asarray(image.convert("L"))))
        except FileNotFoundError:
            raise DataMissing("There is no training data yet. Make it with: python main.py generate-data") from None
        return cls(loaded, vocab)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> OCRItem:
        sample = self.samples[index]
        return OCRItem(
            image=self.images[index],
            metadata=self.metadata[index],
            label=self.labels[index],
            quality=quality_class(sample.metadata.quality_score),
            language=LANGUAGES.index(sample.language),
            sample=sample,
        )


def collate(items: Sequence[OCRItem]) -> OCRBatch:
    """Labels go one after the other into a single tensor, together with their lengths.

    Padding them to the same length works too, but only if the lengths are right as well. This way
    there is no padding that could be taken for text.
    """
    return OCRBatch(
        images=torch.stack([i.image for i in items]),
        metadata=torch.stack([i.metadata for i in items]),
        labels=torch.cat([i.label for i in items]),
        label_lengths=torch.tensor([len(i.label) for i in items]),
        quality=torch.tensor([i.quality for i in items]),
        language=torch.tensor([i.language for i in items]),
        texts=[i.sample.text for i in items],
    )
