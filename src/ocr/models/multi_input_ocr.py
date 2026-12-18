"""The whole model."""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
from torch import nn

from src.config import ExperimentConfig
from src.ocr.data.dataset import METADATA_FIELDS, QUALITIES
from src.ocr.data.texts import LANGUAGES
from src.ocr.models.fusion import build_fusion
from src.ocr.models.heads import CTCHead, LineHead
from src.ocr.models.image_encoder import ImageEncoder
from src.ocr.models.metadata_encoder import MetadataEncoder


class ModelOutput(NamedTuple):
    log_probs: torch.Tensor  # [B, T, vocabulary]
    shared: torch.Tensor  # [B, T, features], what all tasks have in common
    quality: Optional[torch.Tensor] = None  # [B, 3]
    language: Optional[torch.Tensor] = None  # [B, 4]
    attention: Optional[torch.Tensor] = None  # [B, T]


class MultiInputOCR(nn.Module):
    """Image and metadata in, text, quality and language out.

    The two extra heads look at the image features before the fusion. The quality follows directly
    from the metadata, so a head that sees them would learn nothing about images.
    """

    def __init__(self, config: ExperimentConfig, vocab_size: int) -> None:
        super().__init__()
        self.image_encoder = ImageEncoder(config.width, config.lstm_layers, config.dropout)
        features = self.image_encoder.features
        self.metadata_encoder: Optional[MetadataEncoder] = None
        self.fusion: Optional[nn.Module] = None
        if config.fusion != "none":
            self.metadata_encoder = MetadataEncoder(len(METADATA_FIELDS), features // 2)
            self.fusion = build_fusion(config.fusion, features, features // 2)
        self.ctc_head = CTCHead(features, vocab_size)
        extra = config.loss != "ctc_only"
        self.quality_head = LineHead(features, len(QUALITIES)) if extra else None
        self.language_head = LineHead(features, len(LANGUAGES)) if extra else None
        self.heads_see_metadata = config.heads_see_metadata

    def forward(
        self, images: torch.Tensor, metadata: Optional[torch.Tensor] = None, known: Optional[torch.Tensor] = None
    ) -> ModelOutput:
        """`known` says which images have metadata. Without `metadata`, none has."""
        shared = self.image_encoder(images)
        features, attention = shared, None
        if self.fusion is not None and self.metadata_encoder is not None:
            n = len(images)
            if metadata is None:
                metadata, known = images.new_zeros(n, len(METADATA_FIELDS)), torch.zeros(n, dtype=torch.bool)
            elif known is None:
                known = torch.ones(n, dtype=torch.bool)
            features, attention = self.fusion(shared, self.metadata_encoder(metadata, known))
        seen = features if self.heads_see_metadata else shared
        return ModelOutput(
            log_probs=self.ctc_head(features),
            shared=shared,
            quality=self.quality_head(seen) if self.quality_head else None,
            language=self.language_head(seen) if self.language_head else None,
            attention=attention,
        )

    @property
    def size(self) -> int:
        return sum(p.numel() for p in self.parameters())
