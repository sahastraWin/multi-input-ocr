"""One image in, everything the model has to say about it out."""

from __future__ import annotations

import io
import math
import time
from functools import lru_cache
from typing import Literal, Optional

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from src.ocr.data.dataset import QUALITIES, metadata_to_tensor
from src.ocr.data.synthetic_generator import Metadata, fit, training_texts
from src.ocr.data.texts import LANGUAGES
from src.ocr.data.transforms import normalize
from src.ocr.data.vocab import BLANK, CharVocab
from src.ocr.inference.ctc_decoder import beam_search, greedy_decode
from src.ocr.inference.language_model import CharacterModel
from src.ocr.models.multi_input_ocr import MultiInputOCR

Decoder = Literal["greedy", "beam", "beam_lm"]
# Chosen on the validation images: see `decoding` in benchmarks/results.json.
LM_WEIGHT, LENGTH_BONUS, BEAM_WIDTH = 0.2, 0.0, 10
MAX_PIXELS = 40_000_000


class UnusableImage(Exception):
    """The upload is not an image that can be read."""


class Step(BaseModel):
    """What the model thinks at one of the 64 steps."""

    # "" stands for the blank.
    character: str
    probability: float
    second: str
    second_probability: float


class Candidate(BaseModel):
    text: str
    # Share among the candidates that were kept, not the probability of being right.
    share: float


class Prediction(BaseModel):
    text: str
    greedy: str
    steps: list[Step]
    candidates: list[Candidate]
    quality: Optional[dict[str, float]]
    language: Optional[dict[str, float]]
    attention: Optional[list[float]]
    milliseconds: float


def open_image(data: bytes) -> Image.Image:
    """An upload as a 32 x 256 line of dark text on a light background."""
    try:
        with Image.open(io.BytesIO(data)) as found:
            if found.width * found.height > MAX_PIXELS:
                raise UnusableImage("The image is too large. 40 megapixels are the limit.")
            image = ImageOps.exif_transpose(found)
            if image.has_transparency_data:
                image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image.convert("RGBA"))
            grey = image.convert("L")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError, ValueError):
        raise UnusableImage("This file could not be opened as an image.") from None
    pixels = np.asarray(grey)
    background = float(np.median(pixels))
    if background < 110:  # light text on a dark background
        grey, background = ImageOps.invert(grey), 255 - background
    grey = _crop(grey, background)
    if grey.height > grey.width * 2:
        raise UnusableImage("This does not look like a line of text. Cut out one line from left to right.")
    return fit(grey, round(background))


def _crop(image: Image.Image, background: float) -> Image.Image:
    """Cut off empty space around the text. The model has only seen lines that fill the height."""
    ink = np.abs(np.asarray(image, dtype=np.float32) - background) > 50
    rows, columns = np.flatnonzero(ink.mean(axis=1) > 0.004), np.flatnonzero(ink.any(axis=0))
    if not len(rows) or not len(columns):
        raise UnusableImage("There is nothing to read in this image. It has only one shade.")
    margin = max(2, (rows[-1] - rows[0] + 1) // 5)
    return image.crop(
        (
            max(0, columns[0] - margin),
            max(0, rows[0] - margin),
            min(image.width, columns[-1] + 1 + margin),
            min(image.height, rows[-1] + 1 + margin),
        )
    )


@lru_cache(maxsize=1)
def get_language_model() -> CharacterModel:
    """Counted in the texts of the training images, and in no others."""
    return CharacterModel(training_texts(8000))


def decode(log_probs: torch.Tensor, vocab: CharVocab, decoder: Decoder, width: int = BEAM_WIDTH) -> list[tuple[str, float]]:
    if decoder == "greedy":
        return [(greedy_decode(log_probs, vocab), 0.0)]
    if decoder == "beam":
        return beam_search(log_probs, vocab, width)
    return beam_search(log_probs, vocab, width, get_language_model(), LM_WEIGHT, LENGTH_BONUS)


def _named(logits: torch.Tensor | None, names: tuple[str, ...]) -> dict[str, float] | None:
    if logits is None:
        return None
    return {name: round(p, 4) for name, p in zip(names, logits[0].softmax(dim=0).tolist(), strict=True)}


@torch.inference_mode()
def predict(
    model: MultiInputOCR,
    vocab: CharVocab,
    image: Image.Image,
    metadata: Metadata | None,
    decoder: Decoder = "greedy",
    width: int = BEAM_WIDTH,
) -> Prediction:
    began = time.perf_counter()
    model.eval()
    pixels = torch.from_numpy(np.array(image, dtype=np.uint8)).unsqueeze(0)
    out = model(normalize(pixels), None if metadata is None else metadata_to_tensor(metadata).unsqueeze(0))
    log_probs = out.log_probs[0]
    found = decode(log_probs, vocab, decoder, width)
    total = sum(math.exp(score - found[0][1]) for _, score in found)
    best = log_probs.exp().topk(2, dim=-1)
    return Prediction(
        text=found[0][0],
        greedy=greedy_decode(log_probs, vocab),
        steps=[
            Step(
                character="" if a == BLANK else vocab.decode([a]),
                probability=round(p, 4),
                second="" if b == BLANK else vocab.decode([b]),
                second_probability=round(q, 4),
            )
            for (a, b), (p, q) in zip(best.indices.tolist(), best.values.tolist(), strict=True)
        ],
        candidates=[Candidate(text=text, share=round(math.exp(score - found[0][1]) / total, 4)) for text, score in found],
        quality=_named(out.quality, QUALITIES),
        language=_named(out.language, LANGUAGES),
        attention=None if out.attention is None else [round(v, 4) for v in out.attention[0].tolist()],
        milliseconds=round((time.perf_counter() - began) * 1000, 1),
    )
