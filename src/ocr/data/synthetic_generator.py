"""Images of short texts, damaged in ways that are written down next to them."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import BaseModel

from src.config import PROJECT_ROOT
from src.logger import get_logger
from src.ocr.data.texts import LANGUAGES, Language, random_text

logger = get_logger(__name__)

HEIGHT, WIDTH = 32, 256
FONTS = PROJECT_ROOT / "assets" / "fonts"
MAX_BLUR, MAX_NOISE, MAX_ROTATION = 1.5, 0.05, 5.0

# `new_fonts` is a second test set. Its texts are as new as those of `test`, and so are its fonts.
SplitName = Literal["train", "val", "test", "new_fonts"]
SPLITS: tuple[SplitName, ...] = ("train", "val", "test", "new_fonts")


class Metadata(BaseModel):
    """How an image was made. A scanner or a camera would report the same kind of facts."""

    font_size: int = 32
    blur_sigma: float = 0.0
    noise_rate: float = 0.0
    rotation_deg: float = 0.0
    has_underline: bool = False
    has_strikethrough: bool = False
    brightness_factor: float = 1.0

    @property
    def quality_score(self) -> float:
        """1 for an undamaged image, 0 for the worst."""
        return 1 - (
            0.4 * self.blur_sigma / MAX_BLUR
            + 0.3 * self.noise_rate / MAX_NOISE
            + 0.3 * abs(self.rotation_deg) / MAX_ROTATION
        )


class Sample(BaseModel):
    image_id: str
    text: str
    language: Language
    font: str
    metadata: Metadata
    split: SplitName


@lru_cache
def font_files(kind: Literal["seen", "unseen"]) -> tuple[Path, ...]:
    return tuple(sorted((FONTS / kind).glob("*.ttf")))


@lru_cache(maxsize=1024)
def load_font(path: Path | None, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if path is not None:
        try:
            return ImageFont.truetype(str(path), size)
        except OSError:
            logger.warning("font_missing_using_the_default", font=str(path))
    return ImageFont.load_default(size)


def fit(image: Image.Image, background: int) -> Image.Image:
    """Scale a line of text to 32 x 256 without distorting it, and fill up on the right."""
    scale = min(HEIGHT / image.height, WIDTH / image.width)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    out = Image.new("L", (WIDTH, HEIGHT), background)
    out.paste(image.resize(size, Image.Resampling.BILINEAR), (0, (HEIGHT - size[1]) // 2))
    return out


def render(text: str, font: Path | None, meta: Metadata, rng: np.random.Generator) -> Image.Image:
    """Draw the text and damage it in the way that `meta` says."""
    face = load_font(font, meta.font_size)
    left, top, right, bottom = face.getbbox(text)
    margin = meta.font_size // 4
    size = (int(right - left) + 2 * margin, int(bottom - top) + 2 * margin)
    paper, ink = int(rng.integers(205, 256)), int(rng.integers(0, 90))
    image = Image.new("L", size, paper)
    draw = ImageDraw.Draw(image)
    draw.text((margin - left, margin - top), text, font=face, fill=ink)
    stroke = max(1, meta.font_size // 16)
    if meta.has_underline:
        y = size[1] - margin + stroke
        draw.line([(margin, y), (size[0] - margin, y)], fill=ink, width=stroke)
    if meta.has_strikethrough:
        y = size[1] // 2
        draw.line([(margin, y), (size[0] - margin, y)], fill=ink, width=stroke)
    if meta.rotation_deg:
        image = image.rotate(meta.rotation_deg, Image.Resampling.BICUBIC, expand=True, fillcolor=paper)
    if meta.blur_sigma:
        image = image.filter(ImageFilter.GaussianBlur(meta.blur_sigma))

    pixels: np.ndarray = np.asarray(image, dtype=np.float32)
    if rng.random() < 0.3:  # paper with a little texture
        pixels = pixels + rng.normal(0, 5, pixels.shape)
    pixels = pixels * meta.brightness_factor
    if meta.noise_rate:
        dots = rng.random(pixels.shape)
        pixels = np.where(dots < meta.noise_rate / 2, 0, np.where(dots > 1 - meta.noise_rate / 2, 255, pixels))
    paper = int(np.clip(paper * meta.brightness_factor, 0, 255))
    return fit(Image.fromarray(pixels.clip(0, 255).astype(np.uint8)), paper)


def random_metadata(rng: np.random.Generator) -> Metadata:
    return Metadata(
        font_size=int(rng.integers(16, 49)),
        blur_sigma=round(float(rng.uniform(0, MAX_BLUR)), 3),
        noise_rate=round(float(rng.uniform(0, MAX_NOISE)), 4),
        rotation_deg=round(float(rng.uniform(-MAX_ROTATION, MAX_ROTATION)), 2),
        has_underline=bool(rng.random() < 0.12),
        has_strikethrough=bool(rng.random() < 0.08),
        brightness_factor=round(float(rng.uniform(0.6, 1.2)), 3),
    )


def _begin(split: SplitName, index: int, seed: int) -> tuple[np.random.Generator, Language, str]:
    rng = np.random.default_rng([seed, SPLITS.index(split), index])
    language = LANGUAGES[int(rng.integers(len(LANGUAGES)))]
    return rng, language, random_text(rng, language, "train" if split == "train" else "held_out")


def training_texts(n: int, seed: int = 0) -> list[str]:
    """The texts of the training images, without drawing them."""
    return [_begin("train", index, seed)[2] for index in range(n)]


def make_sample(split: SplitName, index: int, seed: int = 0) -> tuple[Sample, Image.Image]:
    """The same arguments always give the same image, whatever was made before."""
    rng, language, text = _begin(split, index, seed)
    fonts = font_files("unseen" if split == "new_fonts" else "seen") or (None,)
    font = fonts[int(rng.integers(len(fonts)))]
    meta = random_metadata(rng)
    sample = Sample(
        image_id=f"{split}-{index:05d}",
        text=text,
        language=language,
        font=font.stem if font else "default",
        metadata=meta,
        split=split,
    )
    return sample, render(text, font, meta, rng)


def generate(
    folder: Path, sizes: dict[SplitName, int], seed: int = 0, on_progress: Callable[[int, int], None] = lambda done, total: None
) -> None:
    """Writes `<split>/<id>.png` and one line for each image in `<split>/samples.jsonl`."""
    done, total = 0, sum(sizes.values())
    for split, n in sizes.items():
        place = folder / split
        place.mkdir(parents=True, exist_ok=True)
        # First, so that a run that is stopped halfway does not look complete.
        (place / "samples.jsonl").unlink(missing_ok=True)
        for old in place.glob("*.png"):
            old.unlink()
        lines = []
        for index in range(n):
            sample, image = make_sample(split, index, seed)
            image.save(place / f"{sample.image_id}.png")
            lines.append(sample.model_dump_json())
            done += 1
            if done % 200 == 0 or done == total:
                on_progress(done, total)
        (place / "samples.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("samples_written", folder=str(folder), **sizes)


def read_samples(folder: Path, split: SplitName) -> Iterator[tuple[Sample, Path]]:
    with (folder / split / "samples.jsonl").open(encoding="utf-8") as lines:
        for line in lines:
            sample = Sample.model_validate(json.loads(line))
            yield sample, folder / split / f"{sample.image_id}.png"
