"""The web API."""

from __future__ import annotations

import base64
import binascii
import io
import json
import unicodedata
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from typing import Annotated, Any, Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from experiments import store
from experiments.store import RunNotFound, RunResult, SplitScores
from experiments.training_job import Busy, JobState, TrainingJob
from src.config import CONFIGS, PROJECT_ROOT, ExperimentConfig, get_settings, load_config
from src.logger import configure_logging
from src.ocr.data.synthetic_generator import (
    MAX_BLUR,
    MAX_NOISE,
    MAX_ROTATION,
    SPLITS,
    Metadata,
    Sample,
    font_files,
    make_sample,
    render,
)
from src.ocr.data.texts import Language
from src.ocr.data.vocab import CharVocab, steps_needed
from src.ocr.inference.predictor import Decoder, Prediction, UnusableImage, open_image, predict
from src.ocr.models.image_encoder import STEPS
from src.ocr.models.multi_input_ocr import MultiInputOCR
from src.ocr.training.metrics import cer, edit_distance

job = TrainingJob()

BENCHMARK = PROJECT_ROOT / "benchmarks" / "results.json"
PRESETS = ("multi_input", "baseline_cnn", "concat", "cross_attention", "film_uncertainty", "multi_task", "film_gradnorm")

RunId = Annotated[str, Field(max_length=200)]


class RunSummary(BaseModel):
    id: str
    created_at: datetime
    config: ExperimentConfig
    pretrained: bool
    epochs: int
    seconds: float
    parameters: int
    training_images: int
    test: SplitScores
    new_fonts: SplitScores
    warning: str | None


class Damage(BaseModel):
    """The metadata of an image, within the limits that the models were trained on."""

    font_size: int = Field(32, ge=16, le=48)
    blur_sigma: float = Field(0, ge=0, le=MAX_BLUR)
    noise_rate: float = Field(0, ge=0, le=MAX_NOISE)
    rotation_deg: float = Field(0, ge=-MAX_ROTATION, le=MAX_ROTATION)
    has_underline: bool = False
    has_strikethrough: bool = False
    brightness_factor: float = Field(1, ge=0.6, le=1.2)

    def metadata(self) -> Metadata:
        return Metadata(**self.model_dump())


class Typed(BaseModel):
    """A line to print."""

    text: str = Field(min_length=1, max_length=40)
    font: str = Field(max_length=80)
    damage: Damage = Damage()
    seed: int = Field(0, ge=0, le=2**31 - 1)


class ReadRequest(BaseModel):
    """Either a line to print, or an image as a data URL."""

    run_id: RunId
    typed: Typed | None = None
    # 7 MB of base64 hold about 5 MB.
    image: str | None = Field(None, max_length=7_000_000)
    # `true` is only possible for a typed line. Nobody knows the metadata of an upload.
    told: Literal["true", "unknown", "wrong"] = "true"
    decoder: Decoder = "greedy"
    width: int = Field(10, ge=1, le=25)


class ReadAnswer(BaseModel):
    # What the model gets: a PNG of 256 x 32, as a data URL.
    image: str
    truth: str | None
    errors: int | None
    cer: float | None
    prediction: Prediction
    warning: str | None


class Drawn(BaseModel):
    """A random line from the generator, in the form in which the web app sends it back."""

    typed: Typed
    language: Language


class Font(BaseModel):
    id: str
    name: str
    bold: bool
    # Whether the training images used it
    seen: bool


class DataRequest(BaseModel):
    train: int = Field(8000, ge=64, le=50_000)
    other: int = Field(1000, ge=32, le=5_000)


class DataState(BaseModel):
    ready: bool
    images: dict[str, int]


@lru_cache(maxsize=12)
def _model(run_id: str) -> tuple[MultiInputOCR, CharVocab]:
    return store.load_model(run_id)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.var / "logs", settings.log_level)
    yield
    job.stop()


app = FastAPI(title="multi-input-ocr", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in get_settings().allowed_origins.split(",")],
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Without "input": a wrong body may be binary, which FastAPI's own handler cannot encode, and an
    # upload of megabytes should not come back in the error.
    errors = [{k: v for k, v in e.items() if k not in ("input", "ctx")} for e in exc.errors()]
    return JSONResponse({"detail": errors}, status_code=422)


@app.exception_handler(RunNotFound)
async def _not_found(request: Request, exc: RunNotFound) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404)


def _data_url(image: Image.Image) -> str:
    out = io.BytesIO()
    image.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def _print(typed: Typed) -> Image.Image:
    files = {f.stem: f for f in (*font_files("seen"), *font_files("unseen"))}
    if typed.font not in files:
        raise HTTPException(422, "There is no such font.")
    if not typed.text.strip():
        raise HTTPException(422, "Type something to print.")
    return render(typed.text, files[typed.font], typed.damage.metadata(), np.random.default_rng(typed.seed))


def _opposite(damage: Damage) -> Metadata:
    """Metadata that is as wrong as it can be."""
    return Metadata(
        font_size=64 - damage.font_size,
        blur_sigma=0.0 if damage.blur_sigma > MAX_BLUR / 2 else MAX_BLUR,
        noise_rate=0.0 if damage.noise_rate > MAX_NOISE / 2 else MAX_NOISE,
        rotation_deg=MAX_ROTATION if damage.rotation_deg <= 0 else -MAX_ROTATION,
        has_underline=not damage.has_underline,
        has_strikethrough=not damage.has_strikethrough,
        brightness_factor=1.8 - damage.brightness_factor,
    )


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "torch": torch.__version__}


@app.get("/api/presets")
def presets() -> list[ExperimentConfig]:
    return [load_config(CONFIGS / f"{name}.yaml") for name in PRESETS]


@app.get("/api/fonts")
def fonts() -> list[Font]:
    return [
        Font(
            id=f.stem,
            name=f.stem.rsplit("-", 1)[0].replace("-", " ").title(),
            bold=f.stem.endswith("bold"),
            seen=kind == "seen",
        )
        for kind in ("seen", "unseen")
        for f in font_files(kind)
    ]


@app.get("/api/sample")
def sample(split: Literal["test", "new_fonts"] = "test", index: Annotated[int, Field(ge=0, le=999_999)] = 0) -> Drawn:
    """The text, the font and the damage of one generated image."""
    found: Sample = make_sample(split, index)[0]
    damage = Damage(**found.metadata.model_dump())
    return Drawn(typed=Typed(text=found.text, font=found.font, damage=damage, seed=index), language=found.language)


@app.post("/api/read")
def read(request: ReadRequest) -> ReadAnswer:
    """Print or open a line and let a model read it."""
    model, vocab = _model(request.run_id)
    metadata: Metadata | None = None
    truth: str | None = None
    warning: str | None = None
    if request.typed is not None:
        # The models write é as one character, so the truth has to do the same.
        truth = unicodedata.normalize("NFC", request.typed.text)
        image = _print(request.typed)
        if request.told == "true":
            metadata = request.typed.damage.metadata()
        elif request.told == "wrong":
            metadata = _opposite(request.typed.damage)
        unknown = sorted({c for c in truth if vocab.encode(c) == [2]})
        if unknown:
            warning = f"The models do not know {' '.join(unknown)} and cannot read it."
        elif steps_needed(vocab.encode(truth)) > STEPS:
            warning = f"This line needs more than the {STEPS} steps there are."
    elif request.image:
        try:
            image = open_image(base64.b64decode(request.image.partition(",")[2], validate=True))
        except binascii.Error:
            raise HTTPException(422, "The image did not arrive in one piece.") from None
        except UnusableImage as exc:
            raise HTTPException(422, str(exc)) from None
    else:
        raise HTTPException(422, "Type a line or choose an image.")
    prediction = predict(model, vocab, image, metadata, request.decoder, request.width)
    return ReadAnswer(
        image=_data_url(image),
        truth=truth,
        errors=None if truth is None else edit_distance(prediction.text, truth),
        cer=None if truth is None else cer(prediction.text, truth),
        prediction=prediction,
        warning=warning,
    )


@app.get("/api/runs")
def runs() -> list[RunSummary]:
    return [
        RunSummary(
            **r.model_dump(include={"id", "created_at", "seconds", "parameters", "training_images", "warning"}),
            config=r.config,
            test=r.test,
            new_fonts=r.new_fonts,
            pretrained=store.is_pretrained(r.id),
            epochs=len(r.epochs),
        )
        for r in store.list_runs()
    ]


@app.get("/api/runs/{run_id}")
def run(run_id: str) -> RunResult:
    return store.load(run_id)


@app.delete("/api/runs/{run_id}", status_code=204)
def delete_run(run_id: str) -> None:
    if store.is_pretrained(run_id):
        raise HTTPException(409, "This run is part of the project and is kept.")
    store.delete(run_id)
    _model.cache_clear()


@app.get("/api/benchmark")
def benchmark() -> Any:
    """What `python main.py benchmark` measured."""
    try:
        return json.loads(BENCHMARK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "There are no measurements. Start them with: python main.py benchmark") from None


@app.get("/api/data")
def data() -> DataState:
    files = {split: get_settings().samples / split / "samples.jsonl" for split in SPLITS}
    counts = {split: f.read_bytes().count(b"\n") if f.exists() else 0 for split, f in files.items()}
    return DataState(ready=all(counts.values()), images=counts)


@app.post("/api/data", status_code=202)
def make_data(request: DataRequest) -> JobState:
    return _start(lambda: job.start_data({s: request.train if s == "train" else request.other for s in SPLITS}))


@app.get("/api/training")
def training() -> JobState:
    return job.state()


@app.post("/api/training", status_code=202)
def start_training(config: ExperimentConfig) -> JobState:
    return _start(lambda: job.start(config))


@app.delete("/api/training")
def stop_training() -> JobState:
    return job.stop()


def _start(begin: Any) -> JobState:
    try:
        return begin()
    except Busy as exc:
        raise HTTPException(409, str(exc)) from None
