"""Command line for making data, training, reading and comparing."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress
from rich.table import Table

from experiments import store
from experiments.store import RunNotFound, RunResult
from src.config import ExperimentConfig, get_settings, load_config
from src.logger import configure_logging
from src.ocr.data.dataset import DataMissing
from src.ocr.data.synthetic_generator import Metadata, generate
from src.ocr.training.trainer import EpochRecord, TrainingDiverged

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Reads lines of text from images and their metadata.")
console = Console()

RunId = Annotated[Optional[str], typer.Option("--run", help="A run id from `compare`. Without it, the run with the lowest CER.")]


@app.callback()
def _start() -> None:
    settings = get_settings()
    configure_logging(settings.var / "logs", settings.log_level)


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]{escape(message)}[/red]")
    return typer.Exit(1)


def _choose(run_id: str | None) -> RunResult:
    try:
        if run_id:
            return store.load(run_id)
        return min(store.list_runs(), key=lambda r: r.test.true.cer)
    except RunNotFound as exc:
        raise _fail(str(exc)) from None
    except ValueError:
        raise _fail("There are no runs yet. Start with: python main.py train") from None


def _percent(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


@app.command("generate-data")
def generate_data(
    n_train: Annotated[int, typer.Option(min=64)] = 8000,
    n_other: Annotated[int, typer.Option(min=32, help="Images in each of the validation set and the two test sets.")] = 1000,
    seed: Annotated[int, typer.Option(min=0)] = 0,
) -> None:
    """Draw the training, validation and test images."""
    folder = get_settings().samples
    with Progress(console=console) as progress:
        task = progress.add_task("Images")
        sizes = {"train": n_train, "val": n_other, "test": n_other, "new_fonts": n_other}
        generate(folder, sizes, seed, lambda done, total: progress.update(task, completed=done, total=total))  # type: ignore[arg-type]
    console.print(f"Saved in {folder}", soft_wrap=True)


def _print_epoch(e: EpochRecord) -> None:
    losses = "   ".join(f"{name} {v:.3f}" for name, v in zip(("text", "quality", "language"), e.losses, strict=False))
    console.print(f"{e.epoch:>4}   {losses}   val CER {e.val_cer:.2%}   {e.seconds:.0f} s", highlight=False)


@app.command()
def train(
    config: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path("experiments/configs/multi_input.yaml"),
    epochs: Annotated[Optional[int], typer.Option(help="Instead of the number in the config.")] = None,
    width: Annotated[Optional[float], typer.Option(help="1 is the full-size network, 0.25 the one in the README.")] = None,
    seed: Annotated[Optional[int], typer.Option()] = None,
) -> None:
    """Train one model and save it."""
    from experiments.experiment_runner import run_experiment

    changes = {k: v for k, v in {"epochs": epochs, "width": width, "seed": seed}.items() if v is not None}
    try:
        chosen = ExperimentConfig.model_validate({**load_config(config).model_dump(), **changes})
        r = run_experiment(chosen, on_epoch=_print_epoch)
    except (ValueError, TrainingDiverged, DataMissing) as exc:
        raise _fail(str(exc)) from None
    console.print(f"\nCER [bold]{r.test.true.cer:.2%}[/bold], WER [bold]{r.test.true.wer:.2%}[/bold] on the test images")
    if r.warning:
        console.print(f"[yellow]{escape(r.warning)}[/yellow]")
    console.print(f"Epoch {r.best_epoch} of {len(r.epochs)} kept. Saved as {r.id}", soft_wrap=True)


@app.command()
def evaluate(
    checkpoint: Annotated[Path, typer.Option(help="A run id from `compare`, the folder of a run, or its weights.pt.")],
) -> None:
    """Measure a saved model again on the images in the data folder."""
    from experiments.experiment_runner import get_datasets, score

    folder = checkpoint.parent if checkpoint.is_file() else checkpoint
    try:
        model, vocab = store.load_model(folder.name)
        data = get_datasets()
    except (RunNotFound, DataMissing) as exc:
        raise _fail(str(exc)) from None
    table = Table(box=None, pad_edge=False)
    for heading in ("Images", "CER", "WER", "Exact", "CER without metadata", "Quality", "Language"):
        table.add_column(heading, justify="left" if heading == "Images" else "right")
    for split, name in (("test", "Test"), ("new_fonts", "Test, new fonts")):
        s, _ = score(model, data[split], vocab)  # type: ignore[index]
        table.add_row(
            name,
            *(_percent(v) for v in (s.true.cer, s.true.wer, s.true.exact, s.unknown.cer, s.quality_accuracy, s.language_accuracy)),
        )
    console.print(table)


@app.command()
def predict(
    image: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    metadata: Annotated[Optional[str], typer.Option(help='JSON such as {"blur_sigma": 0.5}. Leave it out if unknown.')] = None,
    run: RunId = None,
    decoder: Annotated[str, typer.Option(help="greedy, beam or beam_lm")] = "greedy",
) -> None:
    """Read one line of text from an image file."""
    from src.ocr.inference import predictor

    if decoder not in ("greedy", "beam", "beam_lm"):
        raise _fail("--decoder is greedy, beam or beam_lm.")
    try:
        known = Metadata.model_validate_json(metadata) if metadata else None
        line = predictor.open_image(image.read_bytes())
    except ValidationError as exc:
        raise _fail(f"The metadata cannot be used: {exc.errors()[0]['msg']}") from None
    except predictor.UnusableImage as exc:
        raise _fail(str(exc)) from None
    result = _choose(run)
    model, vocab = store.load_model(result.id)
    found = predictor.predict(model, vocab, line, known, decoder)  # type: ignore[arg-type]
    console.print(f"[bold]{escape(found.text) or '(nothing)'}[/bold]", highlight=False)
    for name, shares in (("Quality", found.quality), ("Language", found.language)):
        if shares:
            best = max(shares, key=lambda k: shares[k])
            console.print(f"{name}: {best} ({shares[best]:.0%})", highlight=False)


@app.command()
def compare() -> None:
    """All saved runs, best reader first."""
    runs = sorted(store.list_runs(), key=lambda r: r.test.true.cer)
    if not runs:
        raise _fail("There are no runs yet. Start with: python main.py train")
    table = Table(box=None, pad_edge=False)
    for heading in ("Run", "CER", "WER", "Exact", "New fonts", "Quality", "Lang."):
        table.add_column(heading, justify="left" if heading == "Run" else "right", no_wrap=heading != "Run", overflow="fold")
    for r in runs:
        t = r.test
        values = (t.true.cer, t.true.wer, t.true.exact, r.new_fonts.true.cer, t.quality_accuracy, t.language_accuracy)
        table.add_row(r.id, *(_percent(v) for v in values))
    console.print(table)


@app.command()
def plots(run: RunId = None, folder: Annotated[Path, typer.Option()] = Path("var/plots")) -> None:
    """Draw the curves of a run and the steps of one line."""
    from src.ocr.visualizer import save_all

    for path in save_all(_choose(run), folder):
        console.print(str(path), soft_wrap=True)


@app.command()
def benchmark(seeds: Annotated[int, typer.Option(min=1)] = 3) -> None:
    """Train and measure everything in the README. Replaces the models that come with the project."""
    from benchmarks.model_benchmark import run as measure

    try:
        measure(console, seeds)
    except DataMissing as exc:
        raise _fail(str(exc)) from None


@app.command()
def serve(host: Annotated[str, typer.Option(help="Address to listen on. The API has no login.")] = "127.0.0.1") -> None:
    """Start the web API."""
    import uvicorn

    uvicorn.run("src.api.app:app", host=host, port=get_settings().api_port)


if __name__ == "__main__":
    app()
