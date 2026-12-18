"""Trains and measures everything that the README and the web app show.

1. Every config with several seeds. Seed 0 comes with the project.
2. One model whose extra heads can see the metadata, to show what that gives away.
3. The decoders, on one model. Their two settings are chosen on the validation images.

Finished runs are kept in `var/benchmark`, so that it can be interrupted and continued.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from rich.console import Console

from experiments import store
from experiments.experiment_runner import Datasets, get_datasets, run_experiment
from experiments.store import RunResult
from src.config import CONFIGS, PROJECT_ROOT, get_settings, load_config
from src.ocr.data.vocab import CharVocab
from src.ocr.inference.ctc_decoder import beam_search, greedy_decode
from src.ocr.inference.predictor import get_language_model
from src.ocr.training.evaluator import all_log_probs
from src.ocr.training.metrics import ReadingScore

RESULTS = PROJECT_ROOT / "benchmarks" / "results.json"
NAMES = (
    "baseline_cnn",
    "image_multi_task",
    "concat",
    "multi_input",
    "cross_attention",
    "film_uncertainty",
    "multi_task",
    "film_gradnorm",
)
DECODED = "multi_input"
WIDTHS = (1, 5, 10, 25)
LM_WEIGHTS, BONUSES = (0.2, 0.4, 0.6, 0.8), (0.0, 0.5, 1.0, 1.5)
TUNED_ON = 300


def _spread(values: list[float]) -> dict[str, float]:
    return {"mean": statistics.mean(values), "std": statistics.stdev(values) if len(values) > 1 else 0.0}


def _numbers(r: RunResult) -> dict[str, float]:
    found: dict[str, float] = {"seconds": r.seconds}
    for split, scores in (("test", r.test), ("new_fonts", r.new_fonts)):
        for told in ("true", "unknown", "swapped"):
            reading = getattr(scores, told)
            found |= {f"{split}_{told}_{metric}": getattr(reading, metric) for metric in ("cer", "wer", "exact")}
        if scores.quality_accuracy is not None and scores.language_accuracy is not None:
            found |= {f"{split}_quality": scores.quality_accuracy, f"{split}_language": scores.language_accuracy}
    for task, weight in zip(("text", "quality", "language"), r.epochs[-1].weights, strict=False):
        found[f"weight_{task}"] = weight
    return found


def measure_decoders(run_id: str, data: Datasets, console: Console) -> dict[str, Any]:
    model, vocab = store.load_model(run_id)
    language_model = get_language_model()

    def read(log_probs: torch.Tensor, decode: Callable[[torch.Tensor], str], truths: list[str]) -> dict[str, float]:
        began = time.perf_counter()
        texts = [decode(p) for p in log_probs]
        each = (time.perf_counter() - began) / len(texts) * 1000
        return {**asdict(ReadingScore.of(texts, truths)), "milliseconds": each}

    def beam(width: int, weight: float | None = None, bonus: float = 0.0) -> Callable[[torch.Tensor], str]:
        lm = None if weight is None else language_model
        return lambda p: beam_search(p, vocab, width, lm, weight or 0.0, bonus)[0][0]

    val = all_log_probs(model, data["val"])[:TUNED_ON]
    val_texts = [s.text for s in data["val"].samples[:TUNED_ON]]
    tuned = [
        {"weight": w, "bonus": b, "cer": read(val, beam(10, w, b), val_texts)["cer"]} for w in LM_WEIGHTS for b in BONUSES
    ]
    best = min(tuned, key=lambda t: t["cer"])
    console.print(f"language model: {best}", highlight=False)

    rows = []
    for split in ("test", "new_fonts"):
        chosen = data[split]
        log_probs, truths = all_log_probs(model, chosen), [s.text for s in chosen.samples]
        rows.append({"split": split, "decoder": "greedy", "width": 1, **read(log_probs, lambda p: greedy_decode(p, vocab), truths)})
        rows += [{"split": split, "decoder": "beam", "width": w, **read(log_probs, beam(w), truths)} for w in WIDTHS]
        with_lm = read(log_probs, beam(10, best["weight"], best["bonus"]), truths)
        rows.append({"split": split, "decoder": "beam_lm", "width": 10, **with_lm})
    for row in rows:
        console.print(str(row), highlight=False, soft_wrap=True)
    return {"run": run_id, "tuned": tuned, "best": best, "rows": rows}


def run(console: Console, seeds: int = 3, root: Path = store.PRETRAINED) -> dict[str, Any]:
    data = get_datasets()
    cache = get_settings().var / "benchmark"

    def train(name: str, seed: int, **changes: Any) -> RunResult:
        place = cache / f"{name}-{seed}{'-'.join(['', *changes])}"
        finished = list(place.glob("*/result.json"))
        config = load_config(CONFIGS / f"{name}.yaml").model_copy(update={"seed": seed, **changes})
        if finished:
            r = RunResult.model_validate_json(finished[0].read_text(encoding="utf-8"))
        else:
            r = run_experiment(config, root=place)
        console.print(
            f"{config.name} seed {seed}: CER {r.test.true.cer:.4f}, told nothing {r.test.unknown.cer:.4f}, "
            f"told wrong {r.test.swapped.cer:.4f}, new fonts {r.new_fonts.true.cer:.4f}, quality {r.test.quality_accuracy}, "
            f"language {r.test.language_accuracy}, {r.seconds:.0f} s",
            highlight=False,
            soft_wrap=True,
        )
        return r

    rows, shipped = [], {}
    for name in NAMES:
        # One seed is enough to see that GradNorm does not work here.
        runs = [train(name, seed) for seed in range(1 if name == "film_gradnorm" else seeds)]
        shipped[name] = runs[0].id
        measured = [_numbers(r) for r in runs]
        rows.append(
            {
                "config": name,
                "name": runs[0].config.name,
                "fusion": runs[0].config.fusion,
                "loss": runs[0].config.loss,
                "run": runs[0].id,
                "seeds": len(runs),
                "parameters": runs[0].parameters,
                **{key: _spread([m[key] for m in measured]) for key in measured[0]},
            }
        )
    leak = train("multi_input", 0, heads_see_metadata=True)

    shutil.rmtree(root, ignore_errors=True)
    for name, run_id in shipped.items():
        shutil.copytree(cache / f"{name}-0" / run_id, root / run_id)
    result = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} threads, no GPU",
        "torch": torch.__version__,
        "images": {split: len(d) for split, d in data.items()},
        "characters": CharVocab().size,
        "configs": rows,
        "heads_see_metadata": _numbers(leak),
        "decoding": measure_decoders(shipped[DECODED], data, console),
    }
    RESULTS.write_text(json.dumps(result, indent=2), encoding="utf-8")
    console.print("benchmark done")
    return result
