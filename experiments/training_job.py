"""Trains models and makes data in the background, one at a time, for the web app."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from experiments.experiment_runner import Cancelled, get_datasets, run_experiment
from src.config import ExperimentConfig, get_settings
from src.logger import get_logger
from src.ocr.data.dataset import DataMissing
from src.ocr.data.synthetic_generator import SPLITS, SplitName, generate
from src.ocr.training.trainer import EpochRecord, TrainingDiverged

logger = get_logger(__name__)


class Busy(Exception):
    """A run is already going on."""


class JobState(BaseModel):
    status: Literal["idle", "running", "done", "failed"] = "idle"
    stage: str = ""
    config: ExperimentConfig | None = None
    epochs: list[EpochRecord] = []
    run_id: str | None = None
    problem: str | None = None
    stopping: bool = False
    # How many images are ready, while data is being made.
    images_done: int = 0
    images_total: int = 0


class TrainingJob:
    """Training uses every core, so a second run would only slow both down."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state = JobState()
        self._thread: threading.Thread | None = None

    def state(self) -> JobState:
        with self._lock:
            return self._state.model_copy(deep=True)

    def _update(self, **changes: object) -> None:
        with self._lock:
            self._state = self._state.model_copy(update=changes)

    def start(self, config: ExperimentConfig) -> JobState:
        return self._begin(JobState(status="running", stage="loading", config=config), self._train, config)

    def start_data(self, sizes: dict[SplitName, int]) -> JobState:
        state = JobState(status="running", stage="data", images_total=sum(sizes.values()))
        return self._begin(state, self._generate, sizes)

    def _begin(self, state: JobState, work: Callable[..., None], given: object) -> JobState:
        with self._lock:
            if self._state.status == "running":
                raise Busy("Something is already running. Wait for it or stop it first.")
            self._stop.clear()
            self._state = state
        self._thread = threading.Thread(target=self._guard, args=(work, given), daemon=True)
        self._thread.start()
        return self.state()

    def stop(self) -> JobState:
        """Ends after the current step. Epochs that were finished are kept as a result."""
        if self.state().status == "running":
            self._stop.set()
            self._update(stopping=True)
        return self.state()

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _add(self, record: EpochRecord) -> None:
        with self._lock:
            self._state = self._state.model_copy(update={"epochs": [*self._state.epochs, record]})

    def _train(self, config: ExperimentConfig) -> None:
        result = run_experiment(config, self._add, self._stop.is_set, lambda stage: self._update(stage=stage))
        self._update(status="done", run_id=result.id, stopping=False)

    def _generate(self, sizes: dict[SplitName, int]) -> None:
        def progress(done: int, total: int) -> None:
            self._update(images_done=done)
            if self._stop.is_set():
                raise Cancelled

        try:
            generate(get_settings().samples, {s: sizes[s] for s in SPLITS}, on_progress=progress)
        finally:
            get_datasets.cache_clear()
        self._update(status="done", stopping=False)

    def _guard(self, work: Callable[..., None], given: object) -> None:
        try:
            work(given)
        except Cancelled:
            self._update(status="idle", config=None, stopping=False)
        except (TrainingDiverged, DataMissing) as exc:
            self._update(status="failed", problem=str(exc), stopping=False)
        except Exception:  # noqa: BLE001 - a thread has nobody else to report to
            logger.exception("job_failed")
            self._update(status="failed", problem="It failed. The reason is in var/logs/ocr.log.", stopping=False)
