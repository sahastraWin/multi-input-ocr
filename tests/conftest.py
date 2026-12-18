"""Tests draw their own small set of images. Nothing comes from the data folder."""

import pytest
import torch

from experiments import experiment_runner, store
from src.config import ExperimentConfig, Settings, get_settings
from src.ocr.data.synthetic_generator import generate
from src.ocr.data.vocab import CharVocab


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "var"))
    monkeypatch.setattr(store, "PRETRAINED", tmp_path / "pretrained")
    get_settings.cache_clear()
    experiment_runner.get_datasets.cache_clear()
    torch.manual_seed(0)
    yield get_settings()
    get_settings.cache_clear()
    experiment_runner.get_datasets.cache_clear()


@pytest.fixture
def vocab():
    return CharVocab()


@pytest.fixture
def config():
    return ExperimentConfig(name="Small one", width=0.125, lstm_layers=1, epochs=2, batch_size=16)


@pytest.fixture
def samples(settings):
    generate(settings.samples, {"train": 64, "val": 20, "test": 20, "new_fonts": 20})
    return settings.samples
