"""Settings from the environment, and the description of an experiment."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = PROJECT_ROOT / "experiments" / "configs"

FusionStrategy = Literal["none", "concat", "film", "cross_attention"]
LossStrategy = Literal["ctc_only", "fixed", "uncertainty", "gradnorm"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore")

    data_dir: Path = Path("var")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    api_port: int = Field(8060, ge=1, le=65535)
    allowed_origins: str = "http://localhost:3060"

    @property
    def var(self) -> Path:
        folder = self.data_dir.expanduser()
        return folder if folder.is_absolute() else PROJECT_ROOT / folder

    @property
    def samples(self) -> Path:
        return self.var / "samples"

    @property
    def runs(self) -> Path:
        return self.var / "runs"


@lru_cache
def get_settings() -> Settings:
    return Settings()


class ExperimentConfig(BaseModel):
    """Everything that decides how a run turns out."""

    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40, pattern=r"^[\w .+-]+$")]
    # `none` reads the image alone and has no metadata encoder.
    fusion: FusionStrategy = "film"
    # `ctc_only` trains reading alone, without the two extra heads.
    loss: LossStrategy = "fixed"
    # 1.0 gives the layers their full size: up to 512 channels and 512 features.
    width: float = Field(0.25, ge=0.125, le=1)
    lstm_layers: int = Field(2, ge=1, le=4)
    dropout: float = Field(0.1, ge=0, lt=1)
    # How often the metadata of a training image is hidden, so that the model can do without it.
    metadata_dropout: float = Field(0.25, ge=0, lt=1)
    # Lets the quality and language heads see the metadata. That gives the answer away: see the README.
    heads_see_metadata: bool = False
    quality_weight: float = Field(0.3, ge=0, le=10)
    language_weight: float = Field(0.2, ge=0, le=10)
    learning_rate: float = Field(0.002, gt=0, le=1)
    weight_decay: float = Field(0.01, ge=0, le=1)
    batch_size: int = Field(32, ge=2, le=512)
    epochs: int = Field(25, ge=1, le=200)
    clip_norm: float = Field(5.0, gt=0)
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @model_validator(mode="after")
    def _metadata_is_there(self) -> ExperimentConfig:
        if self.heads_see_metadata and self.fusion == "none":
            raise ValueError("heads_see_metadata needs a fusion strategy.")
        return self


def load_config(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
