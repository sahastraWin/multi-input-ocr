"""JSON log lines in var/logs/ocr.log."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

import structlog


def configure_logging(folder: Path, level: str = "INFO") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger("ocr")
    for handler in root.handlers[:]:
        root.removeHandler(handler)
        handler.close()
    root.addHandler(RotatingFileHandler(folder / "ocr.log", maxBytes=2_000_000, backupCount=2, encoding="utf-8"))
    root.setLevel(level)
    root.propagate = False
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
    )


def get_logger(name: str) -> Any:
    return structlog.get_logger(f"ocr.{name}")
