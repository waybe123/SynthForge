"""Configurable logging setup for SynthForge."""

import logging
import sys


def get_logger(name: str = "synthforge", level: int | str | None = None) -> logging.Logger:
    """Return a configured logger without external telemetry or network handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    if level is not None:
        logger.setLevel(level)
    elif logger.level == logging.NOTSET:
        logger.setLevel(logging.INFO)
    return logger


def configure_logging(level: int | str = "INFO") -> None:
    """Set global SynthForge logger level."""
    numeric_level = (
        getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else level
    )
    get_logger("synthforge", level=numeric_level)
