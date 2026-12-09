"""Centralized logging configuration for FinSight."""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import BASE_DIR, get_settings

_ROOT_LOGGER_NAME = "finsight"
_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(
    level: str | None = None,
    log_to_file: bool = True,
    log_dir: Path | None = None,
) -> logging.Logger:
    """Configure the shared FinSight application logger once.

    Attaches a stdout stream handler and an optional rotating file handler
    to the parent ``finsight`` logger. Subsequent calls avoid adding duplicate
    handlers while still allowing log-level updates.
    """
    settings = get_settings()
    resolved_level_name = (level or settings.log_level).strip().upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    parent_logger = logging.getLogger(_ROOT_LOGGER_NAME)
    parent_logger.setLevel(resolved_level)
    parent_logger.propagate = False

    if parent_logger.handlers:
        for handler in parent_logger.handlers:
            handler.setLevel(resolved_level)
        return parent_logger

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(resolved_level)
    console_handler.setFormatter(formatter)
    parent_logger.addHandler(console_handler)

    if log_to_file:
        target_dir = log_dir or (BASE_DIR / "logs")
        target_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            filename=target_dir / "finsight.log",
            maxBytes=5 * 1024 * 1024,  # 5 MB per log file
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        parent_logger.addHandler(file_handler)

    return parent_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the configured ``finsight`` namespace."""
    setup_logging()
    normalized_name = (
        name
        if name == _ROOT_LOGGER_NAME or name.startswith(f"{_ROOT_LOGGER_NAME}.")
        else f"{_ROOT_LOGGER_NAME}.{name}"
    )
    return logging.getLogger(normalized_name)
