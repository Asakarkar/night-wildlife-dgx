"""Centralized logging setup for console and file outputs."""

from __future__ import annotations

import logging
from pathlib import Path


def setup_logging(
    log_dir: str | Path,
    level: str = "INFO",
    log_filename: str = "night_wildlife_gan.log",
    logger_name: str = "night_wildlife_gan",
) -> logging.Logger:
    """Configure and return a logger writing to both stdout and a UTF-8 log file."""
    resolved_log_dir = Path(log_dir)
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    log_file = resolved_log_dir / log_filename

    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    logger = logging.getLogger(logger_name)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Avoid duplicate handlers when setup_logging is called multiple times.
    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger
