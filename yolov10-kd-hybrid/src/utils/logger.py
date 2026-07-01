"""
Structured logging to console and file with DDP rank awareness.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


_LOGGERS: dict[str, logging.Logger] = {}


def setup_logger(
    name: str = "yolov10_kd",
    log_file: Optional[Path] = None,
    rank: int = 0,
    verbose: bool = True,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Create or retrieve a configured logger.

    Under distributed training, only rank 0 emits INFO logs to console by default;
    other ranks are restricted to WARNING unless ``verbose`` is forced for all ranks.

    Args:
        name: Logger name.
        log_file: Optional path to append log output.
        rank: DDP process rank.
        verbose: Enable INFO logging on rank 0.
        level: Base logging level for rank 0.

    Returns:
        Configured ``logging.Logger`` instance.
    """
    if name in _LOGGERS:
        return _LOGGERS[name]

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    if logger.handlers:
        _LOGGERS[name] = logger
        return logger

    console_level = level if (rank == 0 and verbose) else logging.WARNING
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(console_level)
    console_handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG if rank == 0 else logging.WARNING)
        file_handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)s | rank=%(rank)s | %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        file_handler.addFilter(_RankFilter(rank))
        logger.addHandler(file_handler)

    _LOGGERS[name] = logger
    return logger


def get_logger(name: str = "yolov10_kd") -> logging.Logger:
    """Return an existing logger or a default console-only logger."""
    if name in _LOGGERS:
        return _LOGGERS[name]
    return setup_logger(name=name)


class _RankFilter(logging.Filter):
    """Inject rank into log records for file formatting."""

    def __init__(self, rank: int) -> None:
        super().__init__()
        self.rank = rank

    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = self.rank  # type: ignore[attr-defined]
        return True
