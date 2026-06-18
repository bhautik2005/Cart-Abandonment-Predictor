"""
logger.py
---------
Centralized logging configuration for the Cart Abandonment Predictor project.

Every module in the pipeline calls `get_logger(__name__)` so that all
execution details, DataFrame shapes, warnings, and errors are written to a
single rotating log file (logs/system.log) AND streamed to the console for
real-time visibility during development and demos.

Usage
-----
    from src.logger import get_logger
    logger = get_logger(__name__)
    logger.info("Loaded data with shape %s", df.shape)
"""

import logging
import os
from logging.handlers import RotatingFileHandler

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "system.log")
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# Cache so repeated calls to get_logger() for the same name don't attach
# duplicate handlers (which would duplicate every log line).
_CONFIGURED_LOGGERS = {}


def _ensure_log_directory() -> None:
    """Create the logs/ directory if it does not already exist."""
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
    except OSError as exc:
        # Worst case: logging still works via console, just not to file.
        print(f"[logger] WARNING: could not create '{LOG_DIR}' directory: {exc}")


def get_logger(name: str = "cart_abandonment") -> logging.Logger:
    """
    Return a fully configured logger for a given module.

    Parameters
    ----------
    name : str
        Name of the logger. Pass `__name__` from the calling module so log
        lines clearly show their origin (e.g. src.features, src.train).

    Returns
    -------
    logging.Logger
        Logger writing DEBUG+ to logs/system.log and INFO+ to the console.
    """
    if name in _CONFIGURED_LOGGERS:
        return _CONFIGURED_LOGGERS[name]

    _ensure_log_directory()

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False  # prevent duplicate lines via the root logger

    if not logger.handlers:
        formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

        # File handler: detailed, rotates at 10MB, keeps 5 backups.
        try:
            file_handler = RotatingFileHandler(
                LOG_FILE, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError as exc:
            print(f"[logger] WARNING: could not attach file handler: {exc}")

        # Console handler: less noisy, INFO and above.
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    _CONFIGURED_LOGGERS[name] = logger
    return logger


def log_dataframe_shape(logger: logging.Logger, df, label: str) -> None:
    """
    Convenience helper to consistently log a DataFrame's shape and memory
    footprint at each transformation step of the pipeline.

    Parameters
    ----------
    logger : logging.Logger
        Logger instance to write to.
    df : pandas.DataFrame
        The DataFrame whose shape/memory should be logged.
    label : str
        A short description of the pipeline stage (e.g. "after dedup").
    """
    try:
        mem_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
        logger.info(
            "[%s] rows=%s | cols=%s | memory=%.2f MB",
            label, df.shape[0], df.shape[1], mem_mb,
        )
    except Exception as exc:  # noqa: BLE001 - logging helper must never crash the pipeline
        logger.warning("Could not compute shape/memory for '%s': %s", label, exc)