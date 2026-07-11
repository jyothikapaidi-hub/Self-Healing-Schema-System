"""
logger.py – Structured, production-grade logging for the Schema Healing System.

Writes to both the console (INFO+) and a rotating log file.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler

from config import LOG_FILE, LOG_FORMAT, LOG_LEVEL


def _build_logger(name: str = "schema_healer") -> logging.Logger:
    logger = logging.getLogger(name)

    if logger.handlers:          # avoid adding duplicate handlers on re-import
        return logger

    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    # ── File handler (rotating, max 5 MB × 3 backups) ──────────────────────
    fh = RotatingFileHandler(
        LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(LOG_FORMAT))

    # ── Console handler ─────────────────────────────────────────────────────
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(logging.Formatter(LOG_FORMAT))

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger


logger: logging.Logger = _build_logger()