"""Structured logging: human console output + JSON lines to outputs/logs/."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

from .config import ROOT


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, logfile: str = "pipeline.log") -> logging.Logger:
    """Return a logger writing to console and ``outputs/logs/<logfile>`` (idempotent)."""
    logger = logging.getLogger(name)
    if getattr(logger, "_ltr_configured", False):
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
    logger.addHandler(console)
    log_dir = ROOT / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(log_dir / logfile, encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    logger.addHandler(fh)
    logger._ltr_configured = True  # type: ignore[attr-defined]
    return logger
