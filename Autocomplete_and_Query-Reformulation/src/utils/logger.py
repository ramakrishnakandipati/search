"""Structured logging: human-readable console + JSON lines in outputs/logs/."""
from __future__ import annotations

import json
import logging
import sys
import time

from src.config import out_path


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
             "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        extra = getattr(record, "extra_fields", None)
        if extra:
            d.update(extra)
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, ensure_ascii=False)


def get_logger(name: str = "app", logfile: str = "pipeline.log") -> logging.Logger:
    logger = logging.getLogger(name)
    if getattr(logger, "_configured_" + logfile, False):
        return logger
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(sh)
    fh = logging.FileHandler(out_path("logs", logfile), encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    logger.addHandler(fh)
    setattr(logger, "_configured_" + logfile, True)
    return logger
