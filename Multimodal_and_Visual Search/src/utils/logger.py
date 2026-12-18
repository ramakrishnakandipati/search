"""Structured JSON file logging + console logging into outputs/logs/."""
from __future__ import annotations
import json, logging, sys, time
from config.settings import get_settings


class _JsonFmt(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(r.created)), "level": r.levelname,
             "logger": r.name, "msg": r.getMessage()}
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d)


def get_logger(name: str, logfile: str = "pipeline.log") -> logging.Logger:
    lg = logging.getLogger(name)
    if getattr(lg, "_vs_init", False):
        return lg
    lg.setLevel(logging.INFO)
    lg.propagate = False
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%H:%M:%S"))
    lg.addHandler(ch)
    fh = logging.FileHandler(get_settings().logs_dir / logfile, encoding="utf-8")
    fh.setFormatter(_JsonFmt())
    lg.addHandler(fh)
    lg._vs_init = True  # type: ignore[attr-defined]
    return lg
