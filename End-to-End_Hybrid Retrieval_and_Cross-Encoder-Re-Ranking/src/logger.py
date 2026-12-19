"""Structured JSON logging to console + outputs/logs/."""
import json, logging, sys
from logging.handlers import RotatingFileHandler


class JsonFmt(logging.Formatter):
    def format(self, r):
        d = {"ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S"), "level": r.levelname, "logger": r.name, "msg": r.getMessage()}
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d)


def get_logger(name: str = "pipeline", logfile: str = "pipeline.log", outputs=None) -> logging.Logger:
    lg = logging.getLogger(name)
    if lg.handlers:
        return lg
    from .config import Paths
    lg.setLevel(logging.INFO); lg.propagate = False
    fh = RotatingFileHandler(Paths(outputs).logs / logfile, maxBytes=2_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(JsonFmt())
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
    lg.addHandler(fh); lg.addHandler(ch)
    return lg
