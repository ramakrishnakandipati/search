"""Structured logging + GPU telemetry helpers."""
from __future__ import annotations

import json
import logging
import threading
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from config.settings import get_settings

_lock = threading.Lock()
_loggers: dict[str, logging.Logger] = {}


def get_logger(name: str = "pipeline", logfile: str = "pipeline_execution.log") -> logging.Logger:
    key = f"{name}:{logfile}"
    if key in _loggers:
        return _loggers[key]
    s = get_settings()
    lg = logging.getLogger(key)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    if not lg.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        fh = RotatingFileHandler(s.logs_dir / logfile, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        lg.addHandler(fh)
        lg.addHandler(sh)
    _loggers[key] = lg
    return lg


def vram_mb() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {"allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
                    "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
                    "total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20, 1)}
    except Exception:
        pass
    return {"allocated_mb": 0.0, "reserved_mb": 0.0, "total_mb": 0.0}


def gpu_info() -> dict:
    info = {"cuda_available": False, "device": "cpu", "cuda_version": None,
            "compute_capability": None, **vram_mb()}
    try:
        import torch
        if torch.cuda.is_available():
            info.update(cuda_available=True, device=torch.cuda.get_device_name(0),
                        cuda_version=torch.version.cuda,
                        compute_capability="%d.%d" % torch.cuda.get_device_capability(0))
    except Exception:
        pass
    return info


def append_jsonl(path: Path, record: dict) -> None:
    with _lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def log_event(stage: str, **fields) -> None:
    """Write a structured event to pipeline_events.jsonl (+ human log line)."""
    s = get_settings()
    g = gpu_info()
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage,
           "device": g["device"], "vram_allocated_mb": g["allocated_mb"], **fields}
    append_jsonl(s.logs_dir / "pipeline_events.jsonl", rec)
    get_logger().info("[%s] %s", stage, json.dumps(fields, default=str))


def tail(path: Path, n: int = 100) -> list[str]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return [l.rstrip("\n") for l in f.readlines()[-n:]]
