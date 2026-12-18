"""CUDA device detection, AMP helpers, VRAM and latency profiling."""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass

import torch


def get_device(prefer: str = "cuda") -> torch.device:
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def amp_dtype(name: str = "bfloat16") -> torch.dtype:
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[name]
    if dt == torch.bfloat16 and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
        return torch.float16
    return dt


def amp_context(device: torch.device, dtype: torch.dtype):
    if device.type != "cuda" or dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def sync(device: torch.device | None = None) -> None:
    if torch.cuda.is_available() and (device is None or device.type == "cuda"):
        torch.cuda.synchronize()


def cuda_info() -> dict:
    if not torch.cuda.is_available():
        return {"cuda_available": False, "torch": torch.__version__}
    p = torch.cuda.get_device_properties(0)
    return {"cuda_available": True, "torch": torch.__version__, "cuda_version": torch.version.cuda,
            "device": p.name, "total_vram_gb": round(p.total_memory / 1e9, 2),
            "allocated_vram_mb": round(torch.cuda.memory_allocated() / 1e6, 1),
            "bf16_supported": torch.cuda.is_bf16_supported()}


@dataclass
class Timer:
    """Latency timer that synchronizes CUDA so GPU work is measured exactly."""
    device: torch.device | None = None
    ms: float = 0.0

    def __enter__(self):
        sync(self.device)
        self._t = time.perf_counter()
        return self

    def __exit__(self, *a):
        sync(self.device)
        self.ms = (time.perf_counter() - self._t) * 1000.0
