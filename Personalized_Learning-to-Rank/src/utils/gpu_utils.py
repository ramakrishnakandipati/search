"""CUDA detection, VRAM logging, AMP helpers and LightGBM GPU probing."""
from __future__ import annotations

import contextlib
from typing import Any

import numpy as np
import torch

from .logger import get_logger

log = get_logger("gpu")


def cuda_available() -> bool:
    """True if a CUDA device is usable by PyTorch."""
    return torch.cuda.is_available()


def get_device(use_cuda: bool = True) -> torch.device:
    """Return the torch device, falling back to CPU when CUDA is absent or disabled."""
    return torch.device("cuda" if use_cuda and cuda_available() else "cpu")


def gpu_info() -> dict[str, Any]:
    """Describe the active GPU (name, compute capability, VRAM, CUDA version)."""
    if not cuda_available():
        return {"cuda": False, "device": "cpu"}
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {
        "cuda": True,
        "device": "cuda:0",
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "vram_total_gb": round(total / 1024**3, 2),
        "vram_free_gb": round(free / 1024**3, 2),
        "vram_allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }


def log_gpu(tag: str = "") -> dict[str, Any]:
    """Log GPU info/VRAM usage with an optional tag and return it."""
    info = gpu_info()
    if info["cuda"]:
        log.info(f"[{tag}] GPU {info['name']} cc={info['compute_capability']} "
                 f"VRAM {info['vram_free_gb']}/{info['vram_total_gb']} GB free, "
                 f"torch-alloc {info['vram_allocated_mb']} MB")
    else:
        log.warning(f"[{tag}] CUDA not available - running on CPU")
    return info


def amp_autocast(enabled: bool = True):
    """Context manager for fp16 autocast on CUDA; no-op on CPU."""
    if enabled and cuda_available():
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def make_grad_scaler(enabled: bool = True):
    """Return a GradScaler that is disabled when AMP/CUDA is unavailable."""
    return torch.amp.GradScaler("cuda", enabled=enabled and cuda_available())


_LGBM_DEVICE: str | None = None


def lightgbm_device(try_gpu: bool = True) -> str:
    """Probe LightGBM GPU (OpenCL) with a tiny fit; return ``"gpu"`` or ``"cpu"`` (cached)."""
    global _LGBM_DEVICE
    if _LGBM_DEVICE is not None:
        return _LGBM_DEVICE
    if not try_gpu:
        _LGBM_DEVICE = "cpu"
        return _LGBM_DEVICE
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 5))
    y = rng.integers(0, 3, 200)
    try:
        lgb.LGBMRanker(n_estimators=2, device="gpu", verbose=-1).fit(X, y, group=[100, 100])
        _LGBM_DEVICE = "gpu"
        log.info("LightGBM GPU (OpenCL) available -> device=gpu")
    except Exception as exc:  # LightGBMError when OpenCL / GPU build missing
        _LGBM_DEVICE = "cpu"
        log.warning(f"LightGBM GPU unavailable ({str(exc).splitlines()[0][:90]}) -> falling back to multi-core CPU")
    return _LGBM_DEVICE
