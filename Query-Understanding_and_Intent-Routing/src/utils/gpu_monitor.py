"""CUDA device detection, AMP dtype helper and pynvml telemetry."""
from __future__ import annotations

from typing import Any

import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype() -> torch.dtype:
    """bf16 when the GPU supports it (Ampere+), otherwise fp16."""
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def use_grad_scaler() -> bool:
    return torch.cuda.is_available() and amp_dtype() == torch.float16


def gpu_stats() -> dict[str, Any]:
    """Live GPU telemetry; never raises (returns available=False without NVML/GPU)."""
    info: dict[str, Any] = {"cuda_available": torch.cuda.is_available(), "available": False}
    if not torch.cuda.is_available():
        return info
    info["device_name"] = torch.cuda.get_device_name(0)
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        util = pynvml.nvmlDeviceGetUtilizationRates(h)
        info.update(
            available=True,
            vram_used_mb=round(mem.used / 2**20, 1),
            vram_total_mb=round(mem.total / 2**20, 1),
            vram_pct=round(100 * mem.used / mem.total, 1),
            gpu_util_pct=int(util.gpu),
            mem_util_pct=int(util.memory),
            temperature_c=int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)),
        )
        try:
            info["power_w"] = round(pynvml.nvmlDeviceGetPowerUsage(h) / 1000, 1)
        except Exception:
            pass
    except Exception as e:  # NVML missing: fall back to torch numbers
        free, total = torch.cuda.mem_get_info()
        info.update(
            available=True,
            vram_used_mb=round((total - free) / 2**20, 1),
            vram_total_mb=round(total / 2**20, 1),
            vram_pct=round(100 * (total - free) / total, 1),
            note=f"pynvml unavailable: {e}",
        )
    return info
