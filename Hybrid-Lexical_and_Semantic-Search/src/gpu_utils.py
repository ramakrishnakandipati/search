"""CUDA device management, FP16 helpers and VRAM telemetry."""
from __future__ import annotations

import contextlib
import gc
import logging
from typing import Any, Iterator

import torch

log = logging.getLogger(__name__)


def get_device(prefer_gpu: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_gpu and torch.cuda.is_available() else "cpu")


def use_fp16(device: torch.device, enabled: bool = True) -> bool:
    return bool(enabled and device.type == "cuda")


def precision_label(device: torch.device, enabled: bool = True) -> str:
    return "FP16" if use_fp16(device, enabled) else "FP32"


def clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextlib.contextmanager
def oom_guard() -> Iterator[None]:
    """Free cached GPU memory when a CUDA OOM escapes the block, then re-raise."""
    try:
        yield
    except torch.cuda.OutOfMemoryError:
        clear_cuda_cache()
        raise


def run_with_oom_retry(fn, batch_size: int, min_batch: int = 1):
    """Call fn(batch_size); on CUDA OOM empty the cache and retry with half the batch."""
    while True:
        try:
            return fn(batch_size)
        except torch.cuda.OutOfMemoryError:
            clear_cuda_cache()
            if batch_size <= min_batch:
                raise
            batch_size = max(min_batch, batch_size // 2)
            log.warning("CUDA OOM; retrying with batch_size=%d", batch_size)


def faiss_gpu_available() -> bool:
    try:
        import faiss  # noqa: WPS433
        return hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0
    except Exception:  # pragma: no cover
        return False


def gpu_info(fp16: bool = True) -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    info: dict[str, Any] = {
        "cuda_available": cuda,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "device": "cuda" if cuda else "cpu",
        "precision": precision_label(get_device(), fp16),
        "faiss_gpu": faiss_gpu_available(),
    }
    if cuda:
        idx = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update(
            device_name=props.name,
            compute_capability=f"{props.major}.{props.minor}",
            vram_total_mb=round(props.total_memory / 2**20, 1),
            vram_allocated_mb=round(torch.cuda.memory_allocated(idx) / 2**20, 1),
            vram_reserved_mb=round(torch.cuda.memory_reserved(idx) / 2**20, 1),
            vram_max_allocated_mb=round(torch.cuda.max_memory_allocated(idx) / 2**20, 1),
        )
    else:
        info.update(device_name="CPU", vram_total_mb=0, vram_allocated_mb=0, vram_reserved_mb=0)
    return info
