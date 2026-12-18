"""Shared encoder base: batching, autocast, L2-norm, disk caching."""
from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Sequence, Union
import numpy as np
import torch
from PIL import Image
from config.settings import get_settings
from src.utils.logger import get_logger

log = get_logger("encoder")
ImgLike = Union[str, Path, Image.Image]


def l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)


def load_image(x: ImgLike) -> Image.Image:
    return x.convert("RGB") if isinstance(x, Image.Image) else Image.open(x).convert("RGB")


class BaseEncoder:
    name = "base"
    dim = 0

    def __init__(self):
        self.s = get_settings()
        self.device, self.dtype = self.s.device, self.s.amp_dtype
        self._cast = lambda: torch.autocast(device_type=self.device, dtype=self.dtype, enabled=self.device == "cuda")

    # subclasses implement raw batch encoders returning torch tensors
    def _img_batch(self, imgs: list[Image.Image]) -> torch.Tensor: raise NotImplementedError
    def _txt_batch(self, texts: list[str]) -> torch.Tensor: raise NotImplementedError

    @torch.inference_mode()
    def encode_images(self, items: Sequence[ImgLike], cache_key: str | None = None) -> np.ndarray:
        items = list(items)
        cp = self._cache_path(items, cache_key) if cache_key or all(not isinstance(i, Image.Image) for i in items) else None
        if cp is not None and cp.exists():
            return np.load(cp)
        out = []
        bs = self.s.batch_size
        for i in range(0, len(items), bs):
            imgs = [load_image(x) for x in items[i:i + bs]]
            with self._cast():
                f = self._img_batch(imgs)
            out.append(f.float().cpu().numpy())
        arr = l2norm(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)
        if cp is not None:
            np.save(cp, arr)
        return arr

    @torch.inference_mode()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        texts, out = list(texts), []
        for i in range(0, len(texts), 128):
            with self._cast():
                f = self._txt_batch(texts[i:i + 128])
            out.append(f.float().cpu().numpy())
        return l2norm(np.concatenate(out)) if out else np.zeros((0, self.dim), np.float32)

    def _cache_path(self, items, key) -> Path | None:
        if any(isinstance(i, Image.Image) for i in items):
            return None
        h = hashlib.md5(self.name.encode())
        for p in items:
            p = Path(p)
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode())
        return self.s.cache_dir / f"emb_{self.name}_{key or 'imgs'}_{h.hexdigest()[:16]}.npy"
