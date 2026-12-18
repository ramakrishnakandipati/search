"""GPU bi-encoder (BGE-large) with asymmetric query prefixing and mixed precision."""
from __future__ import annotations

import threading
import time

import numpy as np

from config.settings import get_settings
from src.logging_utils import get_logger, vram_mb

log = get_logger("embeddings")


def setup_cuda() -> None:
    import torch
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def pick_dtype():
    import torch
    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def resolve_model_path(prefer_finetuned: bool | None = None) -> str:
    s = get_settings()
    use_ft = s.use_finetuned if prefer_finetuned is None else prefer_finetuned
    has_weights = any((s.finetuned_dir / f).exists() for f in ("model.safetensors", "pytorch_model.bin"))
    if use_ft and (s.finetuned_dir / "config.json").exists() and has_weights:
        return str(s.finetuned_dir)
    return s.embed_model_name


class BGEEncoder:
    def __init__(self, model_path: str | None = None, max_seq_length: int = 256):
        import torch
        from sentence_transformers import SentenceTransformer
        self.s = get_settings()
        setup_cuda()
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = pick_dtype()
        self.model_path = model_path or resolve_model_path()
        t0 = time.time()
        self.model = SentenceTransformer(self.model_path, device=self.device)
        self.model.max_seq_length = max_seq_length
        if self.device == "cuda":
            self.model = self.model.to(dtype=self.dtype)
        self.model.eval()
        self.dim = self.model.get_sentence_embedding_dimension()
        self.prefix = self.s.query_prefix
        self._lock = threading.Lock()
        log.info("Loaded %s on %s dtype=%s dim=%d in %.1fs vram=%s", self.model_path, self.device,
                 str(self.dtype).replace("torch.", ""), self.dim, time.time() - t0, vram_mb())

    def _encode(self, texts: list[str], batch_size: int | None = None, progress: bool = False) -> np.ndarray:
        with self._lock, self.torch.inference_mode():
            emb = self.model.encode(texts, batch_size=batch_size or self.s.encode_batch_size,
                                    normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=progress)
        return np.ascontiguousarray(emb, dtype=np.float32)

    def encode_queries(self, queries: list[str] | str, batch_size: int | None = None) -> np.ndarray:
        """Queries get the BGE retrieval instruction prefix (asymmetric search)."""
        if isinstance(queries, str):
            queries = [queries]
        return self._encode([self.prefix + q for q in queries], batch_size)

    def encode_documents(self, docs: list[str], batch_size: int | None = None, progress: bool = False) -> np.ndarray:
        """Catalog documents are encoded with NO prefix."""
        out = self._encode(list(docs), batch_size, progress)
        self.cleanup()
        return out

    def cleanup(self) -> None:
        if self.device == "cuda":
            self.torch.cuda.empty_cache()

    def info(self) -> dict:
        return {"model_path": self.model_path, "device": self.device,
                "dtype": str(self.dtype).replace("torch.", ""), "dim": self.dim, **vram_mb()}
