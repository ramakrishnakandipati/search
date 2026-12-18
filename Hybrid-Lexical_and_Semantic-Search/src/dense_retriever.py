"""Dense bi-encoder (BGE, CUDA FP16) + FAISS index manager (FlatIP / HNSW, GPU with CPU fallback)."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .config import FaissConfig, ModelConfig
from .gpu_utils import faiss_gpu_available, get_device, run_with_oom_retry, use_fp16

log = logging.getLogger(__name__)

Hit = tuple[int, float]


class BGEEncoder:
    """BAAI/bge-large-en-v1.5: CLS pooling, L2 normalisation, query instruction prefix."""

    def __init__(self, cfg: ModelConfig, prefer_gpu: bool = True) -> None:
        self.cfg = cfg
        self.device = get_device(prefer_gpu)
        self.fp16 = use_fp16(self.device, cfg.fp16)
        self._tok = None
        self._model = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from transformers import AutoModel, AutoTokenizer
            log.info("loading dense encoder %s on %s", self.cfg.dense, self.device)
            self._tok = AutoTokenizer.from_pretrained(self.cfg.dense)
            model = AutoModel.from_pretrained(self.cfg.dense).to(self.device).eval()
            self._model = model.half() if self.fp16 else model

    @property
    def dim(self) -> int:
        self._ensure_model()
        return int(self._model.config.hidden_size)

    @torch.inference_mode()
    def _encode(self, texts: list[str], batch_size: int) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self._tok(texts[i:i + batch_size], padding=True, truncation=True,
                            max_length=self.cfg.max_doc_len, return_tensors="pt").to(self.device)
            cls = self._model(**enc).last_hidden_state[:, 0].float()
            out.append(torch.nn.functional.normalize(cls, p=2, dim=1).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    def encode_documents(self, texts: Sequence[str], batch_size: int | None = None) -> np.ndarray:
        self._ensure_model()
        texts = list(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return run_with_oom_retry(lambda bs: self._encode(texts, bs), batch_size or self.cfg.dense_batch_size)

    def encode_query(self, query: str) -> np.ndarray:
        self._ensure_model()
        return self._encode([self.cfg.query_prefix + query], 1)


class FaissIndexManager:
    """Inner-product index over L2-normalised embeddings; GPU flat index when faiss-gpu exists."""

    def __init__(self, cfg: FaissConfig, dim: int) -> None:
        import faiss
        self.faiss = faiss
        self.cfg = cfg
        self.dim = dim
        self.kind = cfg.index_type.lower()
        if self.kind not in {"flat", "hnsw"}:
            raise ValueError(f"unknown faiss index_type {cfg.index_type!r} (flat|hnsw)")
        self.on_gpu = False
        self.index = self._new_index()

    def _new_index(self):
        f = self.faiss
        if self.kind == "hnsw":
            idx = f.IndexHNSWFlat(self.dim, self.cfg.hnsw_m, f.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = self.cfg.hnsw_ef_construction
            idx.hnsw.efSearch = self.cfg.hnsw_ef_search
            return idx
        idx = f.IndexFlatIP(self.dim)
        if self.cfg.use_gpu and faiss_gpu_available():
            try:
                res = f.StandardGpuResources()
                self._gpu_res = res
                self.on_gpu = True
                return f.index_cpu_to_gpu(res, 0, idx)
            except Exception as exc:  # pragma: no cover - needs faiss-gpu
                log.warning("FAISS GPU unavailable (%s); using CPU", exc)
        return idx

    @property
    def backend(self) -> str:
        return f"faiss-{'gpu' if self.on_gpu else 'cpu'}/{self.kind}"

    def __len__(self) -> int:
        return int(self.index.ntotal)

    def add(self, vectors: np.ndarray) -> None:
        if len(vectors):
            self.index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(self, qvec: np.ndarray, k: int) -> list[Hit]:
        n = len(self)
        if n == 0 or k <= 0:
            return []
        scores, ids = self.index.search(np.ascontiguousarray(qvec, dtype=np.float32), min(k, n))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        idx = self.faiss.index_gpu_to_cpu(self.index) if self.on_gpu else self.index
        self.faiss.write_index(idx, str(path))

    def load(self, path: Path) -> None:
        idx = self.faiss.read_index(str(path))
        self.dim = int(idx.d)
        self.kind = "hnsw" if "HNSW" in type(idx).__name__ else "flat"
        if self.kind == "hnsw":
            idx.hnsw.efSearch = self.cfg.hnsw_ef_search
        elif self.cfg.use_gpu and faiss_gpu_available():
            try:  # pragma: no cover - needs faiss-gpu
                self._gpu_res = self.faiss.StandardGpuResources()
                idx = self.faiss.index_cpu_to_gpu(self._gpu_res, 0, idx)
                self.on_gpu = True
            except Exception as exc:
                log.warning("FAISS GPU load failed (%s); using CPU", exc)
        self.index = idx


class DenseRetriever:
    """Encoder + FAISS; positional doc indices line up with the pipeline catalog."""

    name = "dense"

    def __init__(self, mcfg: ModelConfig, fcfg: FaissConfig, prefer_gpu: bool = True) -> None:
        self.encoder = BGEEncoder(mcfg, prefer_gpu)
        self.fcfg = fcfg
        self.faiss_index: FaissIndexManager | None = None

    def __len__(self) -> int:
        return len(self.faiss_index) if self.faiss_index else 0

    def _ensure_index(self, dim: int) -> FaissIndexManager:
        if self.faiss_index is None:
            self.faiss_index = FaissIndexManager(self.fcfg, dim)
        return self.faiss_index

    def build(self, texts: Sequence[str]) -> None:
        self.faiss_index = None
        self.add(texts)

    def add(self, texts: Sequence[str]) -> None:
        vecs = self.encoder.encode_documents(texts)
        if len(vecs):
            self._ensure_index(vecs.shape[1]).add(vecs)

    def search(self, query: str, k: int) -> list[Hit]:
        if not query.strip() or self.faiss_index is None:
            return []
        return self.faiss_index.search(self.encoder.encode_query(query), k)

    def save(self, directory: Path) -> None:
        if self.faiss_index:
            self.faiss_index.save(directory / "dense.faiss")

    def load(self, directory: Path, dim: int = 1024) -> None:
        mgr = FaissIndexManager(self.fcfg, dim)
        mgr.load(directory / "dense.faiss")
        self.faiss_index = mgr
