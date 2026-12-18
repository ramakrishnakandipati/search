"""FAISS HNSW (inner product) index manager with optional GPU flat index and persistence."""
from __future__ import annotations

import json
import time

import faiss
import numpy as np

from config.settings import get_settings
from src.logging_utils import get_logger

log = get_logger("index")


class VectorIndex:
    def __init__(self, dim: int | None = None, M: int | None = None, ef_construction: int | None = None,
                 ef_search: int | None = None, use_gpu: bool = True):
        s = get_settings()
        self.dim = dim
        self.M = M or s.hnsw_m
        self.ef_construction = ef_construction or s.hnsw_ef_construction
        self.ef_search = ef_search or s.hnsw_ef_search
        self.want_gpu = use_gpu
        self.index = None          # CPU HNSW (always the persisted one)
        self.gpu_index = None      # optional GPU flat IP index (exact), used when faiss-gpu present
        self.embeddings: np.ndarray | None = None
        self.meta: list[dict] = []
        self.build_info: dict = {}

    @staticmethod
    def gpu_available() -> bool:
        return hasattr(faiss, "StandardGpuResources") and getattr(faiss, "get_num_gpus", lambda: 0)() > 0

    def build(self, embeddings: np.ndarray, meta: list[dict], extra_info: dict | None = None) -> None:
        emb = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.dim = emb.shape[1]
        t0 = time.time()
        idx = faiss.IndexHNSWFlat(self.dim, self.M, faiss.METRIC_INNER_PRODUCT)
        idx.hnsw.efConstruction = self.ef_construction
        idx.hnsw.efSearch = self.ef_search
        idx.add(emb)
        self.index, self.embeddings, self.meta = idx, emb, meta
        self._maybe_gpu()
        self.build_info = {"M": self.M, "efConstruction": self.ef_construction, "efSearch": self.ef_search,
                           "metric": "inner_product", "ntotal": int(idx.ntotal), "dim": self.dim,
                           "gpu_index": self.gpu_index is not None, "build_seconds": round(time.time() - t0, 3),
                           **(extra_info or {})}
        log.info("Built HNSW index: %s", self.build_info)

    def _maybe_gpu(self) -> None:
        self.gpu_index = None
        if self.want_gpu and self.gpu_available():
            try:
                res = faiss.StandardGpuResources()
                flat = faiss.IndexFlatIP(self.dim)
                self.gpu_index = faiss.index_cpu_to_gpu(res, 0, flat)
                self.gpu_index.add(self.embeddings)
                self._gpu_res = res
            except Exception as e:  # noqa: BLE001
                log.warning("GPU FAISS unavailable (%s); using CPU HNSW", e)
                self.gpu_index = None

    def search(self, q: np.ndarray, k: int = 10, ef_search: int | None = None, use_gpu: bool = False):
        q = np.ascontiguousarray(q, dtype=np.float32)
        k = min(k, self.index.ntotal)
        if use_gpu and self.gpu_index is not None:
            return self.gpu_index.search(q, k)
        self.index.hnsw.efSearch = int(ef_search or self.ef_search)
        return self.index.search(q, k)

    def save(self, directory=None) -> None:
        d = directory or get_settings().index_dir
        d.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(d / "catalog.index"))
        np.save(d / "embeddings.npy", self.embeddings)
        (d / "catalog_meta.json").write_text(json.dumps({"build_info": self.build_info, "items": self.meta},
                                                        ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory=None, use_gpu: bool = True) -> "VectorIndex":
        d = directory or get_settings().index_dir
        obj = cls(use_gpu=use_gpu)
        obj.index = faiss.read_index(str(d / "catalog.index"))
        obj.embeddings = np.load(d / "embeddings.npy")
        payload = json.loads((d / "catalog_meta.json").read_text(encoding="utf-8"))
        obj.meta, obj.build_info = payload["items"], payload.get("build_info", {})
        obj.dim = obj.index.d
        obj.index.hnsw.efSearch = obj.ef_search
        obj._maybe_gpu()
        return obj

    @staticmethod
    def exists(directory=None) -> bool:
        d = directory or get_settings().index_dir
        return all((d / f).exists() for f in ("catalog.index", "embeddings.npy", "catalog_meta.json"))

    def stats(self) -> dict:
        return {**self.build_info, "ntotal": int(self.index.ntotal) if self.index is not None else 0,
                "efSearch": int(self.index.hnsw.efSearch) if self.index is not None else self.ef_search,
                "gpu_faiss_available": self.gpu_available()}
