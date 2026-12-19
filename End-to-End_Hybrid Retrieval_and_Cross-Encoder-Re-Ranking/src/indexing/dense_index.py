"""GPU FP16 BGE bi-encoder + FAISS (GPU flat when faiss-gpu is present, else CPU HNSW)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import faiss
from ..config import get_device, get_settings
from ..logger import get_logger

log = get_logger()


class DenseEncoder:
    def __init__(self, name: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer
        cfg = get_settings().models
        self.name = name or cfg["bi_encoder"]
        self.prefix = cfg["query_instruction"] if "bge" in self.name.lower() else ""
        dm = get_device()
        kw = {"torch_dtype": dm.dtype} if dm.cuda else {}
        self.model = SentenceTransformer(self.name, device=dm.device, model_kwargs=kw)
        self.model.max_seq_length = cfg.get("max_length", 256)

    def encode(self, texts: list[str], is_query=False, batch_size=128) -> np.ndarray:
        import torch
        if is_query: texts = [self.prefix + t for t in texts]
        with torch.inference_mode():
            e = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.ascontiguousarray(e.astype("float32"))


class DenseIndex:
    def __init__(self, dim: int | None = None):
        self.index = None
        self.gpu = False
        self.dim = dim

    def build(self, emb: np.ndarray):
        cfg = get_settings().retrieval
        self.dim = emb.shape[1]
        if get_device().cuda and hasattr(faiss, "StandardGpuResources"):
            try:
                flat = faiss.IndexFlatIP(self.dim); flat.add(emb)
                self.res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(self.res, 0, flat); self.gpu = True
                self._cpu = flat
                log.info("FAISS: GPU flat index"); return self
            except Exception as e:
                log.warning("FAISS GPU failed (%s); using HNSW", e)
        h = faiss.IndexHNSWFlat(self.dim, cfg["hnsw_m"], faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction = cfg["hnsw_ef_construction"]; h.add(emb)
        h.hnsw.efSearch = cfg["hnsw_ef_search"]
        self.index = h; self.gpu = False
        log.info("FAISS: CPU IndexHNSWFlat")
        return self

    @property
    def ntotal(self): return self.index.ntotal

    def search(self, qvec: np.ndarray, k: int, allow: np.ndarray | None = None) -> list[tuple[int, float]]:
        """Top-k with optional metadata allow-mask: over-fetch and widen until k eligible hits (or exhausted)."""
        n = self.ntotal
        fetch = k if allow is None else min(n, max(k * 4, 64))
        while True:
            if not self.gpu and hasattr(self.index, "hnsw"):
                self.index.hnsw.efSearch = max(get_settings().retrieval["hnsw_ef_search"], fetch)
            D, I = self.index.search(qvec.reshape(1, -1), min(fetch, n))
            hits = [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0 and (allow is None or allow[i])]
            if len(hits) >= k or fetch >= n:
                return hits[:k]
            fetch = min(n, fetch * 4)

    def save(self, path: Path):
        idx = faiss.index_gpu_to_cpu(self.index) if self.gpu else self.index
        faiss.write_index(idx, str(path))

    @staticmethod
    def load(path: Path) -> "DenseIndex":
        d = DenseIndex()
        cpu = faiss.read_index(str(path)); d.dim = cpu.d
        if get_device().cuda and hasattr(faiss, "StandardGpuResources") and not hasattr(cpu, "hnsw"):
            d.res = faiss.StandardGpuResources(); d.index = faiss.index_cpu_to_gpu(d.res, 0, cpu); d.gpu = True
        else:
            d.index = cpu
            if hasattr(cpu, "hnsw"): cpu.hnsw.efSearch = get_settings().retrieval["hnsw_ef_search"]
        return d
