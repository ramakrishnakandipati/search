"""GPU BGE encoder + FAISS index of proven high-yield queries, with a cosine semantic-drift guardrail."""
from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from src.config import out_path
from src.utils.gpu_utils import Timer, get_device
from src.utils.logger import get_logger

log = get_logger("semantic")


class SemanticMatcher:
    def __init__(self, cfg: dict):
        self.cfg = cfg["semantic"]
        self.threshold = self.cfg["drift_threshold"]
        self.device = get_device()
        self.model = None
        self.index = None
        self.queries: list[str] = []
        self.hits: list[int] = []
        self.index_path = out_path("models", "high_yield_faiss.index")
        self.meta_path = out_path("models", "high_yield_queries.json")
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.faiss_gpu = False

    def _model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.cfg["model_name"], device=str(self.device))
            if self.device.type == "cuda":
                self.model.half()
        return self.model

    def encode(self, texts: list[str], batch_size: int = 256) -> np.ndarray:
        """L2-normalised float32 embeddings (cached per string)."""
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            emb = self._model().encode(missing, batch_size=batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False).astype("float32")
            for t, e in zip(missing, emb):
                self._cache[t] = e
            while len(self._cache) > 50000:
                self._cache.popitem(last=False)
        return np.stack([self._cache[t] for t in texts])

    def build(self, qlog: pd.DataFrame) -> dict:
        hy = qlog[qlog.catalog_hit_count >= self.cfg["min_hits_for_index"]]
        self.queries, self.hits = hy["query"].tolist(), hy["catalog_hit_count"].astype(int).tolist()
        with Timer(self.device) as t:
            emb = self.encode(self.queries)
        d = emb.shape[1]
        if len(self.queries) > 50000:
            q = faiss.IndexFlatIP(d)
            idx = faiss.IndexIVFFlat(q, d, int(4 * len(self.queries) ** 0.5), faiss.METRIC_INNER_PRODUCT)
            idx.train(emb)
            idx.add(emb)
            idx.nprobe = 16
        else:
            idx = faiss.IndexFlatIP(d)
            idx.add(emb)
        faiss.write_index(idx, str(self.index_path))
        self.meta_path.write_text(json.dumps({"queries": self.queries, "hits": self.hits}), encoding="utf-8")
        self._attach(idx)
        info = {"n_indexed": len(self.queries), "dim": d, "encode_ms": round(t.ms, 1), "index_type": type(idx).__name__}
        log.info(f"FAISS index built: {info}")
        return info

    def _attach(self, idx):
        self.index = idx
        self.faiss_gpu = False
        if hasattr(faiss, "StandardGpuResources"):  # only in faiss-gpu builds
            try:
                self.index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, idx)
                self.faiss_gpu = True
            except Exception as e:  # pragma: no cover
                log.warning(f"FAISS GPU unavailable, using CPU: {e}")

    def load(self) -> "SemanticMatcher":
        self._attach(faiss.read_index(str(self.index_path)))
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.queries, self.hits = meta["queries"], meta["hits"]
        self._model()
        return self

    def similarity(self, a: str, b: str) -> float:
        e = self.encode([a, b])
        return float(e[0] @ e[1])

    def similarities(self, query: str, cands: list[str]) -> list[float]:
        if not cands:
            return []
        e = self.encode([query] + cands)
        return [float(x) for x in e[1:] @ e[0]]

    def nearest(self, query: str, k: int | None = None) -> list[dict]:
        k = k or self.cfg["top_k"]
        e = self.encode([query])
        sims, ids = self.index.search(e, k)
        return [{"query": self.queries[i], "similarity": float(s), "catalog_hit_count": self.hits[i], "passes_guardrail": bool(s >= self.threshold)}
                for s, i in zip(sims[0], ids[0]) if i >= 0]
