"""FAISS vector store: GPU (StandardGpuResources) when available, else faiss-cpu IndexHNSWFlat.
Supports persistence, metadata filtering and live upsert."""
from __future__ import annotations
import json
import re
from pathlib import Path
import faiss
import numpy as np
import pandas as pd
from config.settings import get_settings
from src.utils.logger import get_logger

log = get_logger("vector_store")

COLOR_SYNONYMS = {"navy": "navy blue", "blue": "navy blue", "green": "emerald green", "emerald": "emerald green",
                  "orange": "terracotta", "rust": "terracotta", "grey": "charcoal", "gray": "charcoal",
                  "dark grey": "charcoal", "beige": "cream beige", "cream": "cream beige", "tan": "cream beige",
                  "red": "burgundy", "maroon": "burgundy", "wine": "burgundy", "yellow": "mustard yellow",
                  "mustard": "mustard yellow", "gold": "mustard yellow", "ivory": "white", "off-white": "white"}


def normalize_color(x: str | None) -> str | None:
    from src.data.synthetic_catalog import COLOR_NAMES
    if not x:
        return None
    x = x.strip().lower()
    if x in COLOR_NAMES:
        return x
    if x in COLOR_SYNONYMS:
        return COLOR_SYNONYMS[x]
    for c in COLOR_NAMES:
        if x in c or c in x:
            return c
    for k, v in COLOR_SYNONYMS.items():
        if k in x:
            return v
    return None


def normalize_category(x: str | None) -> str | None:
    from src.data.synthetic_catalog import CATS
    if not x:
        return None
    x = x.strip().lower().replace(" ", "_").replace("-", "_")
    if x in CATS:
        return x
    for c, spec in CATS.items():
        noun = spec["noun"].replace(" ", "_")
        if x.startswith(c[:5]) or x.rstrip("s") == noun.rstrip("s") or noun.rstrip("s") in x or x.rstrip("s") in c:
            return c
    return None


def normalize_material(x: str | None) -> str | None:
    from src.data.synthetic_catalog import CATS
    if not x:
        return None
    x = x.strip().lower()
    allm = {m for c in CATS.values() for m in c["mat"]}
    if x in allm:
        return x
    for m in allm:
        if m in x:
            return m
    return None


class VectorStore:
    def __init__(self, name: str, dim: int, index_type: str = "hnsw"):
        self.name, self.dim, self.index_type = name, dim, index_type
        self.s = get_settings()
        self.meta = pd.DataFrame()
        self.vecs = np.zeros((0, dim), np.float32)
        self.index = None
        self.gpu = False
        self._new_index()

    # ---- index management
    def _new_index(self):
        cpu = faiss.IndexHNSWFlat(self.dim, 32, faiss.METRIC_INNER_PRODUCT) if self.index_type == "hnsw" \
            else faiss.IndexFlatIP(self.dim)
        if self.index_type == "hnsw":
            cpu.hnsw.efConstruction, cpu.hnsw.efSearch = 200, 128
        if hasattr(faiss, "StandardGpuResources") and faiss.get_num_gpus() > 0:
            try:  # GPU path: exact flat index on the GPU (HNSW has no GPU impl)
                self._res = faiss.StandardGpuResources()
                self.index = faiss.index_cpu_to_gpu(self._res, 0, faiss.IndexFlatIP(self.dim))
                self.gpu = True
                return
            except Exception as e:  # pragma: no cover
                log.warning("faiss-gpu init failed (%s); using CPU", e)
        self.index, self.gpu = cpu, False

    @property
    def backend(self) -> str:
        return "faiss-gpu IndexFlatIP" if self.gpu else f"faiss-cpu {type(self.index).__name__}"

    @property
    def ntotal(self) -> int:
        return int(self.index.ntotal)

    def build(self, vecs: np.ndarray, meta: pd.DataFrame):
        self._new_index()
        self.vecs = np.ascontiguousarray(vecs, np.float32)
        self.meta = meta.reset_index(drop=True).copy()
        self.index.add(self.vecs)
        log.info("[%s] built %s with %d vectors", self.name, self.backend, self.ntotal)

    # ---- search
    def _mask(self, filters: dict | None) -> np.ndarray:
        n = len(self.meta)
        ok = np.ones(n, bool)
        if not filters:
            return ok
        m = self.meta
        if filters.get("category"):
            ok &= (m.category == normalize_category(filters["category"])).values
        if filters.get("color"):
            ok &= (m.color == normalize_color(filters["color"])).values
        if filters.get("material"):
            ok &= (m.material == normalize_material(filters["material"])).values
        if filters.get("max_price") is not None:
            ok &= (m.price <= float(filters["max_price"])).values
        if filters.get("in_stock_only"):
            ok &= m.in_stock.values.astype(bool)
        return ok

    def search(self, q: np.ndarray, top_k: int = 50, filters: dict | None = None):
        """ANN candidate retrieval then hard filtering. Over-fetches until top_k survivors or exhausted.
        Returns (row_indices, scores)."""
        q = np.ascontiguousarray(np.asarray(q, np.float32).reshape(1, -1))
        mask = self._mask(filters)
        k = min(top_k, self.ntotal)
        while True:
            D, I = self.index.search(q, k)
            keep = [(int(i), float(d)) for i, d in zip(I[0], D[0]) if i >= 0 and mask[i]]
            if len(keep) >= top_k or k >= self.ntotal or not filters:
                break
            k = min(self.ntotal, k * 2)
        keep = keep[:top_k]
        return np.array([i for i, _ in keep], int), np.array([d for _, d in keep], np.float32)

    # ---- upsert
    def upsert(self, vec: np.ndarray, row: dict) -> int:
        vec = np.ascontiguousarray(np.asarray(vec, np.float32).reshape(1, -1))
        sku = row["sku_id"]
        if sku in set(self.meta.sku_id):  # replace: rebuild without the old row
            keep = (self.meta.sku_id != sku).values
            self.build(self.vecs[keep], self.meta[keep])
        self.index.add(vec)
        self.vecs = np.vstack([self.vecs, vec])
        self.meta = pd.concat([self.meta, pd.DataFrame([row])], ignore_index=True)
        return len(self.meta) - 1

    # ---- persistence
    def paths(self, base: Path | None = None):
        b = base or self.s.indices_dir
        return b / f"{self.name}_catalog.faiss", b / f"{self.name}_vectors.npy", b / f"{self.name}_meta.parquet"

    def save(self, base: Path | None = None):
        fp, vp, mp = self.paths(base)
        fp.parent.mkdir(parents=True, exist_ok=True)
        cpu = faiss.index_gpu_to_cpu(self.index) if self.gpu else self.index
        faiss.write_index(cpu, str(fp))
        np.save(vp, self.vecs)
        self.meta.to_parquet(mp, index=False)
        if self.name == "siglip":
            (fp.parent / "id_map.json").write_text(json.dumps(dict(enumerate(self.meta.sku_id.tolist()))))

    @classmethod
    def load(cls, name: str, base: Path | None = None, index_type: str = "hnsw") -> "VectorStore":
        tmp = cls.__new__(cls)
        tmp.name, tmp.index_type, tmp.s = name, index_type, get_settings()
        fp, vp, mp = tmp.paths(base)
        tmp.vecs = np.load(vp)
        tmp.meta = pd.read_parquet(mp)
        tmp.dim = tmp.vecs.shape[1]
        tmp.gpu = False
        tmp._new_index()
        if tmp.gpu:
            tmp.index.add(tmp.vecs)
        else:
            tmp.index = faiss.read_index(str(fp))
        return tmp
