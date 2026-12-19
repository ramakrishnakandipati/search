"""Stage 1 (parallel BM25 + dense) and Stage 2 (RRF) with metadata pre-filtering."""
from __future__ import annotations
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from ..indexing.bm25_index import BM25Index, find_skus
from ..indexing.dense_index import DenseEncoder, DenseIndex
from .fusion import rrf_fuse

_POOL = ThreadPoolExecutor(max_workers=2)


class HybridRetriever:
    def __init__(self, docstore: pd.DataFrame, bm25: BM25Index, dense: DenseIndex, encoder: DenseEncoder):
        self.docs = docstore.reset_index(drop=True)
        self.bm25, self.dense, self.encoder = bm25, dense, encoder
        self.sku_map = {s.lower(): int(i) for i, s in zip(self.docs.doc_id, self.docs.sku)}
        self._cat = self.docs.category.str.lower().values
        self._brand = self.docs.brand.str.lower().values
        self._stock = self.docs.in_stock.values.astype(bool)
        self._price = self.docs.price.values.astype(float)

    def allow_mask(self, filters: dict | None) -> np.ndarray | None:
        f = {k: v for k, v in (filters or {}).items() if v not in (None, "", [])}
        if not f: return None
        m = np.ones(len(self.docs), dtype=bool)
        if "category" in f: m &= self._cat == str(f["category"]).lower()
        if "brand" in f: m &= self._brand == str(f["brand"]).lower()
        if f.get("in_stock") is True: m &= self._stock
        if "max_price" in f: m &= self._price <= float(f["max_price"])
        return m

    def exact_sku_docs(self, query: str) -> list[int]:
        cands = set(find_skus(query)) | {query.strip().lower()}
        return [self.sku_map[c] for c in cands if c in self.sku_map]

    def stage1(self, query: str, top_n: int, allow=None, dense_query: str | None = None):
        def lex():
            t = time.perf_counter(); r = self.bm25.search(query, top_n, allow); return r, (time.perf_counter() - t) * 1e3
        def den():
            t = time.perf_counter()
            q = self.encoder.encode([dense_query or query], is_query=True)[0]
            r = self.dense.search(q, top_n, allow); return r, (time.perf_counter() - t) * 1e3
        fl, fd = _POOL.submit(lex), _POOL.submit(den)
        (b, tb), (d, td) = fl.result(), fd.result()
        return b, d, tb, td

    def stage2(self, bm25_hits, dense_hits, rrf_k: int):
        t = time.perf_counter()
        fused = rrf_fuse([[d for d, _ in bm25_hits], [d for d, _ in dense_hits]], rrf_k)
        return fused, (time.perf_counter() - t) * 1e3
