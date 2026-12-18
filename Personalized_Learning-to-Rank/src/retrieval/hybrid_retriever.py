"""Stage 1: hybrid candidate retrieval = BM25 + GPU dense search fused by RRF, plus a session-affinity quota."""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi

from ..data.synthetic_generator import ATTRS, BRAND_STEMS, CAT_NAMES, CATEGORIES
from ..utils.gpu_utils import get_device
from ..utils.logger import get_logger
from .encoder import Encoder

log = get_logger("retrieval")
_TOK = re.compile(r"[a-z0-9\-]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer shared by indexing and querying."""
    return _TOK.findall(text.lower())


class QueryAnalyzer:
    """Rule-based query understanding: category, brand, attribute and price cap.

    Used identically at training and serving time so ``exact attribute match`` features
    cannot skew. Falls back to dense centroid similarity when no category noun is present.
    """

    def __init__(self, items: pd.DataFrame, emb: np.ndarray):
        self.noun2cat = {n: CAT_NAMES.index(c) for c, (ns, _, _) in CATEGORIES.items() for n in ns}
        self.brands = {b.lower(): i for i, b in enumerate(BRAND_STEMS)}
        self.attrs = {a: i for i, a in enumerate(ATTRS)}
        cats = items["category_id"].to_numpy()
        cent = np.stack([emb[cats == c].mean(0) for c in range(len(CAT_NAMES))])
        self.centroids = cent / np.linalg.norm(cent, axis=1, keepdims=True)

    def analyze(self, query: str, q_emb: np.ndarray | None = None) -> dict[str, Any]:
        toks = tokenize(query)
        cat = next((self.noun2cat[t] for t in toks if t in self.noun2cat), -1)
        if cat < 0 and q_emb is not None:
            cat = int(np.argmax(self.centroids @ q_emb))
        brand = next((self.brands[t] for t in toks if t in self.brands), -1)
        attr = next((self.attrs[t] for t in toks if t in self.attrs), -1)
        m = re.search(r"under \$?(\d+)", query.lower())
        return {"category_id": cat, "brand_id": brand, "attr_id": attr, "price_cap": float(m.group(1)) if m else -1.0}


def rrf_fuse(bm25_rank: np.ndarray, dense_rank: np.ndarray, k: int = 60) -> np.ndarray:
    """Reciprocal Rank Fusion of two 1-indexed rank vectors."""
    return 1.0 / (k + bm25_rank) + 1.0 / (k + dense_rank)


def _ranks(scores: np.ndarray) -> np.ndarray:
    """1-indexed descending ranks (ties broken by index)."""
    order = np.argsort(-scores, kind="stable")
    r = np.empty(len(scores), dtype=np.int32)
    r[order] = np.arange(1, len(scores) + 1)
    return r


class HybridRetriever:
    """BM25 + dense bi-encoder (PyTorch CUDA matmul) + RRF over the full catalog."""

    def __init__(self, cfg: dict[str, Any], items: pd.DataFrame, emb: np.ndarray, encoder: Encoder):
        self.cfg = cfg
        self.items = items
        self.emb = emb.astype(np.float32)
        self.encoder = encoder
        self.device = get_device(cfg["gpu"]["use_cuda"])
        self.rrf_k = cfg["funnel"]["rrf_k"]
        self.corpus = [tokenize(t + " " + d + " " + c) for t, d, c in zip(items["title"], items["description"], items["category"])]
        self.bm25 = BM25Okapi(self.corpus)
        dt = torch.float16 if self.device.type == "cuda" else torch.float32
        self.emb_t = torch.from_numpy(self.emb).to(self.device, dt)
        self.analyzer = QueryAnalyzer(items, self.emb)
        self._cache: dict[str, dict[str, Any]] = {}
        log.info(f"HybridRetriever ready: {len(items)} items, dense on {self.device}, dtype={dt}")

    # ---- encoding / scoring -------------------------------------------------------------
    def encode_query(self, query: str) -> np.ndarray:
        return self.encoder.encode([query])[0]

    def score_query(self, query: str) -> dict[str, Any]:
        """Full-catalog BM25, dense, ranks and RRF for a query (memoised)."""
        if query in self._cache:
            return self._cache[query]
        qe = self.encode_query(query)
        bm = self.bm25.get_scores(tokenize(query)).astype(np.float32)
        with torch.no_grad():
            de = (self.emb_t @ torch.from_numpy(qe).to(self.device, self.emb_t.dtype)).float().cpu().numpy()
        br, dr = _ranks(bm), _ranks(de)
        out = {"q_emb": qe, "bm25": bm, "dense": de, "bm25_rank": br, "dense_rank": dr,
               "rrf": rrf_fuse(br, dr, self.rrf_k).astype(np.float32)}
        if len(self._cache) > 5000:
            self._cache.clear()
        self._cache[query] = out
        return out

    # ---- retrieval -----------------------------------------------------------------------
    def retrieve(self, query: str, session_clicks: list[int] | None = None, top_k: int | None = None,
                 session_quota: int | None = None) -> dict[str, Any]:
        """Return up to ``top_k`` candidates: top RRF plus a personalised session-affinity quota."""
        k = top_k or self.cfg["funnel"]["retrieve_k"]
        quota = self.cfg["funnel"]["session_quota"] if session_quota is None else session_quota
        t0 = time.perf_counter()
        s = self.score_query(query)
        clicks = [c for c in (session_clicks or []) if 0 <= c < len(self.items)][-5:]
        quota = quota if clicks else 0
        order = np.argsort(-s["rrf"], kind="stable")
        sess_items = np.array([], dtype=np.int64)
        if quota:
            sv = self.emb[clicks].mean(0)
            sv /= np.linalg.norm(sv) + 1e-9
            blend = 0.5 * (self.emb @ sv) + 0.5 * s["dense"]
            blend[clicks] = -9
            sess_items = np.argsort(-blend)[:quota]
        main = order[: k - len(sess_items)]
        cand = np.concatenate([main, sess_items[~np.isin(sess_items, main)]])
        if len(cand) < k:  # refill after de-dup
            extra = order[~np.isin(order, cand)][: k - len(cand)]
            cand = np.concatenate([cand, extra])
        cand = cand[:k]
        return {
            "item_idx": cand, "bm25": s["bm25"][cand], "dense": s["dense"][cand], "rrf": s["rrf"][cand],
            "bm25_rank": s["bm25_rank"][cand], "dense_rank": s["dense_rank"][cand],
            "from_session": np.isin(cand, sess_items), "q_emb": s["q_emb"],
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }

    # ---- persistence --------------------------------------------------------------------
    def save(self, dirpath: Path) -> None:
        """Persist the index (tokenised corpus + embeddings + encoder name) to ``hybrid_index/``."""
        dirpath.mkdir(parents=True, exist_ok=True)
        np.save(dirpath / "item_emb.npy", self.emb.astype(np.float16))
        joblib.dump({"corpus": self.corpus, "encoder": self.encoder.name, "rrf_k": self.rrf_k}, dirpath / "bm25_corpus.joblib")
        self.encoder.save_fallback(dirpath / "encoder_fallback.joblib")
        log.info(f"Saved hybrid index -> {dirpath}")
