"""End-to-end SearchEngine: Stage 1 (BM25 || dense) -> Stage 2 (RRF + bypass) -> Stage 3 (CE) -> Stage 3b (LTR)."""
from __future__ import annotations
import threading, time
from pathlib import Path
import numpy as np
import pandas as pd
from .config import Paths, get_settings, get_device
from .indexing.bm25_index import BM25Index
from .indexing.dense_index import DenseEncoder, DenseIndex
from .llm_client import LocalLLM
from .logger import get_logger
from .reranking.cross_encoder import CrossEncoder, OnnxCrossEncoderRunner
from .reranking.ltr_meta_ranker import LTRMetaRanker, build_features
from .retrieval.fusion import decide_bypass
from .retrieval.hybrid_retriever import HybridRetriever

log = get_logger()
STRATEGIES = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce_rerank"]


class SearchEngine:
    def __init__(self, docs: pd.DataFrame, retriever: HybridRetriever, paths: Paths, llm: LocalLLM | None = None):
        self.docs, self.retriever, self.paths = docs.reset_index(drop=True), retriever, paths
        self.llm = llm or LocalLLM()
        self.cfg = get_settings().retrieval
        self._ce: CrossEncoder | None = None
        self._onnx: OnnxCrossEncoderRunner | None = None
        self.ltr: LTRMetaRanker | None = None
        self.lock = threading.RLock()
        self._load_ltr()

    # ------------------------------------------------------------ build / load
    @classmethod
    def build(cls, docs: pd.DataFrame, paths: Paths | None = None, llm: LocalLLM | None = None, persist: bool = True):
        paths = paths or Paths()
        docs = docs.reset_index(drop=True)
        t = time.time()
        bm25 = BM25Index().build(docs["text"].tolist())
        enc = DenseEncoder()
        emb = enc.encode(docs["text"].tolist(), batch_size=128)
        dense = DenseIndex().build(emb)
        if persist:
            bm25.save(paths.models / "bm25.pkl"); dense.save(paths.models / "dense.faiss")
            docs.to_parquet(paths.models / "docstore.parquet", index=False)
            for f in ("bm25.pkl", "dense.faiss", "docstore.parquet"): paths.snapshot(paths.models / f)
        log.info("indexes built in %.1fs (n=%d, faiss_gpu=%s)", time.time() - t, len(docs), dense.gpu)
        return cls(docs, HybridRetriever(docs, bm25, dense, enc), paths, llm)

    @classmethod
    def load(cls, paths: Paths | None = None, llm: LocalLLM | None = None):
        paths = paths or Paths()
        docs = pd.read_parquet(paths.models / "docstore.parquet")
        r = HybridRetriever(docs, BM25Index.load(paths.models / "bm25.pkl"), DenseIndex.load(paths.models / "dense.faiss"), DenseEncoder())
        return cls(docs, r, paths, llm)

    def _load_ltr(self):
        p = self.paths.models / "lgbm_meta_ranker.txt"
        self.ltr = LTRMetaRanker.load(p) if p.exists() else None

    @property
    def ce(self) -> CrossEncoder:
        if self._ce is None: self._ce = CrossEncoder()
        return self._ce

    def onnx(self) -> OnnxCrossEncoderRunner | None:
        if self._onnx is None:
            p = self.paths.models / "cross_encoder.onnx"
            if not p.exists(): return None
            self._onnx = OnnxCrossEncoderRunner(p, self.ce.name)
        return self._onnx

    # ------------------------------------------------------------ core
    def _run(self, query, top_n, top_k, rrf_k, filters, use_ltr, use_onnx, bypass_on, expand, do_ce=True):
        T = {}
        with self.lock:
            q_ret = query
            if expand:
                t = time.perf_counter(); q_ret = self.llm.rewrite_query(query); T["llm_rewrite_ms"] = (time.perf_counter() - t) * 1e3
            allow = self.retriever.allow_mask(filters)
            bm, de, T["stage1_bm25_ms"], T["stage1_dense_ms"] = self.retriever.stage1(q_ret, top_n, allow)
            fused, T["stage2_rrf_ms"] = self.retriever.stage2(bm, de, rrf_k)
            sku_docs = self.retriever.exact_sku_docs(query)
            if allow is not None: sku_docs = [d for d in sku_docs if allow[d]]
            dec = decide_bypass(fused, bool(sku_docs), self.cfg["bypass_margin_threshold"], bypass_on)
            bmr = {d: i + 1 for i, (d, _) in enumerate(bm)}; der = {d: i + 1 for i, (d, _) in enumerate(de)}
            cands = [{"doc_id": d, "rrf_score": s, "rrf_rank": i + 1, "bm25_rank": bmr.get(d), "dense_rank": der.get(d),
                      "ce_logit": None, "ce_prob": None} for i, (d, s) in enumerate(fused[:top_k])]
            T["stage3_ce_ms"] = T["stage3_ltr_ms"] = 0.0
            ltr_applied = False
            if do_ce and cands and not dec.bypass:
                t = time.perf_counter()
                runner = (self.onnx() if use_onnx else None) or self.ce
                logit, prob = runner.score_prob(query, [self.docs.at[c["doc_id"], "text"] for c in cands])
                for c, l, p in zip(cands, logit, prob): c["ce_logit"], c["ce_prob"] = float(l), float(p)
                T["stage3_ce_ms"] = (time.perf_counter() - t) * 1e3
                if use_ltr and self.ltr is not None:
                    t = time.perf_counter()
                    sc = self.ltr.predict(build_features(query, cands, self.docs))
                    for c, s in zip(cands, sc): c["ltr_score"] = float(s)
                    T["stage3_ltr_ms"] = (time.perf_counter() - t) * 1e3; ltr_applied = True
        return dict(sku_docs=sku_docs, bm25=bm, dense=de, fused=fused, cands=cands, T=T, bypass=dec, ltr_applied=ltr_applied, q_ret=q_ret, onnx=use_onnx and self._onnx is not None)

    def search(self, query: str, stage1_top_n=100, stage2_top_k=20, final_top_k=10, rrf_k=60, filters=None,
               use_ltr_meta_ranker=False, use_onnx=False, enable_dynamic_bypass=True, enable_llm_query_expansion=False) -> dict:
        t0 = time.perf_counter()
        r = self._run(query, stage1_top_n, stage2_top_k, rrf_k, filters, use_ltr_meta_ranker, use_onnx, enable_dynamic_bypass, enable_llm_query_expansion)
        cands = r["cands"]
        ce_done = bool(cands) and cands[0]["ce_logit"] is not None
        key = "ltr_score" if r["ltr_applied"] else ("ce_logit" if ce_done else None)
        order = sorted(cands, key=lambda c: -c[key]) if key else cands
        if r["bypass"].reason == "exact_sku":  # bypass pins exact-SKU hits to the top, then RRF order
            order = sorted(order, key=lambda c: c["doc_id"] not in r["sku_docs"])
        results = []
        for i, c in enumerate(order[:final_top_k], start=1):
            d = self.docs.loc[c["doc_id"]]
            fs = c[key] if key else c["rrf_score"]
            results.append({"doc_id": int(c["doc_id"]), "sku": d.sku, "title": d.title, "category": d.category, "brand": d.brand,
                            "price": float(d.price), "in_stock": bool(d.in_stock), "bm25_rank": c["bm25_rank"], "dense_rank": c["dense_rank"],
                            "rrf_score": c["rrf_score"], "rrf_rank": c["rrf_rank"], "ce_score": c["ce_logit"], "ce_prob": c["ce_prob"],
                            "ltr_score": c.get("ltr_score"), "final_score": float(fs), "final_rank": i,
                            "rank_delta": c["rrf_rank"] - i})
        T = r["T"]; T["total_ms"] = (time.perf_counter() - t0) * 1e3
        return {"query": query, "retrieval_query": r["q_ret"], "results": results, "stage3_bypassed": r["bypass"].bypass,
                "bypass_reason": r["bypass"].reason, "ltr_applied": r["ltr_applied"], "onnx_used": r["onnx"],
                "num_candidates_stage1": {"bm25": len(r["bm25"]), "dense": len(r["dense"])}, "latency_ms": {k: round(v, 3) for k, v in T.items()}}

    def compare(self, query: str, top_k=10, stage1_top_n=100, stage2_top_k=20, rrf_k=60, filters=None, **_) -> dict:
        r = self._run(query, stage1_top_n, stage2_top_k, rrf_k, filters, False, False, False, False)
        lists = {"bm25_only": [d for d, _ in r["bm25"]][:top_k], "dense_only": [d for d, _ in r["dense"]][:top_k],
                 "hybrid_rrf": [d for d, _ in r["fused"]][:top_k],
                 "hybrid_ce_rerank": [c["doc_id"] for c in sorted(r["cands"], key=lambda c: -c["ce_logit"])][:top_k] if r["cands"] else []}
        rank = {s: {d: i + 1 for i, d in enumerate(v)} for s, v in lists.items()}
        overlap = {f"{a}_vs_{b}": len(set(lists[a]) & set(lists[b])) / max(1, top_k) for a in STRATEGIES for b in STRATEGIES if a < b}
        shifts = [{"doc_id": d, "sku": self.docs.at[d, "sku"], "rrf_rank": rank["hybrid_rrf"].get(d), "ce_rank": rank["hybrid_ce_rerank"].get(d),
                   "shift": (rank["hybrid_rrf"].get(d) or top_k + 1) - (rank["hybrid_ce_rerank"].get(d) or top_k + 1)}
                  for d in dict.fromkeys(lists["hybrid_rrf"] + lists["hybrid_ce_rerank"])]
        cols = {s: [{"doc_id": d, "sku": self.docs.at[d, "sku"], "title": self.docs.at[d, "title"], "rank": i + 1} for i, d in enumerate(v)] for s, v in lists.items()}
        return {"query": query, "strategies": cols, "overlap": overlap, "rank_shifts": shifts, "latency_ms": {k: round(v, 3) for k, v in r["T"].items()}}

    def health(self) -> dict:
        return {"status": "ok", "documents": len(self.docs), "gpu": get_device().info(),
                "faiss_gpu": bool(self.retriever.dense.gpu), "ltr_loaded": self.ltr is not None,
                "onnx_available": (self.paths.models / "cross_encoder.onnx").exists(),
                "models": {"bi_encoder": self.retriever.encoder.name, "cross_encoder": self._ce.name if self._ce else get_settings().models["cross_encoder"]},
                "llm": {"model": self.llm.model, "base_url": self.llm.base_url, "reachable": self.llm.is_online()}}
