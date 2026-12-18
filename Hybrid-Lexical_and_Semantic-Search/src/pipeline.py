"""End-to-end HybridSearchPipeline: build, persist, search, compare, upsert."""
from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import Settings, load_settings
from .dense_retriever import DenseRetriever
from .documents import document_text
from .fusion import QueryRouter, rrf_fuse
from .gpu_utils import gpu_info
from .reranker import CrossEncoderReranker
from .sparse_retriever import BM25Retriever, SPLADERetriever
from .tokenizer import explain_tokens, extract_codes, matched_tokens

log = logging.getLogger(__name__)

SPARSE_MODES = ("bm25", "splade", "both")


class PipelineNotReady(RuntimeError):
    """Raised when a search is attempted before an index is built or loaded."""


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 2)


class HybridSearchPipeline:
    def __init__(self, settings: Settings | None = None, prefer_gpu: bool = True, *,
                 bm25: BM25Retriever | None = None, splade: Any = None,
                 dense: Any = None, reranker: Any = None) -> None:
        self.settings = settings or load_settings()
        self.bm25 = bm25 or BM25Retriever()
        self.splade = splade or SPLADERetriever(self.settings.models, prefer_gpu)
        self.dense = dense or DenseRetriever(self.settings.models, self.settings.faiss, prefer_gpu)
        self.reranker = reranker or CrossEncoderReranker(self.settings.models, prefer_gpu)
        self.router = QueryRouter(self.settings.rrf)
        self.docs: list[dict[str, Any]] = []
        self.deleted: set[int] = set()
        self.id_to_pos: dict[str, int] = {}
        self._texts: list[str] = []
        self._lock = threading.RLock()
        self.meta: dict[str, Any] = {"ready": False}

    # ------------------------------------------------------------------ properties
    @property
    def ready(self) -> bool:
        return bool(self.meta.get("ready")) and len(self.docs) > len(self.deleted)

    @property
    def index_dir(self) -> Path:
        return self.settings.paths.abs("index_dir")

    def active_count(self) -> int:
        return len(self.docs) - len(self.deleted)

    def stats(self) -> dict[str, Any]:
        return {
            "ready": self.ready, "catalog_size": self.active_count(), "indexed_slots": len(self.docs),
            "tombstoned": len(self.deleted), "bm25_docs": len(self.bm25), "splade_docs": len(self.splade),
            "dense_vectors": len(self.dense),
            "faiss_backend": self.dense.faiss_index.backend if getattr(self.dense, "faiss_index", None) else None,
            "faiss_index_type": self.settings.faiss.index_type,
            "last_build": self.meta.get("build"),
        }

    # ------------------------------------------------------------------ build / persist
    @staticmethod
    def _normalise(doc: dict[str, Any], fallback_id: str) -> dict[str, Any]:
        d = dict(doc)
        d.setdefault("doc_id", fallback_id)
        d["doc_id"] = str(d["doc_id"])
        for k in ("sku", "brand", "category", "title", "description"):
            d[k] = str(d.get(k) or "")
        oem = d.get("oem_codes") or []
        d["oem_codes"] = [oem] if isinstance(oem, str) else [str(x) for x in oem]
        return d

    def build(self, docs: Iterable[dict[str, Any]], engines: Sequence[str] = ("bm25", "splade", "dense"),
              save: bool = True) -> dict[str, Any]:
        with self._lock:
            normed, seen = [], set()
            for i, d in enumerate(docs):
                nd = self._normalise(d, f"D{i:05d}")
                if nd["doc_id"] in seen:
                    raise ValueError(f"duplicate doc_id {nd['doc_id']!r}")
                seen.add(nd["doc_id"])
                normed.append(nd)
            if not normed:
                raise ValueError("cannot build an index from an empty catalog")
            self.docs, self.deleted = normed, set()
            self.id_to_pos = {d["doc_id"]: i for i, d in enumerate(normed)}
            self._texts = [document_text(d) for d in normed]
            timings: dict[str, float] = {}
            for name in engines:
                t0 = time.perf_counter()
                {"bm25": self.bm25, "splade": self.splade, "dense": self.dense}[name].build(self._texts)
                timings[f"{name}_build_s"] = round(time.perf_counter() - t0, 2)
            self.meta = {"ready": True, "build": {"docs": len(normed), "engines": list(engines),
                                                  "timings": timings, "gpu": gpu_info(self.settings.models.fp16)}}
            if save:
                self.save()
            return self.meta["build"]

    def save(self, directory: str | Path | None = None) -> Path:
        d = Path(directory) if directory else self.index_dir
        d.mkdir(parents=True, exist_ok=True)
        with self._lock:
            with (d / "catalog.jsonl").open("w", encoding="utf-8") as f:
                for doc in self.docs:
                    f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            (d / "meta.json").write_text(json.dumps({"deleted": sorted(self.deleted), "meta": self.meta},
                                                    default=str), encoding="utf-8")
            if len(self.bm25):
                self.bm25.save(d)
            if len(self.splade):
                self.splade.save(d)
            if len(self.dense):
                self.dense.save(d)
        return d

    def load(self, directory: str | Path | None = None, warmup: bool = False) -> dict[str, Any]:
        d = Path(directory) if directory else self.index_dir
        t0 = time.perf_counter()
        if not (d / "catalog.jsonl").exists():
            raise FileNotFoundError(f"no index at {d}; build one first")
        with self._lock:
            self.docs = [json.loads(l) for l in (d / "catalog.jsonl").read_text(encoding="utf-8").splitlines() if l]
            saved = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
            self.deleted = set(saved.get("deleted", []))
            self.id_to_pos = {doc["doc_id"]: i for i, doc in enumerate(self.docs) if i not in self.deleted}
            self._texts = [document_text(x) for x in self.docs]
            if (d / "bm25_tokens.json").exists():
                self.bm25.load(d)
            if (d / "splade_csr.npz").exists():
                self.splade.load(d)
            if (d / "dense.faiss").exists():
                self.dense.load(d)
            self.meta = {**saved.get("meta", {}), "ready": True}
            self.meta["load_seconds"] = round(time.perf_counter() - t0, 3)
        if warmup:
            threading.Thread(target=self.warmup, daemon=True).start()
        return {"load_seconds": self.meta["load_seconds"], "docs": self.active_count()}

    def warmup(self) -> None:
        """Pre-load model weights so the first query does not pay the load cost."""
        try:
            self.dense.encoder._ensure_model()
            self.splade._ensure_model()
        except Exception as exc:  # pragma: no cover
            log.warning("warmup failed: %s", exc)

    # ------------------------------------------------------------------ live ingestion
    def upsert(self, docs: Iterable[dict[str, Any]], persist: bool = True) -> dict[str, Any]:
        with self._lock:
            new, replaced = [], 0
            for i, raw in enumerate(docs):
                nd = self._normalise(raw, f"U{len(self.docs) + i:06d}")
                if not (nd["title"] or nd["description"] or nd["sku"]):
                    raise ValueError("document needs at least one of title, description, sku")
                if nd["doc_id"] in self.id_to_pos:
                    self.deleted.add(self.id_to_pos[nd["doc_id"]])
                    replaced += 1
                new.append(nd)
            if not new:
                return {"added": 0, "replaced": 0, "catalog_size": self.active_count()}
            texts = [document_text(d) for d in new]
            start = len(self.docs)
            stage: dict[str, float] = {}
            t0 = time.perf_counter()
            if start == 0 or len(self.bm25) == 0:  # first docs ever: behave like a build
                self.bm25.build(texts)
            else:
                self.bm25.add(texts)
            stage["bm25_ms"] = _ms(t0)
            t0 = time.perf_counter()
            if len(self.splade) or start == 0:
                self.splade.add(texts)
            stage["splade_ms"] = _ms(t0)
            t0 = time.perf_counter()
            self.dense.add(texts)
            stage["dense_ms"] = _ms(t0)
            self.docs.extend(new)
            self._texts.extend(texts)
            for j, d in enumerate(new):
                self.id_to_pos[d["doc_id"]] = start + j
            self.meta["ready"] = True
            t0 = time.perf_counter()
            if persist:
                self.save()
            stage["persist_ms"] = _ms(t0) if persist else 0.0
            return {"added": len(new), "replaced": replaced, "doc_ids": [d["doc_id"] for d in new],
                    "catalog_size": self.active_count(), "timings": stage}

    # ------------------------------------------------------------------ retrieval
    def _check_ready(self) -> None:
        if not self.ready:
            raise PipelineNotReady("index not built; call build() / POST /api/v1/index/build first")

    def retrieve(self, query: str, pool: int, sparse_mode: str = "bm25") -> dict[str, Any]:
        """Run the sparse and dense branches in parallel; returns raw per-engine hits + timings."""
        self._check_ready()
        if sparse_mode not in SPARSE_MODES:
            raise ValueError(f"sparse_mode must be one of {SPARSE_MODES}")
        fetch = pool + len(self.deleted)
        need_bm25 = sparse_mode in ("bm25", "both")
        need_splade = sparse_mode in ("splade", "both")
        if need_splade and len(self.splade) == 0:
            raise PipelineNotReady("SPLADE index is not built")

        def timed(fn):
            t0 = time.perf_counter()
            res = fn()
            return res, _ms(t0)

        with ThreadPoolExecutor(max_workers=3) as ex:
            f_dense = ex.submit(timed, lambda: self.dense.search(query, fetch))
            f_bm25 = ex.submit(timed, lambda: self.bm25.search(query, fetch)) if need_bm25 else None
            f_splade = ex.submit(timed, lambda: self.splade.search(query, fetch)) if need_splade else None
            out: dict[str, Any] = {"timings": {}}
            dense_hits, out["timings"]["dense_ms"] = f_dense.result()
            out["dense"] = self._live(dense_hits)[:pool]
            sparse_ms = 0.0
            for key, fut in (("bm25", f_bm25), ("splade", f_splade)):
                if fut is not None:
                    hits, ms = fut.result()
                    out[key] = self._live(hits)[:pool]
                    out["timings"][f"{key}_ms"] = ms
                    sparse_ms = max(sparse_ms, ms)
            out["timings"]["sparse_ms"] = sparse_ms
        return out

    def _live(self, hits: Sequence[tuple[int, float]]) -> list[tuple[int, float]]:
        return [(i, s) for i, s in hits if i not in self.deleted] if self.deleted else list(hits)

    def sparse_branch(self, raw: dict[str, Any], sparse_mode: str, rrf_k: int) -> list[tuple[int, float]]:
        """Single sparse ranking for the chosen mode ('both' = equal-weight RRF of BM25+SPLADE)."""
        if sparse_mode == "both":
            fused = rrf_fuse(raw.get("bm25", []), raw.get("splade", []), k=rrf_k)
            return [(h["index"], h["rrf_score"]) for h in fused]
        return raw.get(sparse_mode, [])

    def _hit(self, f: dict[str, Any], query: str) -> dict[str, Any]:
        doc = self.docs[f["index"]]
        parts = []
        if f.get("sparse_rank"):
            parts.append(f"Sparse #{f['sparse_rank']}")
        if f.get("dense_rank"):
            parts.append(f"Dense #{f['dense_rank']}")
        badge = " + ".join(parts) or "-"
        if f.get("rrf_rank"):
            badge += f" -> RRF #{f['rrf_rank']}"
        return {
            **doc,
            "rank": f.get("final_rank", f.get("rrf_rank")),
            "rrf_score": round(f.get("rrf_score", 0.0), 6),
            "rrf_rank": f.get("rrf_rank"),
            "sparse_score": None if f.get("sparse_score") is None else round(f["sparse_score"], 4),
            "sparse_rank": f.get("sparse_rank"),
            "dense_score": None if f.get("dense_score") is None else round(f["dense_score"], 4),
            "dense_rank": f.get("dense_rank"),
            "rerank_score": f.get("rerank_score"),
            "matched_tokens": matched_tokens(query, self._texts[f["index"]]),
            "badge": badge,
        }

    def search(self, query: str, top_k: int | None = None, candidate_pool: int | None = None,
               sparse_mode: str | None = None, rrf_k: int | None = None,
               sparse_weight: float | None = None, dense_weight: float | None = None,
               auto_route: bool = True, use_reranker: bool = False) -> dict[str, Any]:
        cfg = self.settings
        top_k = top_k or cfg.search.top_k
        pool = max(candidate_pool or cfg.rrf.candidate_pool, top_k)
        mode = sparse_mode or cfg.search.sparse_mode
        k = rrf_k or cfg.rrf.k
        t_all = time.perf_counter()
        query = (query or "").strip()
        route = self.router.route(query, auto_route, sparse_weight, dense_weight)
        base = {"query": query, "sparse_mode": mode, "rrf_k": k, "top_k": top_k, "candidate_pool": pool,
                "routing": route.as_dict(), "reranked": False}
        if not query:
            return {**base, "hits": [], "warning": "empty query",
                    "timings": {"sparse_ms": 0.0, "dense_ms": 0.0, "rrf_ms": 0.0, "rerank_ms": 0.0, "total_ms": 0.0}}
        with self._lock:
            raw = self.retrieve(query, pool, mode)
            t0 = time.perf_counter()
            sparse = self.sparse_branch(raw, mode, k)
            fused = rrf_fuse(sparse, raw["dense"], k=k, sparse_weight=route.sparse_weight,
                             dense_weight=route.dense_weight)
            timings = {**raw["timings"], "rrf_ms": _ms(t0), "rerank_ms": 0.0}
            warning = None
            if use_reranker and fused:
                t0 = time.perf_counter()
                head = fused[:max(cfg.rrf.rerank_top_n, top_k)]
                scores = self.reranker.score(query, [self._texts[h["index"]] for h in head])
                if scores is None:
                    warning = "reranker unavailable; returned RRF order"
                else:
                    for h, s in zip(head, scores):
                        h["rerank_score"] = round(float(s), 4)
                    head.sort(key=lambda h: -h["rerank_score"])
                    fused = head + fused[len(head):]
                    base["reranked"] = True
                timings["rerank_ms"] = _ms(t0)
            for r, h in enumerate(fused, start=1):
                h["final_rank"] = r
            hits = [self._hit(h, query) for h in fused[:top_k]]
            timings["total_ms"] = _ms(t_all)
        out = {**base, "hits": hits, "timings": timings}
        if warning:
            out["warning"] = warning
        elif not sparse:
            out["note"] = "no lexical matches; dense branch only"
        return out

    def compare(self, query: str, top_k: int = 10, candidate_pool: int | None = None,
                sparse_mode: str | None = None, rrf_k: int | None = None, sparse_weight: float | None = None,
                dense_weight: float | None = None, auto_route: bool = True) -> dict[str, Any]:
        """Sparse-only vs dense-only vs hybrid from one retrieval pass, with rescue flags."""
        cfg = self.settings
        pool = max(candidate_pool or cfg.rrf.candidate_pool, top_k)
        mode = sparse_mode or cfg.search.sparse_mode
        k = rrf_k or cfg.rrf.k
        query = (query or "").strip()
        t_all = time.perf_counter()
        route = self.router.route(query, auto_route, sparse_weight, dense_weight)
        if not query:
            return {"query": query, "sparse_only": [], "dense_only": [], "hybrid": [], "routing": route.as_dict(),
                    "timings": {"sparse_ms": 0.0, "dense_ms": 0.0, "rrf_ms": 0.0, "total_ms": 0.0},
                    "warning": "empty query"}
        with self._lock:
            raw = self.retrieve(query, pool, mode)
            sparse = [(i, s) for i, s in self.sparse_branch(raw, mode, k) if s > 0]
            t0 = time.perf_counter()
            fused = rrf_fuse(sparse, raw["dense"], k=k, sparse_weight=route.sparse_weight,
                             dense_weight=route.dense_weight)
            rrf_ms = _ms(t0)
            sp_top = {i for i, _ in sparse[:top_k]}
            de_top = {i for i, _ in raw["dense"][:top_k]}

            def lane(hits: list[tuple[int, float]], kind: str) -> list[dict[str, Any]]:
                rows = []
                for r, (i, s) in enumerate(hits[:top_k], start=1):
                    rows.append(self._hit({"index": i, "final_rank": r, kind + "_score": s, kind + "_rank": r}, query))
                return rows

            hybrid = []
            for h in fused[:top_k]:
                row = self._hit(h, query)
                row["rescued_vs_sparse"] = h["index"] not in sp_top
                row["rescued_vs_dense"] = h["index"] not in de_top
                row["rescued"] = row["rescued_vs_sparse"] or row["rescued_vs_dense"]
                hybrid.append(row)
            timings = {**raw["timings"], "rrf_ms": rrf_ms, "total_ms": _ms(t_all)}
            return {"query": query, "sparse_mode": mode, "top_k": top_k, "routing": route.as_dict(),
                    "sparse_only": lane(sparse, "sparse"), "dense_only": lane(raw["dense"], "dense"),
                    "hybrid": hybrid, "timings": timings}

    # ------------------------------------------------------------------ inspector
    def inspect(self, text: str, top_n: int = 25, with_splade: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "text": text, "runs": explain_tokens(text), "codes": extract_codes(text),
            "route": self.router.route(text).as_dict(),
        }
        if with_splade:
            try:
                out["splade_expansion"] = self.splade.explain_query(text, top_n)
            except Exception as exc:
                out["splade_expansion"] = []
                out["splade_error"] = str(exc)
        return out
