"""BM25 lexical + BGE dense (FAISS HNSW) + Reciprocal Rank Fusion, with metadata filtering."""
from __future__ import annotations

import re
import time

import numpy as np
from rank_bm25 import BM25Okapi

from src.embeddings import BGEEncoder
from src.llm_enricher import parse_query
from src.vector_index import VectorIndex

MODES = ("dense", "lexical", "hybrid")
RRF_K = 60
_STOP = {"a", "an", "the", "for", "in", "on", "of", "to", "and", "or", "with", "that", "me", "my", "i", "is", "it",
         "at", "by", "from", "when", "while", "as", "into", "this", "are", "be", "you"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


def lexical_text(item: dict) -> str:
    """Raw catalog fields only (no LLM enrichment): the keyword-search baseline."""
    return " ".join(str(item.get(k, "")) for k in
                    ("title", "brand", "category", "terrain", "description", "technical_specs"))


def dense_text(item: dict) -> str:
    """Document text for the bi-encoder: enriched narrative when available, raw otherwise."""
    if item.get("enriched_text"):
        return item["enriched_text"]
    return (f"{item['title']}. {item.get('description', '')} Category: {item.get('category', '')}. "
            f"Terrain: {item.get('terrain', '')}. {item.get('technical_specs', '')}")


def rrf_fuse(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion over lists of doc ids (best first)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def passes(item: dict, f: dict) -> bool:
    if f.get("in_stock_only") and not item.get("in_stock"):
        return False
    if f.get("waterproof") is True and not item.get("waterproof"):
        return False
    if f.get("max_price") is not None and item.get("price", 0) > float(f["max_price"]):
        return False
    if f.get("category") and item.get("category") != f["category"]:
        return False
    return True


class BM25Retriever:
    def __init__(self, items: list[dict]):
        self.n = len(items)
        self.bm25 = BM25Okapi([tokenize(lexical_text(i)) or ["_"] for i in items])

    def scores(self, query: str) -> np.ndarray:
        toks = tokenize(query)
        if not toks:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.bm25.get_scores(toks), dtype=np.float32)


class HybridRetriever:
    def __init__(self, encoder: BGEEncoder, index: VectorIndex, items: list[dict]):
        assert len(items) == index.index.ntotal, "catalog / index size mismatch"
        self.encoder, self.index, self.items = encoder, index, items
        self.bm25 = BM25Retriever(items)

    # -- single-engine candidate generators ------------------------------------------------
    def _dense(self, text: str, depth: int, ef: int | None):
        t0 = time.perf_counter()
        q = self.encoder.encode_queries(text)
        enc_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        sims, ids = self.index.search(q, depth, ef_search=ef)
        ann_ms = (time.perf_counter() - t1) * 1000
        return ids[0].tolist(), sims[0].tolist(), enc_ms, ann_ms

    def _lexical(self, text: str, depth: int):
        t0 = time.perf_counter()
        sc = self.bm25.scores(text)
        order = np.argsort(-sc)[:depth]
        ids = [int(i) for i in order if sc[i] > 0]
        return ids, {int(i): float(sc[i]) for i in order}, (time.perf_counter() - t0) * 1000

    # -- public API ----------------------------------------------------------------------
    def search(self, query: str, mode: str = "dense", top_k: int = 10, filters: dict | None = None,
               use_llm_parser: bool = False, ef_search: int | None = None) -> dict:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        t_all = time.perf_counter()
        parse_ms, parser_source, text = 0.0, None, query
        merged = {"waterproof": None, "max_price": None, "in_stock_only": False, "category": None}
        if use_llm_parser:
            t0 = time.perf_counter()
            parsed = parse_query(query, use_llm=True)
            parse_ms = (time.perf_counter() - t0) * 1000
            parser_source, text = parsed["source"], parsed["expanded_query"]
            merged.update({k: v for k, v in parsed["filters"].items() if v not in (None, False)})
        merged.update({k: v for k, v in (filters or {}).items() if v not in (None, False, "")})
        filtering = any(v not in (None, False) for v in merged.values())

        n = len(self.items)
        depth = n if filtering else min(n, max(100, top_k * 5))
        enc_ms = ann_ms = 0.0
        dense_ids, dense_sc, lex_ids, lex_sc = [], {}, [], {}
        if mode in ("dense", "hybrid"):
            ids, sims, enc_ms, ann_ms = self._dense(text, depth, ef_search)
            dense_ids = [i for i in ids if i >= 0 and passes(self.items[i], merged)]
            dense_sc = {i: s for i, s in zip(ids, sims)}
        if mode in ("lexical", "hybrid"):
            ids, lex_sc, lex_ms = self._lexical(text, n if filtering else depth)
            lex_ids = [i for i in ids if passes(self.items[i], merged)]
            ann_ms += lex_ms if mode == "lexical" else 0.0

        if mode == "dense":
            ranked = [(i, dense_sc[i]) for i in dense_ids]
            stype = "cosine"
        elif mode == "lexical":
            ranked = [(i, lex_sc[i]) for i in lex_ids]
            stype = "bm25"
        else:
            ranked = rrf_fuse([dense_ids, lex_ids])
            stype = "rrf"
        ranked = ranked[:top_k]

        qtoks = set(tokenize(text))
        hits = []
        for rank, (i, sc) in enumerate(ranked, start=1):
            it = self.items[i]
            enrich_blob = " ".join(it.get("buyer_synonyms", []) + it.get("use_cases", []) + it.get("terrain_contexts", []))
            matched = sorted(qtoks & set(tokenize(enrich_blob)))[:6]
            expl = (f"Matched concepts: {', '.join(matched)}" if matched else
                    ("No shared keywords - matched on semantic similarity" if mode != "lexical" else "Keyword match"))
            hit = {k: it.get(k) for k in ("sku", "title", "brand", "category", "price", "in_stock", "waterproof",
                                          "terrain", "description", "technical_specs")}
            hit.update(rank=rank, score=round(float(sc), 5), score_type=stype, explanation=expl,
                       dense_score=round(float(dense_sc[i]), 4) if i in dense_sc else None,
                       bm25_score=round(float(lex_sc[i]), 4) if i in lex_sc else None)
            hits.append(hit)

        total_ms = (time.perf_counter() - t_all) * 1000
        return {"query": query, "expanded_query": text, "mode": mode, "top_k": top_k,
                "parsed_filters": merged, "parser_source": parser_source, "hits": hits,
                "latency": {"parse_ms": round(parse_ms, 3), "encode_ms": round(enc_ms, 3),
                            "ann_search_ms": round(ann_ms, 3), "total_ms": round(total_ms, 3)}}

    def rank_skus(self, query: str, mode: str, k: int = 10, ef_search: int | None = None) -> list[str]:
        return [h["sku"] for h in self.search(query, mode, k, ef_search=ef_search)["hits"]]
