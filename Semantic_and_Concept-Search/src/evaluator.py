"""Retrieval evaluation: Recall@K, MRR@10, NDCG@10, zero-hit rate, latency and efSearch sweeps."""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from config.settings import get_settings
from src.hybrid_retriever import HybridRetriever
from src.logging_utils import log_event, vram_mb

MODEL_LABELS = {"lexical": "BM25 Lexical", "dense": "BGE-large Dense", "hybrid": "Hybrid RRF"}
EF_VALUES = [16, 32, 64, 128, 256]


def _rank(ranked: list[str], target: str) -> int | None:
    return ranked.index(target) + 1 if target in ranked else None


def metrics_from_ranks(ranks: list[int | None]) -> dict:
    n = max(len(ranks), 1)
    f = lambda k: sum(1 for r in ranks if r and r <= k) / n  # noqa: E731
    return {"Recall@1": f(1), "Recall@5": f(5), "Recall@10": f(10),
            "MRR@10": sum(1 / r for r in ranks if r and r <= 10) / n,
            "NDCG@10": sum(1 / math.log2(r + 1) for r in ranks if r and r <= 10) / n,
            "Zero-Hit Rate": sum(1 for r in ranks if not r or r > 10) / n, "n_queries": len(ranks)}


def evaluate_models(ret: HybridRetriever, queries: list[dict], k: int = 10) -> dict:
    out = {"models": {}, "per_category": {}, "per_query": {}}
    for mode, label in MODEL_LABELS.items():
        ranks, by_cat, per_q = [], defaultdict(list), []
        for q in queries:
            r = _rank(ret.rank_skus(q["query"], mode, k), q["target_sku"])
            ranks.append(r)
            by_cat[q["category"]].append(r)
            per_q.append({"qid": q["qid"], "query": q["query"], "rank": r})
        out["models"][label] = metrics_from_ranks(ranks)
        out["per_category"][label] = {c: metrics_from_ranks(v) for c, v in by_cat.items()}
        out["per_query"][label] = per_q
    return out


def latency_benchmark(ret: HybridRetriever, queries: list[dict], ef_search: int | None = None,
                      use_llm_parser: bool = True) -> pd.DataFrame:
    ret.search("warmup query", "dense", 5)  # exclude CUDA warm-up from timings
    rows = []
    for q in queries:
        r = ret.search(q["query"], "dense", 10, use_llm_parser=use_llm_parser, ef_search=ef_search)
        l = r["latency"]
        rows.append({"qid": q["qid"], "query": q["query"], "parse_ms": l["parse_ms"], "encode_ms": l["encode_ms"],
                     "ann_ms": l["ann_search_ms"], "total_ms": l["total_ms"], "gpu_vram_mb": vram_mb()["allocated_mb"]})
    return pd.DataFrame(rows)


def ef_sweep(ret: HybridRetriever, queries: list[dict], values=EF_VALUES) -> list[dict]:
    """Recall@10 and per-query ANN latency across HNSW efSearch values (encoder cost excluded)."""
    q_vecs = ret.encoder.encode_queries([q["query"] for q in queries])
    targets = [q["target_sku"] for q in queries]
    sku_of = [it["sku"] for it in ret.items]
    out = []
    for ef in values:
        ret.index.search(q_vecs[:1], 10, ef_search=ef)
        lat = []
        hits = 0
        for i in range(len(queries)):
            t0 = time.perf_counter()
            _, ids = ret.index.search(q_vecs[i:i + 1], 10, ef_search=ef)
            lat.append((time.perf_counter() - t0) * 1000)
            hits += targets[i] in [sku_of[j] for j in ids[0] if j >= 0]
        out.append({"efSearch": ef, "recall@10": hits / len(queries),
                    "mean_ann_ms": float(np.mean(lat)), "p95_ann_ms": float(np.percentile(lat, 95))})
    return out


def summarize_latency(df: pd.DataFrame) -> dict:
    d = {}
    for c in ("parse_ms", "encode_ms", "ann_ms", "total_ms"):
        d[c] = {"mean": float(df[c].mean()), "p50": float(df[c].quantile(.5)), "p95": float(df[c].quantile(.95))}
    return d


def run_full_evaluation(ret: HybridRetriever, queries: list[dict], extra: dict | None = None) -> dict:
    s = get_settings()
    t0 = time.time()
    res = evaluate_models(ret, queries)
    lat = latency_benchmark(ret, queries)
    res["latency_summary"] = summarize_latency(lat)
    res["ef_sweep"] = ef_sweep(ret, queries)
    res["meta"] = {"n_queries": len(queries), "encoder": ret.encoder.info(), "index": ret.index.stats(),
                   "eval_seconds": round(time.time() - t0, 2), **(extra or {})}
    (s.metrics_dir / "eval_metrics.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    lat.to_csv(s.metrics_dir / "latency_benchmark.csv", index=False)
    rows = []
    for model, m in res["models"].items():
        rows.append({"model": model, "category": "ALL", **m})
        for cat, cm in res["per_category"][model].items():
            rows.append({"model": model, "category": cat, **cm})
    pd.DataFrame(rows).to_csv(s.metrics_dir / "eval_metrics_summary.csv", index=False)
    log_event("evaluation", **{m: round(v["Recall@10"], 3) for m, v in res["models"].items()},
              seconds=res["meta"]["eval_seconds"])
    res["_latency_df"] = lat
    return res
