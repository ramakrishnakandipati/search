"""Retrieval metrics: Recall@1/5/10 (hit-rate), MRR@10, NDCG@10, attribute accuracy, p50/p95 latency."""
from __future__ import annotations
import numpy as np


def recall_at_k(ranked: list[str], relevant: list[str], k: int) -> float:
    return float(any(r in set(relevant) for r in ranked[:k]))


def mrr_at_k(ranked, relevant, k=10) -> float:
    rel = set(relevant)
    for i, r in enumerate(ranked[:k], 1):
        if r in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k=10) -> float:
    rel = set(relevant)
    dcg = sum(1.0 / np.log2(i + 2) for i, r in enumerate(ranked[:k]) if r in rel)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg else 0.0


def attribute_accuracy(top1: dict | None, expected: dict) -> float:
    if not top1:
        return 0.0
    keys = [k for k in expected if expected[k]]
    return float(np.mean([top1.get(k) == expected[k] for k in keys])) if keys else 0.0


def summarize(per_query: list[dict], latencies_ms: list[float]) -> dict:
    """per_query items: {ranked:[sku], relevant:[sku], top1:{...}, expected:{...}}"""
    def avg(f): return float(np.mean([f(q) for q in per_query])) if per_query else 0.0
    lat = np.array(latencies_ms) if latencies_ms else np.array([0.0])
    return {
        "n_queries": len(per_query),
        "recall@1": avg(lambda q: recall_at_k(q["ranked"], q["relevant"], 1)),
        "recall@5": avg(lambda q: recall_at_k(q["ranked"], q["relevant"], 5)),
        "recall@10": avg(lambda q: recall_at_k(q["ranked"], q["relevant"], 10)),
        "mrr@10": avg(lambda q: mrr_at_k(q["ranked"], q["relevant"], 10)),
        "ndcg@10": avg(lambda q: ndcg_at_k(q["ranked"], q["relevant"], 10)),
        "attribute_accuracy": avg(lambda q: attribute_accuracy(q["top1"], q["expected"])),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
    }
