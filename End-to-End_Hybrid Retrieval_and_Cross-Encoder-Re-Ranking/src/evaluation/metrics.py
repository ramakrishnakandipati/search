"""Ranking metrics (graded qrels) and latency percentiles."""
from __future__ import annotations
import math
import numpy as np

REL_THRESHOLD = 2  # qrel grade >= 2 counts as relevant for Recall / MRR


def recall_at_k(ranked, rels, k):
    rel = {d for d, g in rels.items() if g >= REL_THRESHOLD}
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def mrr_at_k(ranked, rels, k):
    for i, d in enumerate(ranked[:k], 1):
        if rels.get(d, 0) >= REL_THRESHOLD: return 1.0 / i
    return 0.0


def dcg(gains): return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked, rels, k, weight=None):
    """Graded NDCG with gain (2^rel - 1); `weight` (doc_id -> multiplier) gives the business-weighted variant."""
    w = (lambda d: weight.get(d, 1.0)) if weight is not None else (lambda d: 1.0)
    gain = lambda d, g: (2 ** g - 1) * w(d)
    got = dcg([gain(d, rels.get(d, 0)) for d in ranked[:k]])
    ideal = dcg(sorted([gain(d, g) for d, g in rels.items()], reverse=True)[:k])
    return got / ideal if ideal > 0 else 0.0


def percentiles(xs):
    a = np.asarray(xs, dtype=float)
    if a.size == 0: return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    return {"p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "mean": float(a.mean())}
