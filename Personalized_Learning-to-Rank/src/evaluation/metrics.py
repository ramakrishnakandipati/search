"""Ranking and business metrics: NDCG@k, MRR, MAP, catalog coverage, popularity Gini, price alignment."""
from __future__ import annotations

import numpy as np

NEG = -1e9


def group_bounds(qids: np.ndarray) -> np.ndarray:
    """Start offsets of contiguous query groups (rows must be grouped by query)."""
    change = np.flatnonzero(np.r_[True, qids[1:] != qids[:-1]])
    return np.r_[change, len(qids)]


def to_padded(values: np.ndarray, bounds: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """Reshape flat per-row values into a padded [Q, L] matrix."""
    sizes = np.diff(bounds)
    out = np.full((len(sizes), sizes.max()), fill, dtype=np.float64)
    for q in range(len(sizes)):
        out[q, :sizes[q]] = values[bounds[q]:bounds[q + 1]]
    return out


def ranks_from_scores(scores_p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Descending order index matrix for padded scores; padded slots sort last."""
    s = np.where(mask, scores_p, NEG)
    return np.argsort(-s, axis=1, kind="stable")


def ndcg_at_k(scores_p: np.ndarray, labels_p: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """Per-query NDCG@k with exponential gains (2^l - 1); queries without positives return NaN."""
    order = ranks_from_scores(scores_p, mask)
    gains = (2.0 ** labels_p - 1.0) * mask
    top = np.take_along_axis(gains, order, 1)[:, :k]
    disc = 1.0 / np.log2(np.arange(2, top.shape[1] + 2))
    dcg = (top * disc).sum(1)
    ideal = -np.sort(-gains, axis=1)[:, :k]
    idcg = (ideal * disc[: ideal.shape[1]]).sum(1)
    return np.where(idcg > 0, dcg / np.maximum(idcg, 1e-12), np.nan)


def mrr(scores_p: np.ndarray, labels_p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-query reciprocal rank of the first relevant (label>=1) item; NaN if none."""
    order = ranks_from_scores(scores_p, mask)
    rel = np.take_along_axis((labels_p >= 1) & mask, order, 1)
    has = rel.any(1)
    first = rel.argmax(1) + 1
    return np.where(has, 1.0 / first, np.nan)


def average_precision(scores_p: np.ndarray, labels_p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-query AP over binary relevance (label>=1); NaN if none."""
    order = ranks_from_scores(scores_p, mask)
    rel = np.take_along_axis(((labels_p >= 1) & mask).astype(float), order, 1)
    prec = np.cumsum(rel, 1) / np.arange(1, rel.shape[1] + 1)
    n_rel = rel.sum(1)
    return np.where(n_rel > 0, (prec * rel).sum(1) / np.maximum(n_rel, 1), np.nan)


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of an exposure vector (0 = equal, 1 = one item gets everything)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    cum = np.cumsum(x)
    return float((n + 1 - 2 * (cum / cum[-1]).sum()) / n)


def lorenz(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lorenz curve points (population share, exposure share)."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    cum = np.r_[0, np.cumsum(x)] / max(x.sum(), 1e-12)
    return np.linspace(0, 1, len(cum)), cum


def top_k_items(scores_p: np.ndarray, item_p: np.ndarray, mask: np.ndarray, k: int) -> np.ndarray:
    """Item ids of the top-k per query (padded with -1 when fewer than k)."""
    order = ranks_from_scores(scores_p, mask)[:, :k]
    items = np.take_along_axis(item_p, order, 1)
    ok = np.take_along_axis(mask, order, 1)
    return np.where(ok, items, -1)


def evaluate_ranking(scores: np.ndarray, rows: dict[str, np.ndarray], n_catalog: int,
                     item_price: np.ndarray, user_aov: np.ndarray, k_expo: int = 10) -> dict[str, float]:
    """Compute the full metric suite for one scoring function over row-aligned test data.

    Reports NDCG on logged (position-biased) labels (``ndcg@k``) and on the unbiased hidden relevance
    grade (``ndcg@k_true``), plus MRR/MAP, catalog coverage, popularity Gini and price alignment error.
    """
    b = group_bounds(rows["query_id"])
    mask = to_padded(np.ones(len(scores)), b) > 0
    sc = to_padded(scores, b, NEG)
    out: dict[str, float] = {}
    for tag, key in (("", "label"), ("_true", "true_grade")):
        lab = to_padded(rows[key].astype(float), b)
        for k in (5, 10, 20):
            out[f"ndcg@{k}{tag}"] = float(np.nanmean(ndcg_at_k(sc, lab, mask, k)))
        if tag == "":
            out["mrr"] = float(np.nanmean(mrr(sc, lab, mask)))
            out["map"] = float(np.nanmean(average_precision(sc, lab, mask)))
        else:
            out["mrr_true"] = float(np.nanmean(mrr(sc, lab, mask)))
    items = to_padded(rows["item_idx"].astype(float), b).astype(np.int64)
    top = top_k_items(sc, items, mask, k_expo)
    flat = top[top >= 0]
    expo = np.bincount(flat, minlength=n_catalog)
    out["catalog_coverage"] = float((expo > 0).sum() / n_catalog)
    out["popularity_gini"] = gini(expo)
    uq = to_padded(rows["user_id"].astype(float), b).astype(np.int64)[:, 0]
    price_top = item_price[np.where(top >= 0, top, 0)]
    gap = np.abs(np.log(price_top / user_aov[uq][:, None]))
    out["price_alignment_error"] = float(np.mean(gap[top >= 0]))
    return out


def exposure_counts(scores: np.ndarray, rows: dict[str, np.ndarray], n_catalog: int, k: int = 10) -> np.ndarray:
    """Per-item exposure counts from the top-k lists of each query."""
    b = group_bounds(rows["query_id"])
    mask = to_padded(np.ones(len(scores)), b) > 0
    sc = to_padded(scores, b, NEG)
    items = to_padded(rows["item_idx"].astype(float), b).astype(np.int64)
    top = top_k_items(sc, items, mask, k)
    return np.bincount(top[top >= 0], minlength=n_catalog)


def topk_rows(scores: np.ndarray, rows: dict[str, np.ndarray], k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """(item ids, user ids) of top-k lists: arrays [Q,k] and [Q]."""
    b = group_bounds(rows["query_id"])
    mask = to_padded(np.ones(len(scores)), b) > 0
    sc = to_padded(scores, b, NEG)
    items = to_padded(rows["item_idx"].astype(float), b).astype(np.int64)
    users = to_padded(rows["user_id"].astype(float), b).astype(np.int64)[:, 0]
    return top_k_items(sc, items, mask, k), users
