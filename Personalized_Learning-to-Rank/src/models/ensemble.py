"""Score ensembling across rankers via per-query rank normalisation."""
from __future__ import annotations

import numpy as np


def rank_normalize(scores: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Convert scores to per-query percentile ranks in [0, 1] (higher = better)."""
    out = np.empty(len(scores), np.float64)
    for q in range(len(bounds) - 1):
        s, e = bounds[q], bounds[q + 1]
        r = np.argsort(np.argsort(scores[s:e], kind="stable"), kind="stable")
        out[s:e] = r / max(e - s - 1, 1)
    return out


def ensemble(score_list: list[np.ndarray], bounds: np.ndarray) -> np.ndarray:
    """Mean of rank-normalised scores."""
    return np.mean([rank_normalize(s, bounds) for s in score_list], axis=0)
