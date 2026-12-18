"""Stage 4: business guardrails + MMR / category-cap diversity re-ranking (50 -> top-K)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def minmax(x: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] (constant vectors -> zeros)."""
    r = x.max() - x.min()
    return (x - x.min()) / r if r > 1e-12 else np.zeros_like(x, dtype=np.float64)


class GuardrailReranker:
    """Inventory / margin filters followed by Maximal Marginal Relevance with a per-category cap."""

    def __init__(self, cfg: dict[str, Any], items: pd.DataFrame, emb: np.ndarray):
        g = cfg["guardrails"]
        self.min_stock = g["min_stock"]
        self.margin_floor = g["margin_floor"]
        self.category_cap = g["category_cap"]
        self.default_lambda = g["diversity_lambda"]
        self.stock = items["stock_qty"].to_numpy()
        self.margin = items["margin"].to_numpy()
        self.cat = items["category_id"].to_numpy()
        self.emb = emb

    def apply_filters(self, item_idx: np.ndarray, top_k: int) -> tuple[np.ndarray, dict[str, int]]:
        """Return boolean keep-mask and counts of dropped items; margin floor relaxes if it would starve top_k."""
        in_stock = self.stock[item_idx] >= self.min_stock
        margin_ok = self.margin[item_idx] >= self.margin_floor
        keep = in_stock & margin_ok
        relaxed = False
        if keep.sum() < top_k:                 # never starve the page: relax the margin floor first
            keep, relaxed = in_stock.copy(), True
        return keep, {"out_of_stock": int((~in_stock).sum()), "below_margin_floor": int((~margin_ok & in_stock).sum()),
                      "margin_floor_relaxed": int(relaxed)}

    def rerank(self, item_idx: np.ndarray, scores: np.ndarray, top_k: int,
               diversity_lambda: float | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Pick ``top_k`` items; returns (positions into ``item_idx`` in final order, info).

        ``diversity_lambda`` in [0,1]: 0 = pure relevance, 1 = maximal diversity.
        MMR objective: (1-d) * relevance - d * max_cos_sim_to_selected.
        """
        d = self.default_lambda if diversity_lambda is None else float(diversity_lambda)
        keep, info = self.apply_filters(item_idx, top_k)
        cand = np.flatnonzero(keep)
        rel = minmax(scores[cand])
        E = self.emb[item_idx[cand]]
        sim = E @ E.T
        selected: list[int] = []
        cat_count: dict[int, int] = {}
        remaining = list(range(len(cand)))
        cap = self.category_cap if d > 0 else 10**9      # category cap only active when diversity is requested
        while remaining and len(selected) < top_k:
            best, best_v = None, -1e9
            for j in remaining:
                if cat_count.get(int(self.cat[item_idx[cand[j]]]), 0) >= cap:
                    continue
                red = sim[j, selected].max() if selected else 0.0
                v = (1 - d) * rel[j] - d * red
                if v > best_v:
                    best, best_v = j, v
            if best is None:                              # cap blocked everything: lift it
                cap = 10**9
                continue
            selected.append(best)
            remaining.remove(best)
            c = int(self.cat[item_idx[cand[best]]])
            cat_count[c] = cat_count.get(c, 0) + 1
        info.update(diversity_lambda=d, n_candidates_after_filter=int(len(cand)), categories_in_topk=len(cat_count))
        return cand[np.array(selected, dtype=np.int64)], info
