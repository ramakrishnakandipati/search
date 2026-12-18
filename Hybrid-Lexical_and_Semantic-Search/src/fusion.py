"""Reciprocal Rank Fusion with a zero-hit guard, plus the dynamic SKU query router."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .config import RRFConfig
from .tokenizer import extract_codes

Hit = tuple[int, float]


@dataclass
class RouteDecision:
    sparse_weight: float
    dense_weight: float
    route: str          # "sku" | "natural" | "manual" | "default"
    detected_codes: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {"sparse_weight": self.sparse_weight, "dense_weight": self.dense_weight,
                "route": self.route, "detected_codes": self.detected_codes}


class QueryRouter:
    """Regex-based SKU/part-number detector that shifts fusion weights."""

    def __init__(self, cfg: RRFConfig) -> None:
        self.cfg = cfg

    def route(self, query: str, auto_route: bool = True,
              sparse_weight: float | None = None, dense_weight: float | None = None) -> RouteDecision:
        codes = extract_codes(query)
        if sparse_weight is not None or dense_weight is not None:  # manual override wins
            return RouteDecision(self.cfg.sparse_weight if sparse_weight is None else sparse_weight,
                                 self.cfg.dense_weight if dense_weight is None else dense_weight,
                                 "manual", codes)
        if not auto_route:
            return RouteDecision(self.cfg.sparse_weight, self.cfg.dense_weight, "default", codes)
        if codes:
            return RouteDecision(self.cfg.sku_sparse_weight, self.cfg.sku_dense_weight, "sku", codes)
        return RouteDecision(self.cfg.sparse_weight, self.cfg.dense_weight, "natural", codes)


def rrf_fuse(sparse: Sequence[Hit], dense: Sequence[Hit], k: int = 60,
             sparse_weight: float = 1.0, dense_weight: float = 1.0,
             top_n: int | None = None) -> list[dict[str, Any]]:
    """RRF(d) = w_s/(k+rank_s) + w_d/(k+rank_d); ranks are 1-based.

    Zero-hit guard: sparse hits with score <= 0 are dropped *before* ranking, so a
    document the lexical branch did not match never earns a sparse contribution.
    """
    sparse_hits = [(i, s) for i, s in sparse if s > 0.0]
    sparse_rank = {i: r for r, (i, _) in enumerate(sparse_hits, start=1)}
    sparse_score = dict(sparse_hits)
    dense_rank = {i: r for r, (i, _) in enumerate(dense, start=1)}
    dense_score = dict(dense)

    fused = []
    for i in set(sparse_rank) | set(dense_rank):
        score = 0.0
        if i in sparse_rank:
            score += sparse_weight / (k + sparse_rank[i])
        if i in dense_rank:
            score += dense_weight / (k + dense_rank[i])
        fused.append({
            "index": i, "rrf_score": score,
            "sparse_score": sparse_score.get(i), "sparse_rank": sparse_rank.get(i),
            "dense_score": dense_score.get(i), "dense_rank": dense_rank.get(i),
        })
    fused.sort(key=lambda h: (-h["rrf_score"], h["dense_rank"] or 10**9, h["index"]))
    for r, h in enumerate(fused, start=1):
        h["rrf_rank"] = r
    return fused[:top_n] if top_n else fused
