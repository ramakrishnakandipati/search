"""Reciprocal Rank Fusion + dynamic Stage-3 bypass."""
from __future__ import annotations
from dataclasses import dataclass


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """rankings: list of doc-id lists (best first). score(d)=sum 1/(k+rank). Ties broken by doc id for determinism."""
    if k < 0: raise ValueError("k must be >= 0")
    s: dict[int, float] = {}
    for r in rankings:
        for pos, d in enumerate(r, start=1):
            s[d] = s.get(d, 0.0) + 1.0 / (k + pos)
    return sorted(s.items(), key=lambda x: (-x[1], x[0]))


@dataclass
class BypassDecision:
    bypass: bool
    reason: str | None = None


def decide_bypass(fused: list[tuple[int, float]], exact_sku_hit: bool, margin: float, enabled: bool = True) -> BypassDecision:
    if not enabled or not fused:
        return BypassDecision(False)
    if exact_sku_hit:
        return BypassDecision(True, "exact_sku")
    if len(fused) >= 2 and fused[0][1] - fused[1][1] > margin:
        return BypassDecision(True, "rrf_margin")
    return BypassDecision(False)
