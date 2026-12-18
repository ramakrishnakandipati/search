"""Offline IR evaluation: Recall@K, MRR@K, NDCG@K by query slice, plus comparison charts."""
from __future__ import annotations

import json
import logging
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from .fusion import rrf_fuse

log = logging.getLogger(__name__)

SLICES = ("exact_sku", "rare_brand", "semantic_intent")
SLICE_LABELS = {"exact_sku": "Exact SKU", "rare_brand": "Rare Brand", "semantic_intent": "Semantic Intent",
                "overall": "Overall"}
METRICS = ("recall@5", "recall@20", "mrr@10", "ndcg@10")


def recall_at_k(ranked: Sequence[str], rel: dict[str, int], k: int) -> float:
    if not rel:
        return 0.0
    return len({d for d in ranked[:k] if rel.get(d, 0) > 0}) / sum(1 for g in rel.values() if g > 0)


def mrr_at_k(ranked: Sequence[str], rel: dict[str, int], k: int) -> float:
    for r, d in enumerate(ranked[:k], start=1):
        if rel.get(d, 0) > 0:
            return 1.0 / r
    return 0.0


def ndcg_at_k(ranked: Sequence[str], rel: dict[str, int], k: int) -> float:
    dcg = sum((2 ** rel.get(d, 0) - 1) / math.log2(r + 1) for r, d in enumerate(ranked[:k], start=1))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(r + 1) for r, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def score_query(ranked: Sequence[str], rel: dict[str, int]) -> dict[str, float]:
    return {"recall@5": recall_at_k(ranked, rel, 5), "recall@20": recall_at_k(ranked, rel, 20),
            "mrr@10": mrr_at_k(ranked, rel, 10), "ndcg@10": ndcg_at_k(ranked, rel, 10)}


def load_queries(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


class Evaluator:
    """Ranks every query with each method and aggregates metrics per slice."""

    METHODS = ("bm25", "splade", "dense", "hybrid_bm25", "hybrid_splade", "hybrid_bm25_rerank")

    def __init__(self, pipeline) -> None:
        self.p = pipeline

    def _rank_all(self, query: str, with_rerank: bool, with_splade: bool) -> dict[str, list[str]]:
        p, cfg = self.p, self.p.settings
        pool, k = cfg.rrf.candidate_pool, cfg.rrf.k
        mode = "both" if with_splade else "bm25"
        raw = p.retrieve(query, pool, mode)
        ids = lambda hits: [p.docs[i]["doc_id"] for i, _ in hits]  # noqa: E731
        route = p.router.route(query)
        out = {"bm25": ids(raw.get("bm25", [])), "dense": ids(raw["dense"])}
        if with_splade:
            out["splade"] = ids(raw.get("splade", []))
        for name in ("bm25", "splade"):
            if name not in raw:
                continue
            fused = rrf_fuse(raw[name], raw["dense"], k=k, sparse_weight=route.sparse_weight,
                             dense_weight=route.dense_weight)
            out[f"hybrid_{name}"] = ids([(h["index"], h["rrf_score"]) for h in fused])
            if name == "bm25" and with_rerank:
                head = fused[:cfg.rrf.rerank_top_n]
                scores = p.reranker.score(query, [p._texts[h["index"]] for h in head])
                if scores is not None:
                    order = sorted(zip(head, scores), key=lambda x: -x[1])
                    out["hybrid_bm25_rerank"] = ids([(h["index"], 0) for h, _ in order]) + \
                        ids([(h["index"], 0) for h in fused[len(head):]])
        return out

    def run(self, queries: Sequence[dict[str, Any]], with_rerank: bool = True, with_splade: bool | None = None,
            progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
        with_splade = len(self.p.splade) > 0 if with_splade is None else with_splade
        t0 = time.perf_counter()
        acc: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for n, q in enumerate(queries, start=1):
            rankings = self._rank_all(q["query"], with_rerank, with_splade)
            for method, ranked in rankings.items():
                s = score_query(ranked, q["relevant"])
                for m, v in s.items():
                    acc[method][q["slice"]][m].append(v)
                    acc[method]["overall"][m].append(v)
            if progress:
                progress(n, len(queries))
        results: dict[str, Any] = {}
        for method, per_slice in acc.items():
            results[method] = {sl: {m: round(sum(v) / len(v), 4) for m, v in ms.items()} | {"n": len(ms["ndcg@10"])}
                               for sl, ms in per_slice.items()}
        counts = defaultdict(int)
        for q in queries:
            counts[q["slice"]] += 1
        return {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_queries": len(queries), "slice_counts": dict(counts),
            "catalog_size": self.p.active_count(),
            "rrf": {"k": self.p.settings.rrf.k, "candidate_pool": self.p.settings.rrf.candidate_pool,
                    "routing": "auto SKU router (sku 2.0/0.5, natural 1.0/1.2)"},
            "faiss": self.p.stats().get("faiss_backend"),
            "eval_seconds": round(time.perf_counter() - t0, 1),
            "metrics": results,
        }


def save_report(report: dict[str, Any], metrics_dir: str | Path) -> Path:
    d = Path(metrics_dir)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "eval_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


METHOD_LABELS = {"bm25": "BM25", "splade": "SPLADE", "dense": "BGE dense", "hybrid_bm25": "Hybrid RRF (BM25)",
                 "hybrid_splade": "Hybrid RRF (SPLADE)", "hybrid_bm25_rerank": "Hybrid + Reranker"}
_COLORS = {"bm25": "#6c8ebf", "splade": "#8a6cbf", "dense": "#d79b00", "hybrid_bm25": "#2e9e6b",
           "hybrid_splade": "#1d7a52", "hybrid_bm25_rerank": "#c0392b"}


def plot_report(report: dict[str, Any], plots_dir: str | Path, dpi: int = 200) -> list[Path]:
    """One grouped bar chart per metric: slices on the x-axis, one bar per method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = Path(plots_dir)
    d.mkdir(parents=True, exist_ok=True)
    metrics = report["metrics"]
    methods = [m for m in Evaluator.METHODS if m in metrics]
    slices = [s for s in (*SLICES, "overall") if s in next(iter(metrics.values()))]
    paths = []
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(11, 5))
        width = 0.8 / len(methods)
        for j, m in enumerate(methods):
            vals = [metrics[m].get(s, {}).get(metric, 0.0) for s in slices]
            xs = [i + j * width for i in range(len(slices))]
            bars = ax.bar(xs, vals, width, label=METHOD_LABELS[m], color=_COLORS[m])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=6.5)
        ax.set_xticks([i + width * (len(methods) - 1) / 2 for i in range(len(slices))])
        ax.set_xticklabels([SLICE_LABELS[s] for s in slices])
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(metric.upper())
        ax.set_title(f"{metric.upper()} by query slice")
        ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        path = d / f"{metric.replace('@', '_at_')}_by_slice.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths.append(path)
    return paths
