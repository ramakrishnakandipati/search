"""High-DPI plots and embedding feature visualizations written to outputs/."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from config.settings import get_settings  # noqa: E402
from src.logging_utils import get_logger  # noqa: E402

log = get_logger("viz")
DPI = 200
PAL = {"BM25 Lexical": "#9aa5b1", "BGE-large Dense": "#2563eb", "Hybrid RRF": "#f59e0b"}
CAT_COLORS = ["#2563eb", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#14b8a6"]
sns.set_theme(style="whitegrid", context="notebook")


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    log.info("saved %s", path)
    return path


def plot_metrics_comparison(res: dict):
    s = get_settings()
    keys = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10"]
    models = list(res["models"])
    x, w = np.arange(len(keys)), 0.26
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, m in enumerate(models):
        vals = [res["models"][m][k] for k in keys]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=m, color=PAL.get(m))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, keys)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title(f"Vocabulary-gap retrieval ({res['meta']['n_queries']} zero-overlap queries)")
    ax.legend()
    return _save(fig, s.plots_dir / "retrieval_metrics_comparison.png")


def plot_latency(res: dict, lat_df):
    s = get_settings()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.2]})
    parts = [("parse_ms", "Query Parse", "#f59e0b"), ("encode_ms", "GPU BGE Encode", "#2563eb"), ("ann_ms", "FAISS HNSW Search", "#10b981")]
    for row, stat in enumerate(("p50", "p95")):
        left = 0
        for key, label, col in parts:
            v = res["latency_summary"][key][stat]
            a1.barh(row, v, left=left, color=col, label=label if row == 0 else None)
            left += v
        a1.text(left + 0.1, row, f"{left:.1f} ms", va="center", fontsize=9)
    a1.set_yticks([0, 1], ["P50", "P95"])
    a1.set_xlabel("Latency (ms)")
    a1.set_title("Per-stage latency")
    a1.legend(loc="lower right", fontsize=8)
    a2.hist(lat_df["total_ms"], bins=25, color="#2563eb", alpha=.85)
    a2.axvline(lat_df["total_ms"].median(), color="k", ls="--", label="P50")
    a2.axvline(lat_df["total_ms"].quantile(.95), color="r", ls="--", label="P95")
    a2.set_xlabel("Total latency per query (ms)")
    a2.set_title("Total latency distribution")
    a2.legend()
    return _save(fig, s.plots_dir / "latency_breakdown_p50_p95.png")


def plot_ef_tradeoff(res: dict):
    s = get_settings()
    sw = res["ef_sweep"]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot([r["mean_ann_ms"] for r in sw], [r["recall@10"] for r in sw], "-o", color="#2563eb")
    for r in sw:
        ax.annotate(f"ef={r['efSearch']}", (r["mean_ann_ms"], r["recall@10"]), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xlabel("Mean ANN query latency (ms)")
    ax.set_ylabel("Recall@10")
    ax.set_title("HNSW efSearch: recall vs latency")
    return _save(fig, s.plots_dir / "hnsw_efsearch_tradeoff.png")


def plot_training(history: dict):
    s = get_settings()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    steps = history.get("steps", [])
    if steps:
        a1.plot([r["step"] for r in steps], [r["loss"] for r in steps], color="#2563eb", alpha=.8)
    a1.set_xlabel("Optimizer step")
    a1.set_ylabel("InfoNCE (MNRL) loss")
    a1.set_title("Contrastive training loss")
    ep = history.get("epochs", [])
    if ep:
        a2.plot([e["epoch"] for e in ep], [e["val_mrr"] for e in ep], "-o", color="#10b981", label="val MRR@10")
        a2.plot([e["epoch"] for e in ep], [e["train_loss"] for e in ep], "-s", color="#ef4444", label="train loss")
        if "baseline_val_mrr" in history:
            a2.axhline(history["baseline_val_mrr"], ls="--", color="gray", label="baseline val MRR")
        a2.legend()
    a2.set_xlabel("Epoch")
    a2.set_title("Validation MRR per epoch")
    return _save(fig, s.plots_dir / "contrastive_training_loss.png")


def _project_2d(X: np.ndarray):
    try:
        import umap
        n = len(X)
        return umap.UMAP(n_components=2, n_neighbors=min(15, n - 1), min_dist=0.1, metric="cosine",
                         random_state=42).fit_transform(X), "UMAP"
    except Exception as e:  # noqa: BLE001
        log.warning("UMAP failed (%s); using PCA", e)
        from sklearn.decomposition import PCA
        return PCA(n_components=2, random_state=42).fit_transform(X), "PCA"


def plot_embedding_space(doc_emb, items, q_emb, queries, top1_idx):
    s = get_settings()
    n = len(doc_emb)
    P, name = _project_2d(np.vstack([doc_emb, q_emb]))
    D, Q = P[:n], P[n:]
    cats = sorted({i["category"] for i in items})
    fig, ax = plt.subplots(figsize=(11, 8))
    for c, col in zip(cats, CAT_COLORS):
        m = np.array([i["category"] == c for i in items])
        ax.scatter(D[m, 0], D[m, 1], s=14, alpha=.6, color=col, label=c)
    for j in range(min(len(Q), 12)):
        ax.scatter(*Q[j], marker="*", s=260, color="black", edgecolor="white", zorder=5)
        ax.plot([Q[j, 0], D[top1_idx[j], 0]], [Q[j, 1], D[top1_idx[j], 1]], color="black", lw=.8, alpha=.7, zorder=4)
        ax.annotate(queries[j]["query"][:32], Q[j], fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.scatter([], [], marker="*", s=120, color="black", label="Vocabulary-gap query -> Top-1")
    ax.set_title(f"{name} projection of {doc_emb.shape[1]}-d BGE-large catalog embeddings")
    ax.legend(fontsize=8, loc="best")
    ax.set_xticks([]); ax.set_yticks([])
    return _save(fig, s.viz_dir / "embedding_space_projection.png")


def plot_cosine_heatmap(q_emb, doc_emb_targets, queries, bm25_overlap):
    s = get_settings()
    sim = q_emb @ doc_emb_targets.T
    qlab = [q["query"][:38] for q in queries]
    tlab = [q["target_title"][:30] for q in queries]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(17, 7), gridspec_kw={"width_ratios": [1.4, 1]})
    sns.heatmap(sim, annot=True, fmt=".2f", cmap="viridis", xticklabels=tlab, yticklabels=qlab, ax=a1,
                cbar_kws={"label": "cosine"}, annot_kws={"fontsize": 7})
    a1.set_title("BGE-large cosine similarity (query x target SKU)")
    sns.heatmap(bm25_overlap, annot=True, fmt=".2f", cmap="Greys", vmin=0, vmax=1, xticklabels=tlab,
                yticklabels=False, ax=a2, cbar_kws={"label": "lexical overlap"}, annot_kws={"fontsize": 7})
    a2.set_title("Lexical keyword overlap (0.00 = vocabulary gap)")
    for a in (a1, a2):
        a.tick_params(axis="x", rotation=60, labelsize=7)
        a.tick_params(axis="y", labelsize=7)
    return _save(fig, s.viz_dir / "query_sku_cosine_heatmap.png")


def plot_enrichment_impact(before: np.ndarray, after: np.ndarray, src_label: str):
    s = get_settings()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(before, bins=20, alpha=.65, color="#9aa5b1", label=f"Before enrichment (mean {before.mean():.3f})")
    ax.hist(after, bins=20, alpha=.65, color="#2563eb", label=f"After enrichment (mean {after.mean():.3f})")
    ax.axvline(before.mean(), color="#6b7280", ls="--")
    ax.axvline(after.mean(), color="#1d4ed8", ls="--")
    ax.set_xlabel("Cosine similarity: query vs target SKU document")
    ax.set_ylabel("# queries")
    ax.set_title(f"Catalog enrichment impact (enrichment source: {src_label})")
    ax.legend()
    return _save(fig, s.viz_dir / "catalog_enrichment_impact.png")
