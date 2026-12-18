"""High-resolution matplotlib/seaborn plots saved to ``outputs/plots/``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .metrics import lorenz

sns.set_theme(style="whitegrid", context="talk")
DPI = 200
PALETTE = {"Popularity Baseline": "#8c8c8c", "Hybrid Retrieval (RRF)": "#5b8def", "LightGBM": "#2fa36b",
           "XGBoost": "#e8a33d", "DCN-v2": "#c8553d", "Ensemble": "#7a4fb5"}


def plot_ndcg_comparison(results: dict[str, dict[str, float]], out: Path, suffix: str = "_true") -> Path:
    """Grouped bars of NDCG@5/10/20 per ranker (unbiased hidden-relevance NDCG and logged-label NDCG)."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=False)
    for ax, (sfx, title) in zip(axes, [(suffix, "NDCG vs unbiased true relevance"), ("", "NDCG vs logged (position-biased) labels")]):
        ks = [5, 10, 20]
        names = list(results)
        w = 0.8 / len(names)
        for i, n in enumerate(names):
            vals = [results[n][f"ndcg@{k}{sfx}"] for k in ks]
            bars = ax.bar(np.arange(3) + i * w, vals, w, label=n, color=PALETTE.get(n, None))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8, rotation=90)
        ax.set_xticks(np.arange(3) + w * (len(names) - 1) / 2)
        ax.set_xticklabels([f"NDCG@{k}" for k in ks])
        ax.set_title(title, fontsize=15)
        ax.set_ylim(0, min(1.0, ax.get_ylim()[1] * 1.12))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(names), fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_popularity_bias(exposure: dict[str, np.ndarray], ginis: dict[str, float], out: Path) -> Path:
    """Lorenz curves of item exposure for each ranker with Gini in the legend."""
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect equality")
    for name, counts in exposure.items():
        x, y = lorenz(counts)
        ax.plot(x, y, lw=2.4, label=f"{name} (Gini {ginis[name]:.3f})", color=PALETTE.get(name))
    ax.set_xlabel("Cumulative share of catalog items (least -> most exposed)")
    ax.set_ylabel("Cumulative share of top-10 exposure")
    ax.set_title("Item exposure Lorenz curve - popularity bias")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_dcn_training(histories: dict[str, list[dict[str, float]]], out: Path) -> Path:
    """Train/val loss and validation NDCG@10 per epoch for each DCN variant."""
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.5))
    cols = sns.color_palette("deep", len(histories))
    for c, (name, h) in zip(cols, histories.items()):
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], "-", color=c, label=f"{name} train")
        axes[0].plot(ep, [r["val_loss"] for r in h], "--", color=c, label=f"{name} val")
        axes[1].plot(ep, [r["val_ndcg@10"] for r in h], "-o", color=c, label=name, ms=4)
    axes[0].set_title("DCN-v2 objective loss (train vs val)")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[1].set_title("Validation NDCG@10")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("NDCG@10")
    axes[0].legend(fontsize=9); axes[1].legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_feature_importance(imps: dict[str, dict[str, float]], out: Path, top: int = 20) -> Path:
    """Top-N mean(|SHAP|) / gain importances for each GBDT ranker side by side."""
    fig, axes = plt.subplots(1, len(imps), figsize=(9 * len(imps), 9))
    axes = np.atleast_1d(axes)
    for ax, (name, d) in zip(axes, imps.items()):
        items = sorted(d.items(), key=lambda kv: kv[1], reverse=True)[:top][::-1]
        ax.barh([k for k, _ in items], [v for _, v in items], color=PALETTE.get(name.split()[0], "#4477aa"))
        ax.set_title(f"{name}: top {top} features")
        ax.set_xlabel("mean |SHAP| (normalised to 1)")
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def plot_price_alignment(price_by_seg: dict[str, dict[str, np.ndarray]], out: Path) -> Path:
    """log10(recommended price / user AOV) distribution per segment for baseline vs personalised rankers."""
    segs = list(price_by_seg)
    fig, axes = plt.subplots(1, len(segs), figsize=(4.6 * len(segs), 6.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, seg in zip(axes, segs):
        for name, vals in price_by_seg[seg].items():
            base = name == "Popularity Baseline"
            sns.kdeplot(np.log10(vals), ax=ax, label=name, color=PALETTE.get(name), lw=2.2, fill=base, **({"alpha": 0.25} if base else {}))
        ax.axvline(0, color="k", ls="--", lw=1)
        ax.set_title(seg.replace("_", " "), fontsize=13)
        ax.set_xlabel("log10(price / user AOV)")
        ax.set_xlim(-1.6, 1.6)
    axes[0].legend(fontsize=8)
    fig.suptitle("Recommended price vs user target AOV (0 = perfect alignment)", fontsize=16)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out
