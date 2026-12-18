"""Publication-grade plots saved to outputs/plots/."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import out_path

C = {"blue": "#2a6fdb", "orange": "#e4812b", "green": "#2e9e6a", "grey": "#8a8f98", "red": "#d1495b", "ink": "#222831"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
                     "axes.edgecolor": "#555", "figure.dpi": 100, "savefig.dpi": 200, "axes.titleweight": "bold", "axes.titlesize": 12})


def _save(fig, name):
    p = out_path("plots", name)
    fig.tight_layout()
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def plot_training_curves(history: dict):
    h = history["history"]
    ep = [r["epoch"] for r in h]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [r["train_loss"] for r in h], "-o", color=C["blue"], label="train")
    ax[0].plot(ep, [r["val_loss"] for r in h], "-o", color=C["orange"], label="validation")
    b = int(np.argmin([r["val_loss"] for r in h]))
    ax[0].annotate(f"best val {h[b]['val_loss']:.4f}", (ep[b], h[b]["val_loss"]), xytext=(0, 18), textcoords="offset points", ha="center", color=C["ink"],
                   arrowprops=dict(arrowstyle="-", color=C["grey"]))
    ax[0].set(title="T5-small loss", xlabel="epoch", ylabel="cross-entropy"); ax[0].set_yscale("log"); ax[0].legend()
    ax[1].plot(ep, [r["train_token_acc"] for r in h], "-o", color=C["blue"], label="train")
    ax[1].plot(ep, [r["val_token_acc"] for r in h], "-o", color=C["orange"], label="validation")
    ax[1].set(title="T5-small token accuracy", xlabel="epoch", ylabel="accuracy"); ax[1].legend()
    return _save(fig, "t5_training_curves.png")


def plot_zrr_waterfall(rf: dict):
    cur = rf["zrr_curve"]
    keys = ["baseline", "after_trie", "after_t5", "after_faiss", "after_llm"]
    labels = ["Baseline", "+ Trie/SymSpell", "+ T5-small", "+ FAISS", "+ Qwen3-VL / rules"]
    vals = [100 * cur[k] for k in keys]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(0, vals[0], color=C["grey"], width=.6)
    ax.text(0, vals[0] + 1.5, f"{vals[0]:.1f}%", ha="center", fontweight="bold")
    for i in range(1, len(vals)):
        drop = vals[i - 1] - vals[i]
        ax.bar(i, drop, bottom=vals[i], color=C["green"], width=.6)
        ax.bar(i, vals[i], color=C["blue"], width=.6, alpha=.9)
        ax.text(i, vals[i - 1] + 1.5, f"-{drop:.1f} pts", ha="center", color=C["green"], fontweight="bold") if drop >= 0.05 else None
        if vals[i] >= 10:
            ax.text(i, vals[i] / 2, f"{vals[i]:.1f}%", ha="center", color="white", fontweight="bold")
        else:  # small remainder: label above the bar, with the (tiny) drop noted beside it
            ax.text(i, vals[i] + (7 if drop >= 0.05 else 1.5), f"{vals[i]:.1f}% left", ha="center", color=C["blue"], fontweight="bold")
    ax.set_xticks(range(5), labels, rotation=10); ax.set_ylim(0, 112); ax.set_ylabel("zero-result rate (%) on failed queries")
    ax.set_title(f"Zero-result rate falls {rf['zrr_reduction_pct']:.1f}% across the cascade (n={rf['n_queries']})")
    ax.grid(axis="x", visible=False)
    return _save(fig, "zrr_reduction_waterfall.png")


def plot_latency(ac_lat: dict, stage_lat: dict):
    tiers = [("autocomplete\n(trie)", ac_lat)] + [(k, stage_lat[k]) for k in ("trie", "t5", "faiss", "llm") if k in stage_lat]
    names = [t[0] if "\n" in t[0] else {"trie": "Tier2 trie", "t5": "Tier2 T5", "faiss": "Tier2 FAISS", "llm": "Tier2 LLM/rules"}[t[0]] for t in tiers]
    x = np.arange(len(tiers)); w = .26
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for j, (p, col) in enumerate((("p50", C["blue"]), ("p95", C["orange"]), ("p99", C["red"]))):
        v = [t[1][p] for t in tiers]
        b = ax.bar(x + (j - 1) * w, v, w, label=p, color=col)
        for r, val in zip(b, v):
            ax.text(r.get_x() + r.get_width() / 2, val * 1.1, f"{val:.2f}" if val < 10 else f"{val:.0f}", ha="center", fontsize=8)
    ax.set_yscale("log"); ax.set_xticks(x, names); ax.set_ylabel("latency (ms, log scale)"); ax.legend(title="percentile")
    ax.set_title("Latency percentiles per tier (cascade stages include candidate validation)")
    return _save(fig, "latency_percentiles.png")


def plot_drift(acc: np.ndarray, rej: np.ndarray, thr: float):
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    bins = np.linspace(min(0.3, float(np.min(np.r_[acc, rej])) if len(acc) + len(rej) else 0.3), 1.0, 45)
    ax.hist(rej, bins=bins, color=C["red"], alpha=.75, label=f"rejected candidates (n={len(rej)})")
    ax.hist(acc, bins=bins, color=C["green"], alpha=.8, label=f"accepted candidates (n={len(acc)})")
    ax.axvline(thr, color=C["ink"], ls="--", lw=1.8); ax.text(thr + .005, ax.get_ylim()[1] * .92, f"guardrail = {thr:.2f}", color=C["ink"])
    ax.set(title="Semantic drift: cosine(original, candidate)", xlabel="cosine similarity (BGE-small)", ylabel="candidates"); ax.legend(loc="upper left")
    return _save(fig, "semantic_drift_histogram.png")


def make_all_plots() -> list:
    rep = json.loads(out_path("metrics", "evaluation_report.json").read_text(encoding="utf-8"))
    hist = json.loads(out_path("metrics", "t5_training_history.json").read_text(encoding="utf-8"))
    acc = np.load(out_path("metrics", "_cand_sims_acc.npy")); rej = np.load(out_path("metrics", "_cand_sims_rej.npy"))
    return [plot_training_curves(hist), plot_zrr_waterfall(rep["reformulation"]),
            plot_latency(rep["autocomplete"]["latency_ms"], rep["stage_latency_ms"]),
            plot_drift(acc, rej, rep["reformulation"]["semantic_drift"]["guardrail_threshold"])]
