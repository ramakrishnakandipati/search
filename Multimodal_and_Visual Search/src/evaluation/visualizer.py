"""High-DPI evaluation plots + 2D latent-space projection (UMAP, PCA fallback)."""
from __future__ import annotations
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from config.settings import get_settings
from src.utils.logger import get_logger

log = get_logger("viz")
PAL = ["#2f6fdb", "#e0683a", "#2a9d6f", "#8b5cd6", "#d4a017", "#d6457a", "#5a6b7b"]
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.25, "figure.dpi": 100})


def project_2d(X: np.ndarray, seed: int = 42):
    """Returns (coords, transform_fn, method)."""
    try:
        import umap
        r = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine", random_state=seed)
        C = r.fit_transform(X)
        return C, (lambda Z: r.transform(np.atleast_2d(Z))), "UMAP"
    except Exception as e:
        log.warning("UMAP unavailable (%s); PCA", e)
        from sklearn.decomposition import PCA
        p = PCA(2, random_state=seed).fit(X)
        return p.transform(X), (lambda Z: p.transform(np.atleast_2d(Z))), "PCA"


def plot_recall(summary: dict):
    s = get_settings()
    cfgs, labels = [], []
    for m, k in summary["encoders"].items():
        for kind, v in k.items():
            cfgs.append(v); labels.append(f"{m}\n{kind.replace('_', '→').replace('→to→', '→')}")
    for m, v in summary["fusion"].items():
        cfgs.append(v); labels.append(f"composed\n{m}")
    fig, ax = plt.subplots(figsize=(max(9, len(cfgs) * 1.1), 4.6))
    w = 0.26
    for j, kk in enumerate(["recall@1", "recall@5", "recall@10"]):
        ax.bar(np.arange(len(cfgs)) + (j - 1) * w, [c[kk] for c in cfgs], w, label=kk.replace("recall", "Recall"), color=PAL[j])
    ax.set_xticks(range(len(cfgs))); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 1.05)
    ax.set_ylabel("hit-rate"); ax.set_title("Recall@K by encoder / fusion mode (120 synthetic benchmark queries)")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    fig.tight_layout(); fig.savefig(s.plots_dir / "recall_at_k.png", dpi=200); plt.close(fig)


def plot_latency(summary: dict, stage_ms: dict):
    s = get_settings()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    names, p50, p95 = [], [], []
    for m, k in summary["encoders"].items():
        for kind, v in k.items():
            names.append(f"{m}:{kind[:3]}"); p50.append(v["latency_p50_ms"]); p95.append(v["latency_p95_ms"])
    for m, v in summary["fusion"].items():
        names.append(m.replace("_no_hard_filters", "\n(no filt)")); p50.append(v["latency_p50_ms"]); p95.append(v["latency_p95_ms"])
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, p50, 0.4, label="p50", color=PAL[0]); axes[0].bar(x + 0.2, p95, 0.4, label="p95", color=PAL[1])
    axes[0].set_yscale("log"); axes[0].set_xticks(x); axes[0].set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    axes[0].set_ylabel("ms (log)"); axes[0].set_title("End-to-end latency"); axes[0].legend(frameon=False)
    bottom = np.zeros(len(stage_ms))
    stages = sorted({k for d in stage_ms.values() for k in d if k != "total"})
    for j, st in enumerate(stages):
        vals = np.array([d.get(st, 0) for d in stage_ms.values()])
        axes[1].bar(list(stage_ms), vals, bottom=bottom, label=st, color=PAL[j % len(PAL)]); bottom += vals
    axes[1].set_title("Stage breakdown (mean ms per composed query)"); axes[1].legend(frameon=False, fontsize=8)
    axes[1].tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig(s.plots_dir / "latency_breakdown.png", dpi=200); plt.close(fig)


def plot_training():
    s = get_settings()
    p = s.models_dir / "model_metadata.json"
    if not p.exists():
        return
    h = json.loads(p.read_text())["history"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(h["train_loss"], label="train", color=PAL[0]); ax[0].plot(h["val_loss"], label="val", color=PAL[1])
    ax[0].set_title("CombinerNet InfoNCE loss"); ax[0].set_xlabel("epoch"); ax[0].legend(frameon=False)
    ax[1].plot(h["val_top1"], color=PAL[2]); ax[1].set_title("Validation top-1 (catalog pool)"); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(s.plots_dir / "training_loss.png", dpi=200); plt.close(fig)


def plot_latent(vecs: np.ndarray, meta, extra: dict | None = None):
    """extra: {label: vec} points projected through the fitted reducer (query, fused...)."""
    s = get_settings()
    C, tr, method = project_2d(vecs)
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    for j, c in enumerate(sorted(meta.category.unique())):
        m = (meta.category == c).values
        ax.scatter(C[m, 0], C[m, 1], s=14, alpha=0.75, label=c, color=PAL[j % len(PAL)])
    for j, (lab, v) in enumerate((extra or {}).items()):
        p = tr(v)[0]
        ax.scatter(*p, s=150, marker=["*", "X", "P"][j % 3], color="black", zorder=5)
        ax.annotate(lab, p, xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.set_title(f"SigLIP catalog embeddings – {method} projection"); ax.legend(frameon=False, fontsize=8, markerscale=1.5)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(s.plots_dir / "latent_space_umap.png", dpi=200); plt.close(fig)


def plot_flows(rep: dict):
    """Overview: retrieval funnel (ANN recall@50 -> R@10 -> R@1) and per-stage p50 latency for every flow."""
    s = get_settings()
    ov = [o for o in rep["overall"]]
    ids = [o["flow"] for o in ov]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    w = 0.26
    for j, (k, lab) in enumerate([("candidate_recall_at_50", "ANN candidate recall@50"), ("recall@10", "final Recall@10"), ("recall@1", "final Recall@1")]):
        ax[0].bar(np.arange(len(ids)) + (j - 1) * w, [o[k] or 0 for o in ov], w, label=lab, color=PAL[j])
    ax[0].set_xticks(range(len(ids))); ax[0].set_xticklabels([f"{o['flow']}" for o in ov]); ax[0].set_ylim(0, 1.05)
    ax[0].set_ylim(0, 1.22); ax[0].set_title("Retrieval funnel per flow"); ax[0].legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    flows = {f["id"]: f for f in rep["flows"] if f.get("stage_metrics")}
    stage_names = ["encode", "reason / fuse / persist", "ANN", "filters", "re-rank / retrieve"]
    bottom = np.zeros(len(ids))
    for j in range(5):
        vals = []
        for i in ids:
            sm = flows[i]["stage_metrics"]
            if i == "G":
                vals.append([sm[0]["p50_ms"], sm[1]["p50_ms"], sm[2]["p50_ms"], 0, sm[3]["p50_ms"]][j])
            elif len(sm) == 5:
                vals.append(sm[j]["p50_ms"])
            else:  # 4-stage simple flows: encode, ANN, filters, rerank
                vals.append([sm[0]["p50_ms"], 0, sm[1]["p50_ms"], sm[2]["p50_ms"], sm[3]["p50_ms"]][j])
        ax[1].bar(ids, vals, bottom=bottom, label=stage_names[j], color=PAL[j % len(PAL)]); bottom += np.array(vals)
    ax[1].set_yscale("symlog", linthresh=10); ax[1].set_title("Stage p50 latency (ms, symlog)"); ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("End-to-end flows overview (synthetic catalog)", y=1.0)
    fig.tight_layout(); fig.savefig(s.plots_dir / "flows_overview.png", dpi=200); plt.close(fig)
