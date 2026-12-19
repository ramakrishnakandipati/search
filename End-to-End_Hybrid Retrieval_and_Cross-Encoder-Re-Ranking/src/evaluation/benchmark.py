"""LTR training, 5-way ablation, latency percentiles, PyTorch-vs-ONNX GPU benchmark, plots."""
from __future__ import annotations
import json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ..config import Paths, get_device
from ..data_generator import generate_queries
from ..logger import get_logger
from ..reranking.cross_encoder import OnnxCrossEncoderRunner
from ..reranking.ltr_meta_ranker import LTRMetaRanker, build_features
from .metrics import mrr_at_k, ndcg_at_k, percentiles, recall_at_k

log = get_logger()
STRATS = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce", "hybrid_ce_bypass", "hybrid_ce_ltr"]
LABEL = {"bm25_only": "BM25", "dense_only": "Dense", "hybrid_rrf": "Hybrid RRF", "hybrid_ce": "Hybrid + CE",
         "hybrid_ce_bypass": "Hybrid + CE (bypass)", "hybrid_ce_ltr": "Hybrid + CE + LTR"}
COL = {"bm25_only": "#8c8c8c", "dense_only": "#56b4e9", "hybrid_rrf": "#0072b2", "hybrid_ce": "#009e73", "hybrid_ce_bypass": "#7fcdbb", "hybrid_ce_ltr": "#d55e00"}
STAGE_COL = {"stage1_bm25_ms": "#8c8c8c", "stage1_dense_ms": "#56b4e9", "stage2_rrf_ms": "#0072b2", "stage3_ce_ms": "#009e73", "stage3_ltr_ms": "#d55e00"}


def _style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True)


def business_weight(docs: pd.DataFrame) -> dict:
    """b in [0,1] = mean percentile of margin and ctr*cvr; gain multiplier = 1 + b (synthetic business value)."""
    b = 0.5 * docs.profit_margin.rank(pct=True) + 0.5 * (docs.ctr_30d * docs.cvr_30d).rank(pct=True)
    return {int(i): float(1 + v) for i, v in zip(docs.doc_id, b)}


def _ltr_label(rel, w):  # graded relevance, with a bonus for high-business-value perfect matches
    g = {0: 0, 1: 1, 2: 2, 3: 3}[rel]
    return g * 2 + (1 if g == 3 and w > 1.5 else 0)


def train_meta_ranker(engine, n_queries: int = 150, seed: int = 42, eval_queries=None) -> dict:
    """Train Stage 3b on queries disjoint from the eval set (different seed, eval query texts removed)."""
    banned = {q["query"] for q in (eval_queries or [])}
    qs = [q for q in generate_queries(engine.docs, n_queries * 2, seed + 777) if q["query"] not in banned][:n_queries]
    w = business_weight(engine.docs); Xs, ys = [], []
    for q in qs:
        r = engine._run(q["query"], 100, 20, 60, q["filters"], False, False, False, False)
        c = r["cands"]
        if not c: continue
        logit, prob = engine.ce.score_prob(q["query"], [engine.docs.at[x["doc_id"], "text"] for x in c])
        for x, l, p in zip(c, logit, prob): x["ce_logit"], x["ce_prob"] = float(l), float(p)
        Xs.append(build_features(q["query"], c, engine.docs))
        ys.append(np.array([_ltr_label(q["rels"].get(x["doc_id"], 0), w[x["doc_id"]]) for x in c]))
    ltr = LTRMetaRanker(); info = ltr.train(Xs, ys)
    ltr.save(engine.paths.models / "lgbm_meta_ranker.txt"); engine.paths.snapshot(engine.paths.models / "lgbm_meta_ranker.txt")
    with open(engine.paths.data / "ltr_train_qrels.jsonl", "w", encoding="utf-8") as f:
        for q in qs: f.write(json.dumps(q) + "\n")
    engine.ltr = ltr
    return info


def _compose(top, fused_ids):  # reranked head + remaining fused tail (keeps Recall@100 well-defined)
    seen = set(top); return list(top) + [d for d in fused_ids if d not in seen]


def run_ablation(engine, queries, k_top=20, warmup=3) -> dict:
    w = business_weight(engine.docs)
    for q in queries[:warmup]: engine.search(q["query"], filters=q["filters"], use_ltr_meta_ranker=True)
    per = {s: [] for s in STRATS}; lat = {s: {} for s in ("bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce", "hybrid_ce_ltr")}
    shifts = []; bypassed = 0; byp_flags = []; stage_ms = {k: [] for k in STAGE_COL}; e2e = []
    for q in queries:
        t0 = time.perf_counter()
        r = engine._run(q["query"], 100, k_top, 60, q["filters"], True, False, False, False)
        e2e.append((time.perf_counter() - t0) * 1e3)
        for k in stage_ms: stage_ms[k].append(r["T"].get(k, 0.0))
        fused_ids = [d for d, _ in r["fused"]]; c = r["cands"]
        ce_top = [x["doc_id"] for x in sorted(c, key=lambda x: -x["ce_logit"])]
        rank = {"bm25_only": [d for d, _ in r["bm25"]], "dense_only": [d for d, _ in r["dense"]], "hybrid_rrf": fused_ids,
                "hybrid_ce": _compose(ce_top, fused_ids)}
        rank["hybrid_ce_ltr"] = _compose([x["doc_id"] for x in sorted(c, key=lambda x: -x["ltr_score"])], fused_ids) if r["ltr_applied"] else rank["hybrid_ce"]
        # dynamic bypass variant: skip CE when the detector fires (decision computed with bypass enabled)
        from ..retrieval.fusion import decide_bypass
        sku = [d for d in engine.retriever.exact_sku_docs(q["query"])]
        dec = decide_bypass(r["fused"], bool(sku), engine.cfg["bypass_margin_threshold"], True)
        pinned = sorted(fused_ids, key=lambda d: d not in sku) if dec.reason == "exact_sku" else fused_ids
        rank["hybrid_ce_bypass"] = pinned if dec.bypass else rank["hybrid_ce"]; bypassed += dec.bypass; byp_flags.append(dec.bypass)
        for s in STRATS:
            rk, rels = rank[s], q["rels"]
            per[s].append({"qid": q["qid"], "type": q["type"], "recall@20": recall_at_k(rk, rels, 20), "recall@100": recall_at_k(rk, rels, 100),
                           "mrr@10": mrr_at_k(rk, rels, 10), "ndcg@10": ndcg_at_k(rk, rels, 10), "biz_ndcg@10": ndcg_at_k(rk, rels, 10, w)})
        rrf_rank = {d: i + 1 for i, d in enumerate(fused_ids[:k_top])}
        for i, d in enumerate(ce_top, 1): shifts.append({"qid": q["qid"], "doc_id": d, "rrf_rank": rrf_rank[d], "ce_rank": i, "rel": q["rels"].get(d, 0)})
    cols = ["recall@20", "recall@100", "mrr@10", "ndcg@10", "biz_ndcg@10"]
    overall = {s: {m: float(np.mean([x[m] for x in per[s]])) for m in cols} for s in STRATS}
    by_type = {s: pd.DataFrame(per[s]).groupby("type")[cols].mean().round(4).to_dict("index") for s in STRATS}
    bm, de = np.array(stage_ms["stage1_bm25_ms"]), np.array(stage_ms["stage1_dense_ms"])
    rrf, ce, lt = np.array(stage_ms["stage2_rrf_ms"]), np.array(stage_ms["stage3_ce_ms"]), np.array(stage_ms["stage3_ltr_ms"])
    strat_ms = {"bm25_only": bm, "dense_only": de, "hybrid_rrf": np.maximum(bm, de) + rrf, "hybrid_ce": np.maximum(bm, de) + rrf + ce,
                "hybrid_ce_ltr": np.maximum(bm, de) + rrf + ce + lt}
    strat_ms["hybrid_ce_bypass"] = np.where(np.array(byp_flags), strat_ms["hybrid_rrf"], strat_ms["hybrid_ce"])  # CE skipped when bypassed
    latency = {"per_stage_ms": {k: percentiles(v) for k, v in stage_ms.items()}, "per_strategy_ms": {s: percentiles(v) for s, v in strat_ms.items()},
               "measured_end_to_end_ms": percentiles(e2e), "stage1_note": "hybrid wall time = max(bm25, dense) because Stage 1 runs in parallel"}
    return {"overall": overall, "by_type": by_type, "latency": latency, "shifts": shifts, "bypass_rate": bypassed / len(queries), "per_query": per,
            "n_queries": len(queries)}


def benchmark_onnx(engine, queries, batch_sizes=(8, 20, 64), iters=25) -> dict:
    ce = engine.ce; paths = engine.paths
    info = ce.export_to_onnx(paths.models / "cross_encoder.onnx")
    engine._onnx = None; runner = OnnxCrossEncoderRunner(paths.models / "cross_encoder.onnx", ce.name)
    docs = engine.docs.text.tolist(); q = queries[0]["query"]; out = {"export": info, "providers": runner.providers, "batches": {}}
    a, b = ce.score(q, docs[:20]), runner.score(q, docs[:20]); out["max_abs_logit_diff"] = float(np.abs(a - b).max())
    for bs in batch_sizes:
        sub = docs[:bs]; res = {}
        for name, fn in (("pytorch", ce.score), ("onnx", runner.score)):
            fn.__call__(q, sub)
            ts = []
            for _ in range(iters):
                t = time.perf_counter(); fn(q, sub)
                if get_device().cuda: __import__("torch").cuda.synchronize()
                ts.append((time.perf_counter() - t) * 1e3)
            p = percentiles(ts); res[name] = {**p, "qps_pairs": bs / (p["p50"] / 1e3)}
        out["batches"][str(bs)] = res
    return out


def plots(paths: Paths, ab: dict, onnx: dict | None):
    ov, lat = ab["overall"], ab["latency"]
    # 1 grouped bars
    fig, ax = plt.subplots(figsize=(11, 5.2)); mets = ["recall@20", "recall@100", "mrr@10", "ndcg@10"]; wd = .13
    for i, s in enumerate(STRATS):
        xs = np.arange(len(mets)) + (i - 2.5) * wd; v = [ov[s][m] for m in mets]
        ax.bar(xs, v, wd, color=COL[s], label=LABEL[s])
        for x, y in zip(xs, v): ax.text(x, y + .008, f"{y:.2f}", ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(range(len(mets))); ax.set_xticklabels(["Recall@20", "Recall@100", "MRR@10", "NDCG@10"]); ax.set_ylim(0, 1.12)
    ax.set_title(f"Retrieval and re-ranking quality by stage ({ab['n_queries']} queries)", loc="left", fontweight="bold")
    ax.legend(ncol=3, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.08)); _style(ax)
    fig.tight_layout(); fig.savefig(paths.plots / "stage_recall_ndcg_comparison.png", dpi=200); plt.close(fig)
    # 2 stacked latency (p50 per stage composing each strategy)
    ps = {k: v["p50"] for k, v in lat["per_stage_ms"].items()}
    comp = {"bm25_only": ["stage1_bm25_ms"], "dense_only": ["stage1_dense_ms"], "hybrid_rrf": ["stage1_bm25_ms", "stage1_dense_ms", "stage2_rrf_ms"],
            "hybrid_ce": ["stage1_bm25_ms", "stage1_dense_ms", "stage2_rrf_ms", "stage3_ce_ms"],
            "hybrid_ce_ltr": ["stage1_bm25_ms", "stage1_dense_ms", "stage2_rrf_ms", "stage3_ce_ms", "stage3_ltr_ms"]}
    fig, ax = plt.subplots(figsize=(10, 5)); names = list(comp); bot = np.zeros(len(names))
    nice = {"stage1_bm25_ms": "Stage 1 Lexical (BM25)", "stage1_dense_ms": "Stage 1 Dense (BGE+FAISS)", "stage2_rrf_ms": "Stage 2 RRF", "stage3_ce_ms": "Stage 3 Cross-Encoder", "stage3_ltr_ms": "Stage 3b LTR"}
    for st in STAGE_COL:
        v = np.array([ps[st] if st in comp[n] else 0 for n in names]); ax.bar([LABEL[n] for n in names], v, bottom=bot, color=STAGE_COL[st], label=nice[st]); bot += v
    for i, t in enumerate(bot): ax.text(i, t + max(bot) * .01, f"{t:.1f} ms", ha="center", fontsize=8)
    ax.set_ylabel("p50 latency (ms), stages summed (Stage 1 runs in parallel in production)"); ax.set_title("Latency breakdown by stage", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8); _style(ax); fig.tight_layout(); fig.savefig(paths.plots / "latency_breakdown_stacked.png", dpi=200); plt.close(fig)
    # 3 rank shift: scatter + slopegraph of the most-moved query
    sh = pd.DataFrame(ab["shifts"]); fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    rng = np.random.default_rng(0)
    for rel, c, lab in ((3, "#009e73", "relevant (grade 3)"), (1, "#e69f00", "hard negative (grade 1)"), (0, "#999999", "irrelevant")):
        d = sh[sh.rel == rel]; a1.scatter(d.rrf_rank + rng.normal(0, .12, len(d)), d.ce_rank + rng.normal(0, .12, len(d)), s=14, alpha=.55, color=c, label=lab, lw=0)
    a1.plot([1, 20], [1, 20], color="k", lw=.8, ls="--"); a1.invert_yaxis(); a1.set_xlabel("RRF rank"); a1.set_ylabel("Cross-Encoder rank")
    a1.set_title("Below diagonal-to-top = promoted by CE", loc="left", fontsize=10, fontweight="bold"); a1.legend(frameon=False, fontsize=8); _style(a1)
    sh["mv"] = (sh.rrf_rank - sh.ce_rank).abs(); qid = sh.groupby("qid").mv.sum().idxmax(); d = sh[sh.qid == qid].sort_values("ce_rank").head(10)
    for _, r in d.iterrows():
        c = "#009e73" if r.rel == 3 else "#999999"; a2.plot([0, 1], [r.rrf_rank, r.ce_rank], color=c, lw=1.6 if r.rel == 3 else 1, marker="o", ms=4)
        a2.text(-.03, r.rrf_rank, f"#{int(r.rrf_rank)}", ha="right", va="center", fontsize=8); a2.text(1.03, r.ce_rank, f"#{int(r.ce_rank)}", ha="left", va="center", fontsize=8)
    a2.invert_yaxis(); a2.set_xticks([0, 1]); a2.set_xticklabels(["RRF", "Cross-Encoder"]); a2.set_xlim(-.2, 1.2); a2.set_title(f"Slopegraph: {qid} (green = relevant)", loc="left", fontsize=10, fontweight="bold")
    for s in a2.spines.values(): s.set_visible(False)
    a2.set_yticks([]); fig.suptitle("Rank promotion and demotion: RRF to Cross-Encoder", x=.01, ha="left", fontweight="bold"); fig.tight_layout(); fig.savefig(paths.plots / "rrf_vs_ce_rank_shift.png", dpi=200); plt.close(fig)
    # 4 onnx vs pytorch
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6))
    if onnx:
        bs = list(onnx["batches"]); x = np.arange(len(bs)); wd = .36
        for ax_, key, ttl in ((a1, "p50", "Latency p50 per batch (ms, lower is better)"), (a2, "qps_pairs", "Throughput (pairs/s, higher is better)")):
            for j, (n, c) in enumerate((("pytorch", "#0072b2"), ("onnx", "#d55e00"))):
                v = [onnx["batches"][b][n][key] for b in bs]; ax_.bar(x + (j - .5) * wd, v, wd, color=c, label=n.upper() if n == "onnx" else "PyTorch FP16")
                for xi, yi in zip(x + (j - .5) * wd, v): ax_.text(xi, yi, f"{yi:.0f}" if key == "qps_pairs" else f"{yi:.1f}", ha="center", va="bottom", fontsize=8)
            ax_.set_xticks(x); ax_.set_xticklabels([f"batch {b}" for b in bs]); ax_.set_title(ttl, loc="left", fontsize=10, fontweight="bold"); _style(ax_)
        a1.legend(frameon=False, fontsize=8); fig.suptitle(f"Cross-Encoder on GPU: ONNX Runtime ({'/'.join(p.replace('ExecutionProvider','') for p in onnx['providers'])}) vs PyTorch", x=.01, ha="left", fontweight="bold")
    else:
        a1.text(.5, .5, "ONNX benchmark skipped", ha="center"); a2.axis("off")
    fig.tight_layout(); fig.savefig(paths.plots / "onnx_vs_pytorch_throughput.png", dpi=200); plt.close(fig)


def save_metrics(paths: Paths, ab: dict, onnx: dict | None, meta: dict):
    slim = {k: v for k, v in ab.items() if k not in ("shifts", "per_query")}
    paths.write_json(paths.metrics / "eval_metrics.json", {**meta, **{k: slim[k] for k in ("overall", "by_type", "bypass_rate", "n_queries")}})
    rows = [{"strategy": s, **m} for s, m in ab["overall"].items()]
    pd.DataFrame(rows).round(4).to_csv(paths.metrics / "eval_metrics.csv", index=False); paths.snapshot(paths.metrics / "eval_metrics.csv")
    paths.write_json(paths.metrics / "latency_benchmark.json", {**ab["latency"], "onnx_vs_pytorch": onnx})


def run_benchmark(engine, queries, with_onnx=True) -> dict:
    paths = engine.paths
    onnx = None
    if with_onnx:
        try: onnx = benchmark_onnx(engine, queries)
        except Exception as e: log.warning("ONNX benchmark failed: %s", e)
    ab = run_ablation(engine, queries)
    meta = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "num_docs": len(engine.docs), "cross_encoder": engine.ce.name,
            "bi_encoder": engine.retriever.encoder.name, "faiss_gpu": engine.retriever.dense.gpu, "ltr_trained": engine.ltr is not None,
            "query_filters_applied": True, "device": get_device().info()}
    save_metrics(paths, ab, onnx, meta); plots(paths, ab, onnx)
    return {"ablation": ab, "onnx": onnx}
