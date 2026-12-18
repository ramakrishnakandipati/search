"""End-to-end training + evaluation orchestration used by scripts/run_e2e_pipeline.py."""
from __future__ import annotations

import json
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data.feature_pipeline import FeatureBuilder, build_offline_rows, session_vectors
from .data.synthetic_generator import CAT_NAMES, SEGMENTS, generate_all, load_data
from .evaluation import visualizer as viz
from .evaluation.metrics import evaluate_ranking, exposure_counts, gini, group_bounds, topk_rows
from .models.dcn_v2 import DCNv2Ranker, build_dcn_data
from .models.ensemble import ensemble
from .models.lgbm_ranker import LGBMRankerModel
from .models.xgb_ranker import XGBRankerModel
from .retrieval.encoder import Encoder
from .retrieval.hybrid_retriever import HybridRetriever
from .utils.config import path
from .utils.gpu_utils import get_device, log_gpu
from .utils.logger import get_logger
from .utils.seed import seed_everything

log = get_logger("pipeline")


def _add_pos(X: np.ndarray, pos: np.ndarray | None, value: int | None = None) -> np.ndarray:
    """Append the display_position column (real positions or a constant clamp value)."""
    col = np.full(len(X), value, np.float32) if value is not None else pos.astype(np.float32)
    return np.hstack([X, col[:, None]])


def _split(name: str, d: dict[str, Any], retr: HybridRetriever, fb: FeatureBuilder, loo: bool) -> dict[str, Any]:
    q = d["queries"][d["queries"]["split"] == name].reset_index(drop=True)
    rows = build_offline_rows(q, d["impressions"], retr, fb, d["queries"], d["impressions"])
    X = fb.transform(rows, loo=loo)
    q_emb = np.stack([retr.score_query(t)["q_emb"] for t in q["query_text"]])
    s_emb = session_vectors(rows["sess_clicks"], d["emb"])
    return {"q": q, "rows": rows, "X": X, "q_emb": q_emb, "s_emb": s_emb, "bounds": group_bounds(rows["query_id"])}


def _importance_from_contrib(c: np.ndarray, names: list[str]) -> dict[str, float]:
    m = np.abs(c).mean(0)
    m = m / max(m.sum(), 1e-12)
    return dict(zip(names, map(float, m)))


def run_pipeline(cfg: dict[str, Any], skip_data: bool = False, data_only: bool = False) -> dict[str, Any]:
    """Generate data -> index -> features -> train XGB/LGBM/DCN-v2 -> evaluate -> plots/metrics -> latency."""
    t_start = time.time()
    seed_everything(cfg["seed"])
    gpu = log_gpu("start")
    mdir, met_dir, plot_dir = path(cfg, "models"), path(cfg, "metrics"), path(cfg, "plots")
    enc = Encoder(cfg)
    if skip_data and (path(cfg, "data") / "queries.parquet").exists():
        d = load_data(cfg)
        enc.load_fallback(path(cfg, "data") / "encoder_fallback.joblib")
        log.info("Loaded existing dataset")
        stats = {"n_items": len(d["items"]), "n_queries": len(d["queries"]), "n_impressions": len(d["impressions"])}
    else:
        d = generate_all(cfg, enc)
        stats = d["stats"]
    if data_only:
        return {"stats": stats}
    items, users, emb = d["items"], d["users"], d["emb"]
    n_items = len(items)

    # ---- Stage 1: index -------------------------------------------------------------------------
    retr = HybridRetriever(cfg, items, emb, enc)
    retr.save(mdir / "hybrid_index")

    # ---- Stage 2: features ------------------------------------------------------------------------
    t0 = time.time()
    fb = FeatureBuilder(cfg, items, users, emb)
    tr_q = d["queries"][d["queries"]["split"] == "train"]
    tr_imps = d["impressions"][d["impressions"]["query_id"].isin(tr_q["query_id"])]
    fb.fit_item_stats(tr_imps)
    fb.fit_user_cat_history(tr_q, tr_imps)
    S = {n: _split(n, d, retr, fb, loo=(n == "train")) for n in ("train", "val", "test")}
    fb.fit_scaler(S["train"]["X"])
    fb.save(mdir / "feature_scaler.joblib")
    json.dump(fb.names, open(mdir / "feature_names.json", "w"))
    log.info(f"Features built in {time.time() - t0:.1f}s: " + ", ".join(f"{k}={v['X'].shape}" for k, v in S.items()))

    use_pos = cfg["position_bias"]["use_position_feature"]
    inf_pos = cfg["position_bias"]["inference_position"]

    def gb(s: dict, mode: str):
        """GBDT matrix: mode in {none, clamp, actual}."""
        X = s["X"]
        if mode == "none":
            return X
        return _add_pos(X, s["rows"]["position"]) if mode == "actual" else _add_pos(X, None, inf_pos)

    names_pos = fb.names + ["display_position"]
    # ---- Stage 3: train GBDTs ---------------------------------------------------------------------
    tr, va, te = S["train"], S["val"], S["test"]
    y, qid = tr["rows"]["label"], tr["rows"]["query_id"]
    yv, qidv = va["rows"]["label"], va["rows"]["query_id"]
    # early stopping uses real positions on val (labels were generated under those positions)
    xgb_m = XGBRankerModel(cfg).fit(gb(tr, "actual"), y, qid, gb(va, "actual"), yv, qidv, names_pos)
    xgb_m.save(mdir / "xgb_ranker.json")
    lgb_m = LGBMRankerModel(cfg).fit(gb(tr, "actual"), y, qid, gb(va, "actual"), yv, qidv, names_pos)
    lgb_m.save(mdir / "lgbm_ranker.txt")

    # ---- Stage 3: DCN-v2 -------------------------------------------------------------------------
    item_cat = items["category_id"].to_numpy()

    device = get_device(cfg["gpu"]["use_cuda"])
    D = {k: build_dcn_data(fb.scale(v["X"]), v["rows"], item_cat, v["q_emb"], v["s_emb"], device) for k, v in S.items()}
    mk = lambda **kw: DCNv2Ranker(cfg, len(fb.names), len(users), len(CAT_NAMES), emb, **kw)  # noqa: E731
    dcn = mk().fit(D["train"], D["val"])                              # list-wise + position mitigation
    dcn.save(mdir / "dcn_v2.pt")
    dcn_bce = mk(loss="bce").fit(D["train"], D["val"])                # point-wise comparison
    dcn_bce.save(mdir / "dcn_v2_bce.pt")
    dcn_naive = mk(use_position=False).fit(D["train"], D["val"])      # ablation: no position handling
    log_gpu("after-dcn")

    # ---- Evaluation ------------------------------------------------------------------------------
    rows = te["rows"]
    price, aov = items["price"].to_numpy(), users["aov"].to_numpy()
    sc: dict[str, np.ndarray] = {
        "Popularity Baseline": rows["item_idx"].astype(float) * 0 + items["historical_popularity_score"].to_numpy()[rows["item_idx"]],
        "Hybrid Retrieval (RRF)": rows["rrf"].astype(float),
        "LightGBM": lgb_m.predict(gb(te, "clamp")),
        "XGBoost": xgb_m.predict(gb(te, "clamp")),
        "DCN-v2": dcn.predict(D["test"]),
    }
    sc["Ensemble"] = ensemble([sc["LightGBM"], sc["XGBoost"], sc["DCN-v2"]], te["bounds"])
    results = {k: evaluate_ranking(v, rows, n_items, price, aov) for k, v in sc.items()}
    extra = {"DCN-v2 (point-wise BCE)": dcn_bce.predict(D["test"])}
    for k, v in extra.items():
        results[k] = evaluate_ranking(v, rows, n_items, price, aov)
    for k, r in results.items():
        log.info(f"{k:26s} ndcg@10 logged={r['ndcg@10']:.4f} true={r['ndcg@10_true']:.4f} gini={r['popularity_gini']:.3f} "
                 f"cov={r['catalog_coverage']:.3f} price_err={r['price_alignment_error']:.3f}")

    # Position-bias ablation (unbiased true NDCG)
    xgb_naive = XGBRankerModel(cfg).fit(gb(tr, "none"), y, qid, gb(va, "none"), yv, qidv, fb.names)
    abl = {
        "XGBoost - no position handling": evaluate_ranking(xgb_naive.predict(gb(te, "none")), rows, n_items, price, aov),
        "XGBoost - position feature, clamped to 1 (ON)": results["XGBoost"],
        "XGBoost - position feature, real positions at inference": evaluate_ranking(xgb_m.predict(gb(te, "actual")), rows, n_items, price, aov),
        "DCN-v2 - no position handling": evaluate_ranking(dcn_naive.predict(D["test"]), rows, n_items, price, aov),
        "DCN-v2 - position embedding, clamped to 1 (ON)": results["DCN-v2"],
        "DCN-v2 - position embedding, real positions at inference": evaluate_ranking(dcn.predict(D["test"], "actual"), rows, n_items, price, aov),
    }
    json.dump(abl, open(met_dir / "position_ablation.json", "w"), indent=2)

    # ---- Metrics files -----------------------------------------------------------------------------
    out = {"models": results, "n_test_queries": int(len(te["q"])), "dataset": stats, "gpu": gpu,
           "lightgbm_device": lgb_m.device, "xgboost_device": xgb_m.device,
           "dcn_best_epoch": int(max(dcn.history, key=lambda r: r["val_ndcg@10"])["epoch"]),
           "embedding_model": enc.name}
    json.dump(out, open(met_dir / "model_comparison.json", "w"), indent=2, default=float)
    pd.DataFrame(results).T.rename_axis("model").reset_index().to_csv(met_dir / "model_comparison.csv", index=False)
    json.dump({"dcn_v2": dcn.history, "dcn_v2_bce": dcn_bce.history, "dcn_v2_no_position": dcn_naive.history},
              open(met_dir / "dcn_history.json", "w"), indent=2)

    # ---- Importances + plots -------------------------------------------------------------------------
    sample = np.random.default_rng(0).choice(len(va["X"]), size=min(6000, len(va["X"])), replace=False)
    Xv = gb(va, "clamp")[sample]
    imp = {"XGBoost": _importance_from_contrib(xgb_m.contributions(Xv), names_pos),
           "LightGBM": _importance_from_contrib(lgb_m.contributions(Xv), names_pos)}
    json.dump({"shap_mean_abs": imp, "gain": {"XGBoost": xgb_m.importances(), "LightGBM": lgb_m.importances()}},
              open(met_dir / "feature_importance.json", "w"), indent=2)

    plots = {}
    show = ["Popularity Baseline", "Hybrid Retrieval (RRF)", "LightGBM", "XGBoost", "DCN-v2"]
    plots["ndcg_comparison.png"] = viz.plot_ndcg_comparison({k: results[k] for k in show + ["Ensemble"]}, plot_dir / "ndcg_comparison.png")
    expo = {k: exposure_counts(sc[k], rows, n_items) for k in show}
    plots["popularity_bias_curve.png"] = viz.plot_popularity_bias(expo, {k: gini(v) for k, v in expo.items()}, plot_dir / "popularity_bias_curve.png")
    plots["dcn_training_curves.png"] = viz.plot_dcn_training({"List-wise (LambdaLoss)": dcn.history, "Point-wise (BCE)": dcn_bce.history},
                                                             plot_dir / "dcn_training_curves.png")
    plots["feature_importance.png"] = viz.plot_feature_importance({"XGBoost (SHAP)": imp["XGBoost"], "LightGBM (SHAP)": imp["LightGBM"]},
                                                                  plot_dir / "feature_importance.png")
    seg_of_user = users["segment"].to_numpy()
    price_by_seg: dict[str, dict[str, np.ndarray]] = {s: {} for s in SEGMENTS}
    for name in ("Popularity Baseline", "XGBoost", "DCN-v2"):
        top, tu = topk_rows(sc[name], rows, 10)
        for s in SEGMENTS:
            sel = top[seg_of_user[tu] == s]
            price_by_seg[s][name] = price[sel[sel >= 0]] / np.repeat(aov[tu[seg_of_user[tu] == s]], 10)[(sel >= 0).ravel()]
    plots["price_alignment_distribution.png"] = viz.plot_price_alignment(price_by_seg, plot_dir / "price_alignment_distribution.png")
    json.dump({k: str(v) for k, v in plots.items()}, open(met_dir / "plots_index.json", "w"), indent=2)

    # ---- Latency benchmark -------------------------------------------------------------------------
    from .engine import Engine
    eng = Engine(cfg)
    eng.benchmark_latency(met_dir / "latency_benchmarks.json", n=60)
    from .flows import save_flows
    save_flows(eng, met_dir / "flows.json")
    log.info(f"Pipeline finished in {time.time() - t_start:.0f}s")
    return out
