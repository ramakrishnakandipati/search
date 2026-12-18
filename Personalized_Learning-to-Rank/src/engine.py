"""Serving engine: the 4-stage funnel (retrieve -> features -> LTR score -> guardrails/MMR) for one query."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data.feature_pipeline import FeatureBuilder, session_vectors
from .data.synthetic_generator import CAT_NAMES, load_data
from .models.dcn_v2 import DCNv2Ranker, build_dcn_data
from .models.ensemble import ensemble
from .models.lgbm_ranker import LGBMRankerModel
from .models.reranker import GuardrailReranker
from .models.xgb_ranker import XGBRankerModel
from .retrieval.encoder import Encoder
from .retrieval.hybrid_retriever import HybridRetriever
from .utils.config import load_config, path
from .utils.gpu_utils import get_device, gpu_info
from .utils.logger import get_logger

log = get_logger("engine", "api.log")
MODEL_TYPES = ("lgbm", "xgb", "dcn_v2", "ensemble", "popularity")
MODEL_LABELS = {"popularity": "Popularity Baseline", "lgbm": "LightGBM", "xgb": "XGBoost", "dcn_v2": "DCN-v2", "ensemble": "Ensemble"}


class Engine:
    """Loads every artifact from ``outputs/`` and serves ranking requests."""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = cfg or load_config()
        mdir = path(self.cfg, "models")
        d = load_data(self.cfg)
        self.items, self.users, self.emb = d["items"], d["users"], d["emb"]
        self.queries, self.impressions = d["queries"], d["impressions"]
        self.device = get_device(self.cfg["gpu"]["use_cuda"])
        self.encoder = Encoder(self.cfg)
        self.encoder.load_fallback(path(self.cfg, "data") / "encoder_fallback.joblib")
        self.retriever = HybridRetriever(self.cfg, self.items, self.emb, self.encoder)
        self.fb = FeatureBuilder(self.cfg, self.items, self.users, self.emb)
        self.fb.load(mdir / "feature_scaler.joblib")
        names = self.fb.names + ["display_position"]
        self.xgb = XGBRankerModel(self.cfg).load(mdir / "xgb_ranker.json", names)
        self.lgbm = LGBMRankerModel(self.cfg).load(mdir / "lgbm_ranker.txt", names)
        self.dcn = DCNv2Ranker.load(mdir / "dcn_v2.pt", self.cfg, self.emb)
        self.reranker = GuardrailReranker(self.cfg, self.items, self.emb)
        self.item_cat = self.items["category_id"].to_numpy()
        self.popularity = self.items["historical_popularity_score"].to_numpy()
        self._lock = threading.Lock()
        self.loaded_models = ["lgbm", "xgb", "dcn_v2", "ensemble"]
        self.inf_pos = self.cfg["position_bias"]["inference_position"]
        log.info("Engine ready")

    # ---- helpers ---------------------------------------------------------------------------------
    def user_profile(self, user_id: int) -> dict[str, Any]:
        u = self.users.iloc[int(user_id)]
        return {"user_id": int(u["user_id"]), "segment": u["segment"], "aov": float(u["aov"]),
                "price_sensitivity": float(u["price_sensitivity"]), "discount_affinity": float(u["discount_affinity"]),
                "brand_loyalty": float(u["brand_loyalty"]), "pref_category": u["pref_category"]}

    def item_card(self, idx: int) -> dict[str, Any]:
        r = self.items.iloc[int(idx)]
        return {"item_idx": int(idx), "sku": r["sku"], "title": r["title"], "category": r["category"], "brand": r["brand"],
                "price": float(r["price"]), "discount_pct": float(r["discount_pct"]), "margin": float(r["margin"]),
                "stock_qty": int(r["stock_qty"]), "popularity": float(r["historical_popularity_score"])}

    # ---- stage 2 -----------------------------------------------------------------------------------
    def build_features(self, query: str, user_id: int, cand: dict[str, Any], session_clicks: list[int]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Build the raw feature matrix and row dict for one query's candidates (shared code path with training)."""
        n = len(cand["item_idx"])
        a = self.retriever.analyzer.analyze(query, cand["q_emb"])
        sc = np.full((1, 5), -1, np.int64)
        clicks = [int(c) for c in session_clicks if 0 <= int(c) < len(self.items)][-5:]
        sc[0, :len(clicks)] = clicks
        hc, hi = self.fb.online_user_cat_hist(int(user_id), cand["item_idx"])
        rows = {"item_idx": cand["item_idx"].astype(np.int64), "user_id": np.full(n, int(user_id)), "q_row": np.zeros(n, np.int64),
                "bm25": cand["bm25"], "dense": cand["dense"], "rrf": cand["rrf"], "bm25_rank": cand["bm25_rank"].astype(np.float32),
                "dense_rank": cand["dense_rank"].astype(np.float32), "from_session": cand["from_session"],
                "hist_clicks": hc, "hist_impr": hi, "label": np.zeros(n, np.int8), "position": np.full(n, self.inf_pos),
                "q_cat": np.array([a["category_id"]]), "q_brand": np.array([a["brand_id"]]), "q_attr": np.array([a["attr_id"]]),
                "q_cap": np.array([a["price_cap"]], np.float32), "sess_clicks": sc, "query_id": np.zeros(n, np.int64),
                "q_emb": cand["q_emb"][None], "s_emb": session_vectors(sc, self.emb)}
        return self.fb.transform(rows), rows

    # ---- stage 3 -----------------------------------------------------------------------------------
    def score(self, model_type: str, X: np.ndarray, rows: dict[str, np.ndarray]) -> np.ndarray:
        """Score candidates with the requested ranker (position clamped to 1 inside every model)."""
        n = len(X)
        bounds = np.array([0, n])
        if model_type == "popularity":
            return self.popularity[rows["item_idx"]].astype(np.float64)
        Xg = np.hstack([X, np.full((n, 1), self.inf_pos, np.float32)])
        out: dict[str, np.ndarray] = {}
        want = ("lgbm", "xgb", "dcn_v2") if model_type == "ensemble" else (model_type,)
        for m in want:
            if m == "lgbm":
                out[m] = self.lgbm.predict(Xg)
            elif m == "xgb":
                out[m] = self.xgb.predict(Xg)
            elif m == "dcn_v2":
                dd = build_dcn_data(self.fb.scale(X), rows, self.item_cat, rows["q_emb"], rows["s_emb"], self.device)
                out[m] = self.dcn.predict(dd, "clamp")
            else:
                raise ValueError(f"unknown model_type {m}")
        return ensemble(list(out.values()), bounds) if model_type == "ensemble" else out[model_type]

    # ---- full funnel -----------------------------------------------------------------------------
    def rank(self, query: str, user_id: int, session_clicks: list[int] | None = None, model_type: str = "dcn_v2",
             diversity_lambda: float | None = None, top_k: int = 20, retrieve_k: int | None = None,
             profile_override: dict[str, float] | None = None) -> dict[str, Any]:
        """Run the 4-stage funnel and return ranked items, stage latencies and explanations.

        ``profile_override`` (keys: aov, price_sensitivity, discount_affinity, brand_loyalty) lets the UI
        simulate a customised persona; it is applied under a lock and always restored.
        """
        if not profile_override:
            return self._rank(query, user_id, session_clicks, model_type, diversity_lambda, top_k, retrieve_k)
        arrays = {"aov": self.fb.u_aov, "price_sensitivity": self.fb.u_ps, "discount_affinity": self.fb.u_da,
                  "brand_loyalty": self.fb.u_bl}
        with self._lock:
            old = {k: arrays[k][user_id] for k in profile_override if k in arrays}
            try:
                for k, v in profile_override.items():
                    if k in arrays:
                        arrays[k][user_id] = v
                self.users.loc[self.users["user_id"] == user_id, "aov"] = arrays["aov"][user_id]
                return self._rank(query, user_id, session_clicks, model_type, diversity_lambda, top_k, retrieve_k)
            finally:
                for k, v in old.items():
                    arrays[k][user_id] = v
                self.users.loc[self.users["user_id"] == user_id, "aov"] = arrays["aov"][user_id]

    def _rank(self, query: str, user_id: int, session_clicks: list[int] | None, model_type: str,
              diversity_lambda: float | None, top_k: int, retrieve_k: int | None) -> dict[str, Any]:
        session_clicks = list(session_clicks or [])
        f = self.cfg["funnel"]
        lat: dict[str, float] = {}
        t = time.perf_counter()
        cand = self.retriever.retrieve(query, session_clicks, retrieve_k or f["retrieve_k"])
        lat["stage1_retrieval_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        X, rows = self.build_features(query, user_id, cand, session_clicks)
        lat["stage2_features_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        s = self.score(model_type, X, rows)
        keep = np.argsort(-s)[: f["rank_k"]]
        lat["stage3_ltr_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        pick, ginfo = self.reranker.rerank(rows["item_idx"][keep], s[keep], top_k, diversity_lambda)
        final = keep[pick]
        lat["stage4_rerank_ms"] = (time.perf_counter() - t) * 1000
        lat["total_ms"] = sum(v for k, v in lat.items())
        # unpersonalised popularity baseline on the SAME candidate pool
        pop_order = np.argsort(-self.popularity[rows["item_idx"]])[:top_k]
        pop_rank = {int(rows["item_idx"][i]): r + 1 for r, i in enumerate(np.argsort(-self.popularity[rows["item_idx"]]))}
        fn = {n: i for i, n in enumerate(self.fb.names)}
        user = self.user_profile(user_id)
        results = []
        for r, i in enumerate(final):
            item = self.item_card(rows["item_idx"][i])
            b_rank = pop_rank[item["item_idx"]]
            item.update({
                "rank": r + 1, "score": float(s[i]), "baseline_rank": b_rank, "rank_change": b_rank - (r + 1),
                "rrf_score": float(rows["rrf"][i]), "bm25": float(rows["bm25"][i]), "dense": float(rows["dense"][i]),
                "from_session_quota": bool(rows["from_session"][i]),
                "explanations": {
                    "price_to_user_aov": float(X[i, fn["price_to_aov"]]),
                    "session_similarity": float(X[i, fn["session_sim"]]),
                    "debiased_popularity": float(X[i, fn["debiased_ctr"]]),
                    "raw_ctr": float(X[i, fn["raw_ctr"]]),
                    "category_match": bool(X[i, fn["cat_match"]]), "brand_match": bool(X[i, fn["brand_match"]]),
                    "attr_match": bool(X[i, fn["attr_match"]]), "discount_x_affinity": float(X[i, fn["discount_x_affinity"]]),
                },
            })
            results.append(item)
        baseline = []
        for r, i in enumerate(pop_order):
            it = self.item_card(rows["item_idx"][i])
            it.update({"rank": r + 1, "price_to_user_aov": float(X[i, fn["price_to_aov"]]),
                       "session_similarity": float(X[i, fn["session_sim"]])})
            baseline.append(it)
        cat_rank = lambda lst: float(np.mean([abs(np.log(x["price"] / user["aov"])) for x in lst])) if lst else 0.0  # noqa: E731
        return {
            "query": query, "user": user, "model_type": model_type, "model": MODEL_LABELS[model_type], "top_k": top_k,
            "funnel": {"catalog": len(self.items), "retrieved": len(rows["item_idx"]), "ranked": int(len(keep)), "final": len(results),
                       "from_session_quota": int(rows["from_session"].sum())},
            "stage_latency_ms": {k: round(v, 2) for k, v in lat.items()},
            "guardrails": ginfo, "results": results, "popularity_baseline": baseline,
            "comparison": {"price_alignment_error_personalized": cat_rank(results), "price_alignment_error_baseline": cat_rank(baseline),
                           "mean_popularity_personalized": float(np.mean([x["popularity"] for x in results])),
                           "mean_popularity_baseline": float(np.mean([x["popularity"] for x in baseline])),
                           "distinct_categories_personalized": len({x["category"] for x in results}),
                           "distinct_categories_baseline": len({x["category"] for x in baseline})},
            "_internal": {"X": X, "rows": rows, "scores": s},
        }

    def compare(self, query: str, user_id: int, session_clicks: list[int] | None, top_k: int = 10,
                diversity_lambda: float | None = None) -> dict[str, Any]:
        """Same query/session across Popularity, LightGBM, XGBoost and DCN-v2."""
        out = {}
        for m in ("popularity", "lgbm", "xgb", "dcn_v2"):
            r = self.rank(query, user_id, session_clicks, m, diversity_lambda, top_k)
            r.pop("_internal")
            out[m] = {"model": MODEL_LABELS[m], "latency_ms": r["stage_latency_ms"], "results": r["results"],
                      "comparison": r["comparison"]}
        return {"query": query, "user": self.user_profile(user_id), "models": out}

    def benchmark_latency(self, out_path: Path, n: int = 60) -> dict[str, Any]:
        """Time the funnel per model over ``n`` random queries (after one warm-up)."""
        rng = np.random.default_rng(1)
        qs = self.queries[self.queries["split"] == "test"].sample(min(n, (self.queries["split"] == "test").sum()), random_state=1)
        res: dict[str, Any] = {}
        self.rank(qs.iloc[0]["query_text"], int(qs.iloc[0]["user_id"]), [], "dcn_v2")
        for m in ("popularity", "lgbm", "xgb", "dcn_v2", "ensemble"):
            rec: dict[str, list[float]] = {}
            for _, q in qs.iterrows():
                clicks = [c for c in q["session_clicks"] if c >= 0]
                self.retriever._cache.clear()          # cold retrieval for every request (conservative)
                r = self.rank(q["query_text"], int(q["user_id"]), clicks, m, 0.3, 10)
                for k, v in r["stage_latency_ms"].items():
                    rec.setdefault(k, []).append(v)
            res[m] = {k: {"mean": float(np.mean(v)), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}
                      for k, v in rec.items()}
        res["_meta"] = {"n_queries": int(len(qs)), "retrieve_k": self.cfg["funnel"]["retrieve_k"], "gpu": gpu_info()}
        json.dump(res, open(out_path, "w"), indent=2)
        log.info(f"Latency benchmark saved: dcn_v2 total mean {res['dcn_v2']['total_ms']['mean']:.1f} ms")
        return res
