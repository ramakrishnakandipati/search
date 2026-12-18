"""End-to-end flow scenarios: run real test queries through the 4-stage funnel and record metrics at every stage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .engine import MODEL_LABELS, Engine
from .data.synthetic_generator import CAT_NAMES, hidden_logit
from .evaluation.metrics import ndcg_at_k

FLOWS: list[dict[str, Any]] = [
    {"id": "A", "title": "Budget hunter: price-fit personalization", "segment": "budget_hunter", "drifted": False,
     "story": "Popular items are often expensive for a low-AOV shopper. The funnel should keep relevance but pull prices toward the user's AOV."},
    {"id": "B", "title": "Luxury buyer: premium alignment", "segment": "luxury_buyer", "drifted": False,
     "story": "Cheap bestsellers are the wrong answer for a luxury buyer; the ranker should surface higher-priced items near their AOV."},
    {"id": "C", "title": "Mid-session intent drift", "segment": None, "drifted": True,
     "story": "The shopper browsed one category, then searched for another. The query/category features must outweigh the stale session history."},
    {"id": "D", "title": "Deal seeker: discount affinity", "segment": "deal_seeker", "drifted": False,
     "story": "Discounted items should rise for users with high discount affinity, while guardrails keep stock and margin healthy."},
]


REL_T = 0.30      # hidden relevance >= 0.30 is "relevant" (true grade >= 2)


def oracle_relevance(eng: Engine, uid: int, intent_cat: str, clicks: list[int], items: np.ndarray) -> np.ndarray:
    """Noise-free hidden relevance probability of ANY catalog item for this user/intent/session (simulator ground truth)."""
    u = eng.users.iloc[uid]
    it = eng.items
    if clicks:
        sv = eng.emb[clicks].mean(0)
        ss = (eng.emb[items] @ sv) / (np.linalg.norm(sv) + 1e-9)
        ssc = (ss - 0.55) * 6.0
    else:
        ssc = np.zeros(len(items))
    z = hidden_logit(items, CAT_NAMES.index(intent_cat), float(u["aov"]), float(u["price_sensitivity"]), float(u["discount_affinity"]),
                     float(u["brand_loyalty"]), np.asarray(u["cat_affinity"], dtype=float), np.asarray(u["fav_brands"]), ssc,
                     it["category_id"].to_numpy(), it["brand_id"].to_numpy(), it["price"].to_numpy(), it["discount_pct"].to_numpy(),
                     it["quality"].to_numpy())
    return 1.0 / (1.0 + np.exp(-z))


def _grades(rel: np.ndarray) -> np.ndarray:
    return np.digitize(rel, [0.12, 0.3, 0.55]).astype(float)


def _pick_examples(eng: Engine, flow: dict[str, Any], n: int = 2) -> list[int]:
    """Deterministically choose ``n`` test queries (distinct users) that have relevant impressions and a session."""
    q = eng.queries[eng.queries["split"] == "test"]
    rel_q = set(eng.impressions.loc[eng.impressions["true_grade"] >= 2, "query_id"])
    seg = eng.users["segment"].to_numpy()
    out, users = [], set()
    for _, r in q.iterrows():
        if r["query_id"] not in rel_q or r["user_id"] in users:
            continue
        if bool(r["drifted"]) != flow["drifted"]:
            continue
        if flow["segment"] and seg[r["user_id"]] != flow["segment"]:
            continue
        has_sess = sum(c >= 0 for c in r["session_clicks"]) >= (2 if flow["drifted"] else 1)
        if not has_sess:
            continue
        if flow["id"] == "D" and eng.users.iloc[r["user_id"]]["discount_affinity"] < 0.8:
            continue
        out.append(int(r["query_id"]))
        users.add(r["user_id"])
        if len(out) == n:
            break
    return out


def run_example(eng: Engine, flow: dict[str, Any], qid: int, model: str = "dcn_v2") -> dict[str, Any]:
    """Run one query through the funnel and collect stage-level and overall metrics."""
    q = eng.queries[eng.queries["query_id"] == qid].iloc[0]
    uid, query = int(q["user_id"]), q["query_text"]
    clicks = [int(c) for c in q["session_clicks"] if c >= 0]
    imp = eng.impressions[eng.impressions["query_id"] == qid]
    user = eng.user_profile(uid)

    # ---- live funnel ---------------------------------------------------------------------------
    res = eng.rank(query, uid, clicks, model, 0.3, 10)
    X, rows, s = res["_internal"]["X"], res["_internal"]["rows"], res["_internal"]["scores"]
    fn = {n: i for i, n in enumerate(eng.fb.names)}
    cand = rows["item_idx"]
    intent_cat = q["intent_category"]
    cats = eng.items["category"].to_numpy()
    rel_all = oracle_relevance(eng, uid, intent_cat, clicks, np.arange(len(eng.items)))
    rel_c = rel_all[cand]
    s1 = {
        "catalog": res["funnel"]["catalog"], "retrieved": res["funnel"]["retrieved"],
        "from_session_quota": res["funnel"]["from_session_quota"],
        "bm25_top1": float(rows["bm25"].max()), "dense_top1": float(rows["dense"].max()),
        "intent_category_precision": float(np.mean(cats[cand] == intent_cat)),
        "precision_relevant": float((rel_c >= REL_T).mean()), "mean_true_rel": float(rel_c.mean()),
        "catalog_share_relevant": float((rel_all >= REL_T).mean()), "latency_ms": res["stage_latency_ms"]["stage1_retrieval_ms"],
    }
    s2 = {
        "mean_price_to_aov": float(X[:, fn["price_to_aov"]].mean()),
        "share_within_0.7_1.4_aov": float(((X[:, fn["price_to_aov"]] >= 0.7) & (X[:, fn["price_to_aov"]] <= 1.4)).mean()),
        "mean_session_similarity": float(X[:, fn["session_sim"]].mean()) if clicks else 0.0,
        "share_category_match": float(X[:, fn["cat_match"]].mean()),
        "share_discounted": float((X[:, fn["discount_pct"]] > 0).mean()),
        "n_features": X.shape[1], "latency_ms": res["stage_latency_ms"]["stage2_features_ms"],
    }
    order = np.argsort(-s)
    kk = eng.cfg["funnel"]["rank_k"]
    pop_order = np.argsort(-eng.popularity[cand])

    # ---- offline scoring of the logged impressions (logged impressions) -----------------------------
    items = imp["item_idx"].to_numpy().astype(np.int64)
    sc = eng.retriever.score_query(query)
    icand = {"item_idx": items, "bm25": sc["bm25"][items], "dense": sc["dense"][items], "rrf": sc["rrf"][items],
             "bm25_rank": sc["bm25_rank"][items], "dense_rank": sc["dense_rank"][items],
             "from_session": np.zeros(len(items), bool), "q_emb": sc["q_emb"]}
    Xi, ri = eng.build_features(query, uid, icand, clicks)
    scores = {"popularity": eng.popularity[items].astype(float), "rrf": sc["rrf"][items].astype(float)}
    for m in ("lgbm", "xgb", "dcn_v2", "ensemble"):
        scores[m] = eng.score(m, Xi, ri)
    mask = np.ones((1, len(items)), bool)
    ndcg = {}
    for name, v in scores.items():
        ndcg[name] = {"ndcg@10_true": float(ndcg_at_k(v[None], imp["true_grade"].to_numpy()[None].astype(float), mask, 10)[0]),
                      "ndcg@10_logged": float(np.nan_to_num(ndcg_at_k(v[None], imp["label"].to_numpy()[None].astype(float), mask, 10)[0]))}
    s3 = {"model": MODEL_LABELS[model], "ndcg_by_model": ndcg,
          "precision@50": float((rel_c[order[:kk]] >= REL_T).mean()), "baseline_precision@50": float((rel_c[pop_order[:kk]] >= REL_T).mean()),
          "mean_true_rel@50": float(rel_c[order[:kk]].mean()), "baseline_mean_true_rel@50": float(rel_c[pop_order[:kk]].mean()),
          "latency_ms": res["stage_latency_ms"]["stage3_ltr_ms"]}
    final = [r["item_idx"] for r in res["results"]]
    base = [r["item_idx"] for r in res["popularity_baseline"]]
    r_f, r_b = rel_all[final], rel_all[base]
    aov = user["aov"]
    s4 = {**res["guardrails"], "final": len(final), "categories_in_topk": res["comparison"]["distinct_categories_personalized"],
          "precision@10": float((r_f >= REL_T).mean()), "baseline_precision@10": float((r_b >= REL_T).mean()),
          "mean_true_rel@10": float(r_f.mean()), "baseline_mean_true_rel@10": float(r_b.mean()),
          "price_alignment_error": res["comparison"]["price_alignment_error_personalized"],
          "baseline_price_alignment_error": res["comparison"]["price_alignment_error_baseline"],
          "mean_popularity": res["comparison"]["mean_popularity_personalized"],
          "baseline_mean_popularity": res["comparison"]["mean_popularity_baseline"],
          "mean_margin": float(np.mean([r["margin"] for r in res["results"]])) if res["results"] else 0.0,
          "mean_discount_pct": float(np.mean([r["discount_pct"] for r in res["results"]])) if res["results"] else 0.0,
          "baseline_mean_discount_pct": float(np.mean([r["discount_pct"] for r in res["popularity_baseline"]])),
          "latency_ms": res["stage_latency_ms"]["stage4_rerank_ms"]}
    row = lambda r: {k: r[k] for k in ("rank", "title", "category", "price", "discount_pct", "popularity")}  # noqa: E731
    return {
        "flow": flow["id"], "query_id": qid, "query": query, "intent_category": intent_cat, "drifted": bool(q["drifted"]),
        "user": user, "session_clicks": [{"title": eng.items.iloc[c]["title"], "category": eng.items.iloc[c]["category"],
                                         "price": float(eng.items.iloc[c]["price"])} for c in clicks],
        "model": MODEL_LABELS[model], "stage1": s1, "stage2": s2, "stage3": s3, "stage4": s4,
        "total_latency_ms": res["stage_latency_ms"]["total_ms"],
        "personalized_top10": [{**row(r), "rank_change": r["rank_change"], "price_to_aov": r["explanations"]["price_to_user_aov"],
                                "session_similarity": r["explanations"]["session_similarity"], "true_rel": float(rel_all[r["item_idx"]])}
                               for r in res["results"]],
        "baseline_top10": [{**row(r), "price_to_aov": r["price_to_user_aov"], "true_rel": float(rel_all[r["item_idx"]])}
                           for r in res["popularity_baseline"]],
    }


def run_all_flows(eng: Engine, model: str = "dcn_v2", per_flow: int = 2) -> dict[str, Any]:
    """Run every flow with ``per_flow`` examples and attach overall offline metrics."""
    flows = []
    for f in FLOWS:
        ex = [run_example(eng, f, qid, model) for qid in _pick_examples(eng, f, per_flow)]
        flows.append({**f, "examples": ex})
    mdir = Path(eng.cfg["paths"]["metrics"])
    mc = json.loads((Path(__file__).resolve().parents[1] / mdir / "model_comparison.json").read_text())
    return {"flows": flows, "overall": mc["models"], "n_test_queries": mc["n_test_queries"]}


def save_flows(eng: Engine, out: Path, model: str = "dcn_v2") -> dict[str, Any]:
    data = run_all_flows(eng, model)
    out.write_text(json.dumps(data, indent=2, default=float))
    return data
