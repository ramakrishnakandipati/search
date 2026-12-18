"""5-tab Streamlit control plane: live personalised search, funnel inspector, benchmarks, diagnostics, playground."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from src.data.synthetic_generator import SEGMENTS, exam_prob  # noqa: E402

st.set_page_config(page_title="Personalized LTR Control Plane", page_icon="🔎", layout="wide")
OUT = ROOT / "outputs"
MODELS = {"LightGBM LambdaMART": "lgbm", "XGBoost CUDA": "xgb", "DCN-v2 PyTorch": "dcn_v2", "Ensemble": "ensemble"}
CSS = """
<style>
.card{border:1px solid #e3e6ec;border-radius:10px;padding:8px 12px;margin-bottom:6px;background:#fff}
.card b{font-size:0.98rem}.sub{color:#667;font-size:0.82rem}
.badge{display:inline-block;border-radius:10px;padding:1px 8px;font-size:0.78rem;font-weight:600;margin-left:6px}
.up{background:#dff5e6;color:#17803d}.down{background:#fde3e1;color:#b3261e}.same{background:#eceff3;color:#556}
.lat{background:#0f172a;color:#e2e8f0;border-radius:8px;padding:8px 14px;font-family:monospace;font-size:0.85rem}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading engine (models, index, embeddings)...")
def get_engine():
    from src.engine import Engine
    return Engine()


def ready() -> bool:
    return (OUT / "models" / "dcn_v2.pt").exists() and (OUT / "data" / "items.parquet").exists()


def jload(name: str):
    p = OUT / "metrics" / name
    return json.loads(p.read_text()) if p.exists() else None


def fit_icon(ratio: float) -> str:
    return "🟢" if 0.7 <= ratio <= 1.4 else ("🟡" if 0.45 <= ratio <= 2.0 else "🔴")


def card(it: dict, user_aov: float, badge: bool, sess_sim: float | None) -> str:
    ratio = it["explanations"]["price_to_user_aov"] if "explanations" in it else it["price_to_user_aov"]
    b = ""
    if badge:
        rc = it["rank_change"]
        cls, txt = ("up", f"+{rc} ↑") if rc > 0 else (("down", f"{rc} ↓") if rc < 0 else ("same", "="))
        b = f'<span class="badge {cls}">{txt}</span>'
    disc = f" · <span style='color:#b3261e'>{int(it['discount_pct'] * 100)}% off</span>" if it["discount_pct"] > 0 else ""
    ss = f" · sess-sim {sess_sim:.2f}" if sess_sim is not None else ""
    return (f'<div class="card"><b>#{it["rank"]}</b> {it["title"]}{b}<br>'
            f'<span class="sub">{it["category"]} · ${it["price"]:.0f}{disc} · {fit_icon(ratio)} {ratio:.2f}× AOV (${user_aov:.0f}){ss}'
            f' · pop {it["popularity"]:.3f}</span></div>')


if not ready():
    st.title("🔎 Personalized Learning-to-Rank")
    st.warning("No trained artifacts found in `outputs/`. Run `python scripts/run_e2e_pipeline.py` "
               "(or use Tab 5 once data exists) and reload.")
    if st.button("Run the pipeline now (small scale)"):
        with st.spinner("Training..."):
            subprocess.run([sys.executable, str(ROOT / "scripts" / "run_e2e_pipeline.py"), "--small"], check=False)
        st.rerun()
    st.stop()

eng = get_engine()
ss = st.session_state
ss.setdefault("clicks", [])
ss.setdefault("last", None)

st.title("🔎 Personalized Learning-to-Rank — Control Plane")
g = eng.fb  # noqa: F841
gpu_txt = f"CUDA · {eng.dcn.device} · XGB {eng.xgb.device} · LGBM {eng.lgbm.device}"
st.caption(f"{len(eng.items):,} SKUs · {len(eng.users):,} users · embeddings {eng.encoder.name} · {gpu_txt}")
tabs = st.tabs(["1 · Live Search Simulator", "2 · Funnel Inspector", "3 · Benchmarks & Debiasing",
                "4 · Features & Position Bias", "5 · Pipeline & API Playground", "6 · End-to-End Flows"])

# =================================================================================== TAB 1
with tabs[0]:
    c1, c2, c3 = st.columns([1.2, 1.4, 1.4])
    with c1:
        seg = st.selectbox("User persona (segment)", SEGMENTS, index=0, format_func=lambda s: s.replace("_", " ").title())
        seg_users = eng.users[eng.users["segment"] == seg]["user_id"].tolist()
        uid = st.selectbox("User", seg_users[:300], index=0)
        prof = eng.user_profile(uid)
        with st.expander("Customize persona", expanded=False):
            custom = st.checkbox("Override profile values")
            aov = st.slider("Target AOV ($)", 20, 800, int(prof["aov"]), disabled=not custom)
            psens = st.slider("Price sensitivity", 0.0, 2.0, float(prof["price_sensitivity"]), disabled=not custom)
            dpa = st.slider("Discount affinity", 0.0, 1.0, float(prof["discount_affinity"]), disabled=not custom)
        override = {"aov": aov, "price_sensitivity": psens, "discount_affinity": dpa} if custom else None
        shown_aov = aov if custom else prof["aov"]
        st.caption(f"AOV **${shown_aov:.0f}** · price-sens {prof['price_sensitivity']:.2f} · "
                   f"discount-aff {prof['discount_affinity']:.2f} · likes *{prof['pref_category']}*")
    with c2:
        query = st.text_input("Search query", value=f"{prof['pref_category'][:-1] if prof['pref_category'].endswith('s') else prof['pref_category']}")
        model_label = st.radio("Ranking model", list(MODELS), index=2, horizontal=True)
        lam = st.slider("MMR diversity (0 = pure relevance, 1 = max diversity)", 0.0, 1.0, 0.3, 0.05)
        topk = st.slider("Results (top-K)", 5, 20, 10)
    with c3:
        st.markdown("**Live session click history** (last 5 drive intent)")
        if ss["clicks"]:
            for i in ss["clicks"]:
                ci = eng.item_card(i)
                st.markdown(f"- {ci['title']} · ${ci['price']:.0f}")
            if st.button("Clear session"):
                ss["clicks"] = []
                st.rerun()
        else:
            st.caption("Empty. Click ➕ on a result to simulate browsing.")
    res = eng.rank(query, uid, ss["clicks"], MODELS[model_label], lam, topk, profile_override=override)
    ss["last"] = {"query": query, "uid": uid, "res": res}
    lat = res["stage_latency_ms"]
    st.markdown(f'<div class="lat">Stage 1 retrieve {lat["stage1_retrieval_ms"]:.0f}ms | Stage 2 features {lat["stage2_features_ms"]:.0f}ms | '
                f'Stage 3 LTR {lat["stage3_ltr_ms"]:.0f}ms | Stage 4 guardrails+MMR {lat["stage4_rerank_ms"]:.0f}ms | total {lat["total_ms"]:.0f}ms'
                f' &nbsp;·&nbsp; funnel {res["funnel"]["catalog"]:,} → {res["funnel"]["retrieved"]} → {res["funnel"]["ranked"]} → {res["funnel"]["final"]}</div>',
                unsafe_allow_html=True)
    cmp = res["comparison"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Price-alignment error (lower=better)", f"{cmp['price_alignment_error_personalized']:.2f}",
              f"{cmp['price_alignment_error_personalized'] - cmp['price_alignment_error_baseline']:+.2f} vs baseline", delta_color="inverse")
    m2.metric("Mean popularity of results", f"{cmp['mean_popularity_personalized']:.4f}",
              f"{cmp['mean_popularity_personalized'] - cmp['mean_popularity_baseline']:+.4f} vs baseline", delta_color="off")
    m3.metric("Distinct categories", cmp["distinct_categories_personalized"], f"{cmp['distinct_categories_personalized'] - cmp['distinct_categories_baseline']:+d} vs baseline", delta_color="off")
    ca, cb = st.columns(2)
    with ca:
        st.subheader("A · Popularity-biased baseline")
        for it in res["popularity_baseline"][:topk]:
            st.markdown(card(it, shown_aov, False, it["session_similarity"] if ss["clicks"] else None), unsafe_allow_html=True)
    with cb:
        st.subheader(f"B · Personalized LTR ({model_label})")
        for it in res["results"]:
            cc1, cc2 = st.columns([8, 1])
            cc1.markdown(card(it, shown_aov, True, it["explanations"]["session_similarity"] if ss["clicks"] else None), unsafe_allow_html=True)
            if cc2.button("➕", key=f"clk{it['item_idx']}", help="Add to session clicks"):
                ss["clicks"] = (ss["clicks"] + [it["item_idx"]])[-5:]
                st.rerun()

# =================================================================================== TAB 2
with tabs[1]:
    last = ss["last"]
    if not last:
        st.info("Run a search in Tab 1 first.")
    else:
        res = last["res"]
        st.subheader(f"Funnel for “{last['query']}” (user {last['uid']})")
        f = res["funnel"]
        fig = go.Figure(go.Funnel(y=["Catalog", "Stage 1 · Hybrid retrieval", "Stage 3 · LTR top-N", "Stage 4 · Final top-K"],
                                  x=[f["catalog"], f["retrieved"], f["ranked"], f["final"]], textinfo="value+percent initial"))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        st.caption(f"{f['from_session_quota']} candidates came from the personalised session-affinity quota. Guardrails: {res['guardrails']}")
        X, rows, sc = res["_internal"]["X"], res["_internal"]["rows"], res["_internal"]["scores"]
        st.markdown("**RRF fusion table (Stage 1 candidates, top 25 by RRF)**")
        n = len(rows["item_idx"])
        df = pd.DataFrame({"title": eng.items["title"].to_numpy()[rows["item_idx"]], "bm25": rows["bm25"], "bm25_rank": rows["bm25_rank"].astype(int),
                           "dense": rows["dense"], "dense_rank": rows["dense_rank"].astype(int), "rrf": rows["rrf"],
                           "session_quota": rows["from_session"], "ltr_score": sc}).sort_values("rrf", ascending=False)
        st.dataframe(df.head(25).round(4), width="stretch", hide_index=True)
        st.markdown("**Interaction features for a query–item pair**")
        opts = {f"#{it['rank']} {it['title']}": it["item_idx"] for it in res["results"]}
        pick = st.selectbox("Item", list(opts))
        pos = int(np.where(rows["item_idx"] == opts[pick])[0][0])
        feat = pd.DataFrame({"feature": eng.fb.names, "value": X[pos], "scaled (z)": eng.fb.scale(X[pos:pos + 1])[0]})
        a, b = st.columns([1, 1])
        a.dataframe(feat.round(4), width="stretch", height=520, hide_index=True)
        top = feat.reindex(feat["scaled (z)"].abs().sort_values(ascending=False).index).head(15)
        b.plotly_chart(px.bar(top[::-1], x="scaled (z)", y="feature", orientation="h", title="Most unusual features (z-score)"),
                       width="stretch")

# =================================================================================== TAB 3
with tabs[2]:
    mc = jload("model_comparison.json")
    if not mc:
        st.info("No metrics yet.")
    else:
        m = pd.DataFrame(mc["models"]).T
        st.subheader("Model comparison (held-out, time-split test queries)")
        st.caption(f"{mc['n_test_queries']:,} test queries · LightGBM device `{mc['lightgbm_device']}` · XGBoost `{mc['xgboost_device']}`. "
                   "`*_true` = NDCG against unbiased hidden relevance; the plain columns use logged, position-biased clicks.")
        st.dataframe(m.round(4), width="stretch")
        cols = st.columns(2)
        long = m.reset_index().melt("index", ["ndcg@5_true", "ndcg@10_true", "ndcg@20_true"], "metric", "value")
        cols[0].plotly_chart(px.bar(long, x="metric", y="value", color="index", barmode="group", title="NDCG (unbiased relevance)"), width="stretch")
        long2 = m.reset_index().melt("index", ["popularity_gini", "catalog_coverage", "price_alignment_error"], "metric", "value")
        cols[1].plotly_chart(px.bar(long2, x="metric", y="value", color="index", barmode="group", title="Debiasing & price alignment"), width="stretch")
        h = jload("dcn_history.json")
        if h:
            hist = pd.concat([pd.DataFrame(v).assign(variant=k) for k, v in h.items()])
            st.plotly_chart(px.line(hist, x="epoch", y="val_ndcg@10", color="variant", markers=True, title="DCN-v2 validation NDCG@10"), width="stretch")
        lt = jload("latency_benchmarks.json")
        if lt:
            st.markdown("**Latency (ms, mean per stage)**")
            st.dataframe(pd.DataFrame({k: {s: v[s]["mean"] for s in v} for k, v in lt.items() if k != "_meta"}).T.round(2), width="stretch")
        st.markdown("**Saved plots**")
        for name in ["ndcg_comparison", "popularity_bias_curve", "price_alignment_distribution", "dcn_training_curves"]:
            p = OUT / "plots" / f"{name}.png"
            if p.exists():
                st.image(str(p), caption=name, width="stretch")

# =================================================================================== TAB 4
with tabs[3]:
    imp = jload("feature_importance.json")
    ab = jload("position_ablation.json")
    st.subheader("Feature importance explorer")
    if imp:
        kind = st.radio("Importance type", ["shap_mean_abs", "gain"], horizontal=True)
        model = st.selectbox("Ranker", list(imp[kind]))
        topn = st.slider("Top N", 5, 40, 20)
        s = pd.Series(imp[kind][model]).sort_values(ascending=False).head(topn)[::-1]
        st.plotly_chart(px.bar(s, orientation="h", labels={"value": kind, "index": "feature"}, height=520), width="stretch")
    st.subheader("Position-bias diagnostics")
    imps = eng.impressions
    ctr = imps.groupby("position")["label"].apply(lambda x: (x >= 1).mean()).loc[:30]
    d1, d2 = st.columns(2)
    d1.plotly_chart(px.line(ctr, markers=True, title="Logged CTR by display position (biased)", labels={"value": "CTR", "index": "position"}), width="stretch")
    d2.plotly_chart(px.line(pd.Series(exam_prob(np.arange(1, 31)), index=np.arange(1, 31)), markers=True,
                            title="Examination propensity P(examine | position) used for debiasing", labels={"value": "P(examine)", "index": "position"}), width="stretch")
    if ab:
        st.markdown("**Ablation: display_position correction ON vs OFF** (unbiased NDCG on test)")
        mode = st.radio("Position correction", ["OFF (naive: train on biased clicks)", "ON (position input at train, clamped to 1 at inference)",
                                                 "LEAK (real positions at inference)"], horizontal=True)
        key = {"OFF": "no position handling", "ON": "clamped to 1 (ON)", "LEAK": "real positions at inference"}[mode.split(" ")[0]]
        rows_ = [{"model": k.split(" - ")[0], "variant": k.split(" - ")[1], **{c: v[c] for c in ("ndcg@5_true", "ndcg@10_true", "ndcg@20_true", "ndcg@10", "popularity_gini")}}
                 for k, v in ab.items() if key in k]
        st.dataframe(pd.DataFrame(rows_).round(4), width="stretch", hide_index=True)
        allr = pd.DataFrame([{"variant": k, "ndcg@10_true": v["ndcg@10_true"], "ndcg@10 (logged)": v["ndcg@10"]} for k, v in ab.items()])
        st.plotly_chart(px.bar(allr.melt("variant"), x="variant", y="value", color="variable", barmode="group", height=420), width="stretch")

# =================================================================================== TAB 5
with tabs[4]:
    st.subheader("Pipeline control")
    p1, p2, p3 = st.columns(3)
    script = str(ROOT / "scripts" / "run_e2e_pipeline.py")
    running = ss.get("proc") is not None and ss["proc"].poll() is None
    if p1.button("Generate data only", disabled=running):
        ss["proc"] = subprocess.Popen([sys.executable, script, "--data-only"], cwd=ROOT)
    if p2.button("Retrain (small, fast)", disabled=running):
        ss["proc"] = subprocess.Popen([sys.executable, script, "--small"], cwd=ROOT)
    if p3.button("Retrain (full scale)", disabled=running):
        ss["proc"] = subprocess.Popen([sys.executable, script], cwd=ROOT)
    st.caption("Running…" if running else "Idle. After retraining, restart the UI/API to load new weights.")
    st.subheader("Live logs")
    logname = st.selectbox("Log", ["pipeline.log", "api.log"])
    nlines = st.slider("Lines", 10, 200, 40)
    lp = OUT / "logs" / logname
    if st.button("Refresh logs") or True:
        if lp.exists():
            lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()[-nlines:]
            def fmt(l):
                try:
                    j = json.loads(l); return f"{j['ts'][11:23]} {j['level']:7s} {j['logger']:10s} {j['msg']}"
                except Exception:
                    return l
            st.code("\n".join(fmt(l) for l in lines), language="text")
    st.subheader("API playground")
    base = st.text_input("API base URL", "http://127.0.0.1:5000")
    ep = st.selectbox("Endpoint", ["POST /api/v1/rank", "POST /api/v1/compare", "POST /api/v1/retrieve", "GET /health", "GET /api/v1/metrics"])
    sample = {"query": "running shoes", "user_id": 7, "session_clicked_item_ids": ss["clicks"], "model_type": "dcn_v2", "diversity_lambda": 0.3, "top_k": 5}
    body = st.text_area("JSON payload", json.dumps(sample, indent=2), height=200)
    if st.button("Send"):
        method, route = ep.split(" ")
        try:
            t0 = time.perf_counter()
            r = requests.request(method, base + route, json=json.loads(body) if method == "POST" else None, timeout=60)
            st.write(f"HTTP {r.status_code} · client {1000 * (time.perf_counter() - t0):.0f} ms · server X-Inference-Time-Ms {r.headers.get('X-Inference-Time-Ms')}")
            st.json(r.json())
        except Exception as exc:
            st.error(f"Request failed: {exc}  (start the API with `python -m src.api.app`)")


# =================================================================================== TAB 6
@st.cache_data(show_spinner="Running flow scenarios through the funnel...")
def load_flows(_v: float):
    from src.flows import run_all_flows
    return run_all_flows(eng)


def stage_dot(e: dict) -> str:
    s1, s2, s3, s4 = e["stage1"], e["stage2"], e["stage3"], e["stage4"]
    n3 = s3["ndcg_by_model"]
    lab = lambda t: t.replace('"', "'")  # noqa: E731
    return f'''digraph G {{ rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3ff", fontname="Helvetica", fontsize=11];
 q [label="{lab(e["query"])}\\nuser {e["user"]["user_id"]} ({e["user"]["segment"]})\\nsession clicks: {len(e["session_clicks"])}", fillcolor="#fff4d6"];
 a [label="Stage 1 Hybrid retrieval\\n{s1["catalog"]:,} -> {s1["retrieved"]}\\nintent-cat precision {s1["intent_category_precision"]:.0%}\\nprecision {s1["precision_relevant"]:.0%}  {s1["latency_ms"]:.0f}ms"];
 b [label="Stage 2 Features\\n{s2["n_features"]} feats\\nprice/AOV mean {s2["mean_price_to_aov"]:.2f}\\nwithin-AOV band {s2["share_within_0.7_1.4_aov"]:.0%}  {s2["latency_ms"]:.0f}ms"];
 c [label="Stage 3 {lab(s3["model"])}\\n{s1["retrieved"]} -> 50\\nNDCG@10 {n3["dcn_v2"]["ndcg@10_true"]:.2f} (pop {n3["popularity"]["ndcg@10_true"]:.2f})\\nprecision@50 {s3["precision@50"]:.0%} (pop {s3["baseline_precision@50"]:.0%})  {s3["latency_ms"]:.0f}ms"];
 d [label="Stage 4 Guardrails+MMR\\n50 -> {s4["final"]}\\nprecision@10 {s4["precision@10"]:.0%} (pop {s4["baseline_precision@10"]:.0%})\\nprice err {s4["price_alignment_error"]:.2f} (pop {s4["baseline_price_alignment_error"]:.2f})  {s4["latency_ms"]:.0f}ms", fillcolor="#e3f6e8"];
 q -> a -> b -> c -> d; }}'''


with tabs[5]:
    import os
    fl = load_flows(os.path.getmtime(OUT / "models" / "dcn_v2.pt"))
    st.subheader("End-to-end flows with metrics at every stage")
    st.caption("Each flow replays real held-out test queries through the live funnel (DCN-v2, MMR 0.3, top-10). "
               "Relevance is judged by the simulator's noise-free hidden relevance for ANY catalog item (relevant = P(rel) >= 0.30, i.e. true grade >= 2).")
    fid = st.radio("Flow", [f["id"] for f in fl["flows"]], horizontal=True,
                   format_func=lambda i: f"{i} · " + next(f["title"] for f in fl["flows"] if f["id"] == i))
    flow = next(f for f in fl["flows"] if f["id"] == fid)
    st.info(flow["story"])
    for k, e in enumerate(flow["examples"], 1):
        st.markdown(f"### Example {fid}{k}: “{e['query']}” — user {e['user']['user_id']} · {e['user']['segment'].replace('_', ' ')} · AOV ${e['user']['aov']:.0f}"
                    + (" · ⚠️ intent drift" if e["drifted"] else ""))
        sess = ", ".join(f"{c['title']} (${c['price']:.0f})" for c in e["session_clicks"]) or "none"
        st.caption(f"Intent category: **{e['intent_category']}** · session clicks: {sess}")
        st.graphviz_chart(stage_dot(e), width="stretch")
        s1, s2, s3, s4 = e["stage1"], e["stage2"], e["stage3"], e["stage4"]
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown("**Stage 1 · Retrieval**")
            st.metric("Candidates", f"{s1['retrieved']}", f"{s1['from_session_quota']} from session quota", delta_color="off")
            st.metric("Intent-category precision", f"{s1['intent_category_precision']:.0%}")
            st.metric("Truly relevant in pool", f"{s1['precision_relevant']:.0%}", f"catalog base rate {s1['catalog_share_relevant']:.1%}", delta_color="off")
        with c2:
            st.markdown("**Stage 2 · Features**")
            st.metric("Mean price / AOV", f"{s2['mean_price_to_aov']:.2f}")
            st.metric("Within 0.7–1.4× AOV", f"{s2['share_within_0.7_1.4_aov']:.0%}")
            st.metric("Mean session similarity", f"{s2['mean_session_similarity']:.2f}")
        with c3:
            st.markdown("**Stage 3 · LTR scoring**")
            n = s3["ndcg_by_model"]
            st.metric("NDCG@10 (DCN-v2)", f"{n['dcn_v2']['ndcg@10_true']:.2f}", f"{n['dcn_v2']['ndcg@10_true'] - n['popularity']['ndcg@10_true']:+.2f} vs popularity")
            st.metric("Precision@50 (true rel)", f"{s3['precision@50']:.0%}", f"{s3['precision@50'] - s3['baseline_precision@50']:+.0%} vs popularity")
        with c4:
            st.markdown("**Stage 4 · Guardrails + MMR**")
            st.metric("Precision@10 (true rel)", f"{s4['precision@10']:.0%}", f"{s4['precision@10'] - s4['baseline_precision@10']:+.0%} vs popularity")
            st.metric("Mean true relevance @10", f"{s4['mean_true_rel@10']:.2f}", f"{s4['mean_true_rel@10'] - s4['baseline_mean_true_rel@10']:+.2f} vs popularity")
            st.metric("Price-align error", f"{s4['price_alignment_error']:.2f}", f"{s4['price_alignment_error'] - s4['baseline_price_alignment_error']:+.2f}", delta_color="inverse")
            st.metric("Dropped (stock / margin)", f"{s4['out_of_stock']} / {s4['below_margin_floor']}")
        nd = pd.DataFrame(s3["ndcg_by_model"]).T
        nd = nd.reset_index().rename(columns={"index": "ranker"})
        st.plotly_chart(px.bar(nd, x="ranker", y="ndcg@10_true", text_auto=".2f", title=f"Stage 3 · NDCG@10 vs hidden relevance, this query ({fid}{k})", height=300),
                        width="stretch")
        la, lb = st.columns(2)
        la.markdown("**Popularity baseline top-10**")
        la.dataframe(pd.DataFrame(e["baseline_top10"])[["rank", "title", "price", "price_to_aov", "true_rel"]].round(2), hide_index=True, width="stretch")
        lb.markdown("**Personalized top-10**")
        lb.dataframe(pd.DataFrame(e["personalized_top10"])[["rank", "title", "price", "price_to_aov", "session_similarity", "rank_change", "true_rel"]].round(2),
                     hide_index=True, width="stretch")
        st.divider()
    st.subheader("Overall metrics (all test queries)")
    ov = pd.DataFrame(fl["overall"]).T[["ndcg@5_true", "ndcg@10_true", "ndcg@20_true", "ndcg@10", "mrr", "catalog_coverage", "popularity_gini", "price_alignment_error"]]
    st.caption(f"{fl['n_test_queries']:,} held-out test queries.")
    st.dataframe(ov.round(3), width="stretch")
    ex = [e for f in fl["flows"] for e in f["examples"]]
    avg = pd.DataFrame({"model": [m for m in ex[0]["stage3"]["ndcg_by_model"]],
                        "mean NDCG@10 (these examples)": [np.mean([e["stage3"]["ndcg_by_model"][m]["ndcg@10_true"] for e in ex]) for m in ex[0]["stage3"]["ndcg_by_model"]]})
    st.plotly_chart(px.bar(avg, x="model", y="mean NDCG@10 (these examples)", text_auto=".2f", height=300, title="Mean NDCG@10 across the 8 flow examples"), width="stretch")
    lat = pd.DataFrame([{"stage": k, "ms": np.mean([e[k]["latency_ms"] for e in ex])} for k in ("stage1", "stage2", "stage3", "stage4")])
    st.plotly_chart(px.bar(lat, x="stage", y="ms", text_auto=".1f", height=280, title="Mean per-stage latency across examples (ms)"), width="stretch")
