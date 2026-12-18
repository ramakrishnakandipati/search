"""5-tab Streamlit dashboard. Talks to the Flask API; falls back to the in-process orchestrator."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

from config.settings import get_settings

S = get_settings()
st.set_page_config(page_title="Semantic & Concept Search", page_icon="🔎", layout="wide")

EXAMPLES = ["footwear for muddy trails", "breathable shoes for hot pavement", "shell for freezing rain",
            "ultralight pack for weekend trek", "jacket that keeps me dry in a downpour",
            "cushy pool-deck footwear for tired feet after a marathon"]
MODE_LABEL = {"Dense BGE-HNSW": "dense", "Hybrid RRF": "hybrid", "BM25 Lexical": "lexical"}


# ------------------------------------------------------------------ transport
@st.cache_resource
def _pipeline():
    from src.pipeline import get_pipeline
    return get_pipeline()


def api(method: str, path: str, payload: dict | None = None, timeout: int = 900):
    """Call Flask; if the API is unreachable use the orchestrator directly. Returns (json, via, status)."""
    try:
        r = requests.request(method, S.api_url + path, json=payload, timeout=timeout)
        return r.json(), "flask-api", r.status_code
    except requests.exceptions.ConnectionError:
        pass
    from api.app import create_app
    c = create_app().test_client()
    r = c.get(path) if method == "GET" else c.post(path, json=payload or {})
    return r.get_json(), "in-process", r.status_code


def show_img(path: Path, caption: str):
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Not generated yet: {path.relative_to(S.outputs)}")


def product_card(h: dict, mode: str):
    badge = {"cosine": "🔵 cosine", "bm25": "⚪ BM25", "rrf": "🟠 RRF"}[h["score_type"]]
    with st.container(border=True):
        c1, c2 = st.columns([5, 1])
        c1.markdown(f"**#{h['rank']} {h['title']}**  \n`{h['sku']}` · {h['brand']} · {h['category']}")
        c2.markdown(f"**{badge}**  \n`{h['score']:.4f}`")
        st.caption(f"💲{h['price']:.2f} · {'✅ in stock' if h['in_stock'] else '⛔ out of stock'} · "
                   f"{'💧 waterproof' if h['waterproof'] else 'not waterproof'} · terrain: {h['terrain']}")
        st.write(h["description"])
        st.caption(f"Why: {h['explanation']}")


def latency_bar(lat: dict):
    parts = [("LLM Parse", lat["parse_ms"], "#f59e0b"), ("GPU BGE Encode", lat["encode_ms"], "#2563eb"),
             ("FAISS HNSW / BM25", lat["ann_search_ms"], "#10b981")]
    fig = go.Figure([go.Bar(y=["latency"], x=[v], name=f"{n} ({v:.1f} ms)", orientation="h", marker_color=c) for n, v, c in parts])
    fig.update_layout(barmode="stack", height=120, margin=dict(l=0, r=0, t=0, b=0), xaxis_title="ms",
                      legend=dict(orientation="h", y=-0.6))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Total: **{lat['total_ms']:.1f} ms**")


def run_search(query, mode, top_k, ef, use_llm, filters):
    body = {"query": query, "top_k": top_k, "mode": mode, "use_llm_parser": use_llm, "filters": filters, "ef_search": ef}
    return api("POST", "/api/v1/search", body)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🔎 Semantic & Concept Search")
health, via, _ = api("GET", "/api/v1/health")
st.sidebar.caption(f"Backend: **{via}**")
g = health["gpu"]
st.sidebar.write(f"GPU: **{g['device']}**")
st.sidebar.write("Qwen3 server: " + ("🟢 online" if health["llm"]["online"] else "🔴 offline (rule-based fallback)"))

tabs = st.tabs(["0 · End-to-End Flow", "1 · Search Explorer", "2 · Model Comparison", "3 · Enrichment & Fine-Tuning",
                "4 · Evaluation & Visuals", "5 · Telemetry & API"])
flow_tab, tabs = tabs[0], tabs[1:]


# ================================================================== TAB 0 (flow)
def _pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _dot_overview(st_: dict) -> str:
    m = {k: v["metrics"] for k, v in st_.items()}
    ev = m["7_evaluation"]["current"]
    tr = m["6_training"]
    nodes = [
        ("1", "1 Data generation", f"{m['1_data']['products']} SKUs · {m['1_data']['eval_queries']} gap queries\\nmax title overlap = {m['1_data']['max_title_overlap_tokens']}"),
        ("2", "2 Catalog enrichment", f"{m['2_enrichment']['records']} SKUs · src {m['2_enrichment']['source_counts']}\\ncosine {m['2_enrichment']['mean_cosine_before']:.3f} -> {m['2_enrichment']['mean_cosine_after']:.3f}"),
        ("3", "3 Encode + HNSW index", f"dim {m['3_index']['dim']} · M={m['3_index']['M']} efC={m['3_index']['efConstruction']}\\nself-recall@1 {m['3_index']['self_recall@1']:.2f} · {m['3_index']['dtype']}"),
        ("4", "4 Query understanding", f"LLM online: {m['4_parse']['llm_online']}\\nsource {','.join(m['4_parse']['sources'])}"),
        ("5", "5 Retrieval (BM25 / Dense / RRF)", f"p50 total {m['5_retrieval']['latency_ms']['total_ms']:.1f} ms\\nencode {m['5_retrieval']['latency_ms']['encode_ms']:.1f} ms · ann {m['5_retrieval']['latency_ms']['ann_ms']:.2f} ms"),
        ("6", "6 Contrastive fine-tuning", (f"val MRR {tr['baseline_val_mrr']:.3f} -> {tr['final_val_mrr']:.3f}\\n{tr['pairs']} pairs · {tr['optimizer_steps']} steps" if tr["trained"] else "not trained yet")),
        ("7", "7 Evaluation", f"Recall@10  BM25 {ev['BM25 Lexical']['Recall@10']:.2f} | Dense {ev['BGE-large Dense']['Recall@10']:.2f} | RRF {ev['Hybrid RRF']['Recall@10']:.2f}\\nMRR@10 dense {ev['BGE-large Dense']['MRR@10']:.2f}"),
    ]
    colors = ["#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3", "#e0e7ff", "#fee2e2", "#d1fae5"]
    d = ["digraph G {", "rankdir=TB; nodesep=0.3; ranksep=0.35; node [shape=box, style=\"rounded,filled\", fontname=Helvetica, fontsize=11, width=5]; edge [color=\"#64748b\"];"]
    for (i, t, sub), c in zip(nodes, colors):
        d.append(f'n{i} [label="{t}\\n{sub}", fillcolor="{c}"];')
    d += [f"n{i} -> n{i + 1};" for i in range(1, 7)] + ["n6 -> n3 [style=dashed, label=\"rebuild index\"];", "}"]
    return "\n".join(d)


def _dot_example(row: dict, parse: dict | None) -> str:
    dn, lx, hy = row["modes"]["dense"], row["modes"]["lexical"], row["modes"]["hybrid"]
    lat = dn["latency"]
    rk = lambda m: "miss (>10)" if m["target_rank"] is None else f"rank {m['target_rank']}"  # noqa: E731
    top = dn["top3"][0]
    q = row["query"].replace('"', "'")
    ptxt = (f"parse ({parse['source']}) {parse['parse_ms']:.1f} ms\\nfilters {parse['filters']}" if parse else "rule parse")
    return f"""digraph G {{ rankdir=LR; node [shape=box, style="rounded,filled", fontname=Helvetica, fontsize=10]; edge [color="#64748b"];
q [label="Query\\n{q}", fillcolor="#dbeafe"];
p [label="{ptxt}", fillcolor="#fef3c7"];
e [label="GPU BGE encode\\n{lat['encode_ms']:.1f} ms\\nunit vector, 1024-d", fillcolor="#dcfce7"];
a [label="FAISS HNSW\\n{lat['ann_search_ms']:.2f} ms\\ntop1 cos {top[1]:.3f}", fillcolor="#e0e7ff"];
b [label="BM25\\n{rk(lx)}", fillcolor="#e5e7eb"];
r [label="Dense: {rk(dn)}\\nHybrid RRF: {rk(hy)}\\nTarget: {row['target_title'][:34]}", fillcolor="#d1fae5"];
q -> p -> e -> a -> r; p -> b -> r; }}"""


with flow_tab:
    st.subheader("End-to-end flow: data → enrichment → index → query → retrieval → fine-tuning → evaluation")
    st.caption("Every stage shows its own metrics and two worked examples. Numbers come from `outputs/` (see `/api/v1/flow`).")
    if st.button("Refresh flow report (recomputes stage metrics)"):
        with st.spinner("Computing ..."):
            api("GET", "/api/v1/flow?refresh=1")
    rep, _, code = api("GET", "/api/v1/flow")
    if code != 200 or "stages" not in rep:
        st.error(rep)
        st.stop()
    stg = rep["stages"]
    st.graphviz_chart(_dot_overview(stg), use_container_width=False)

    # ---- stage 1
    m = stg["1_data"]["metrics"]
    with st.expander("① Data generation - synthetic catalog and zero-overlap benchmark", expanded=True):
        c = st.columns(5)
        c[0].metric("Products", m["products"]); c[1].metric("Gap queries", m["eval_queries"])
        c[2].metric("Validation queries", m["val_queries"]); c[3].metric("Max title overlap", m["max_title_overlap_tokens"])
        c[4].metric("In stock / waterproof", f"{m['in_stock_pct']}% / {m['waterproof_pct']}%")
        st.plotly_chart(px.bar(x=list(m["categories"].values()), y=list(m["categories"]), orientation="h", height=230,
                               labels={"x": "SKUs", "y": ""}), use_container_width=True)
        for col, ex in zip(st.columns(2), stg["1_data"]["examples"]):
            with col, st.container(border=True):
                st.markdown(f"**Query:** _{ex['query']}_  \n**Target:** {ex['target_title']} (`{ex['target_sku']}`)")
                st.caption(f"Shared tokens with title: **{ex['overlap_tokens']}** · description: {ex['raw_description']}")

    # ---- stage 2
    m = stg["2_enrichment"]["metrics"]
    with st.expander("② Catalog enrichment - shopper language added to each SKU", expanded=True):
        c = st.columns(5)
        c[0].metric("Records", m["records"]); c[1].metric("Source", ", ".join(f"{k}:{v}" for k, v in m["source_counts"].items()))
        c[2].metric("Avg synonyms / SKU", m["avg_buyer_synonyms"])
        c[3].metric("Mean cosine", f"{m['mean_cosine_after']:.3f}", f"{m['mean_cosine_after'] - m['mean_cosine_before']:+.3f} vs before")
        c[4].metric("Queries improved", f"{m['queries_improved_pct']}%")
        for col, ex in zip(st.columns(2), stg["2_enrichment"]["examples"]):
            with col, st.container(border=True):
                st.markdown(f"**{ex['title']}** · source `{ex['source']}`  \nQuery: _{ex['query']}_")
                st.caption(f"cosine to query: {ex['cosine_before']:.3f} → **{ex['cosine_after']:.3f}**")
                st.markdown("**Before**"); st.markdown("> " + ex["before"].replace("\n", " "))
                st.markdown("**After**"); st.markdown("> " + ex["after"].replace("\n", " "))

    # ---- stage 3
    m = stg["3_index"]["metrics"]
    with st.expander("③ Embedding & HNSW indexing", expanded=False):
        c = st.columns(5)
        c[0].metric("Vectors × dim", f"{m['ntotal']} × {m['dim']}"); c[1].metric("Encode time", f"{m['encode_seconds']} s")
        c[2].metric("HNSW build", f"{m['build_seconds']} s"); c[3].metric("Self-recall@1", f"{m['self_recall@1']:.2f}")
        c[4].metric("Index size", f"{m['index_file_mb']} MB")
        st.caption(f"Encoder `{Path(m['encoder']).name}` on {m['device']} ({m['dtype']}) · M={m['M']} efC={m['efConstruction']} "
                   f"efSearch={m['efSearch']} · metric {m['metric']} · GPU FAISS: {m['gpu_index']}")
        for col, ex in zip(st.columns(2), stg["3_index"]["examples"]):
            with col, st.container(border=True):
                st.markdown(f"**{ex['title']}**"); st.caption(f"L2 norm {ex['l2_norm']} · first dims {ex['embedding_head']}")

    # ---- stage 4
    m = stg["4_parse"]["metrics"]
    with st.expander("④ Query understanding (Qwen3 or rule-based fallback)", expanded=False):
        st.caption(f"Qwen3 online: **{m['llm_online']}** · source(s): {m['sources']} · mean parse {m['mean_parse_ms']} ms")
        for col, ex in zip(st.columns(2), stg["4_parse"]["examples"]):
            with col, st.container(border=True):
                st.markdown(f"**Raw:** _{ex['query']}_"); st.markdown(f"**Expanded:** {ex['expanded_query']}")
                st.json(ex["filters"]); st.caption(f"source {ex['source']} · {ex['parse_ms']} ms")

    # ---- stage 5
    m = stg["5_retrieval"]["metrics"]
    parse_by_q = {e["query"]: e for e in stg["4_parse"]["examples"]}
    with st.expander("⑤ Retrieval - BM25 vs BGE dense vs Hybrid RRF", expanded=True):
        lat = m["latency_ms"]
        c = st.columns(4)
        c[0].metric("P50 total", f"{lat['total_ms']:.1f} ms"); c[1].metric("P95 total", f"{m['p95_total_ms']:.1f} ms")
        c[2].metric("GPU encode P50", f"{lat['encode_ms']:.1f} ms"); c[3].metric("HNSW search P50", f"{lat['ann_ms']:.2f} ms")
        st.plotly_chart(px.line(pd.DataFrame(m["ef_sweep"]), x="efSearch", y="recall@10", markers=True, height=240,
                                title="Recall@10 vs HNSW efSearch"), use_container_width=True)
        for ex in stg["5_retrieval"]["examples"]:
            st.markdown(f"##### Example: _{ex['query']}_  → target **{ex['target_title']}**")
            st.graphviz_chart(_dot_example(ex, None), use_container_width=True)
            cols = st.columns(3)
            for col, (mode, label) in zip(cols, [("lexical", "BM25"), ("dense", "BGE dense"), ("hybrid", "Hybrid RRF")]):
                r = ex["modes"][mode]
                with col, st.container(border=True):
                    rk = r["target_rank"]
                    st.markdown(f"**{label}** - " + (f"✅ target at rank {rk}" if rk else "❌ target not in top 10"))
                    for t, sc in r["top3"]:
                        st.caption(f"{sc:.3f} · {t}")

    # ---- stage 6
    m = stg["6_training"]["metrics"]
    with st.expander("⑥ Contrastive fine-tuning (MultipleNegativesRankingLoss)", expanded=False):
        if not m["trained"]:
            st.info("No training run yet - use tab 3 or `python -m src.trainer`.")
        else:
            c = st.columns(5)
            c[0].metric("Training pairs", m["pairs"]); c[1].metric("Optimizer steps", m["optimizer_steps"])
            c[2].metric("Final loss", f"{m['final_loss']:.3f}")
            c[3].metric("Val MRR@10", f"{m['final_val_mrr']:.3f}", f"{m['final_val_mrr'] - m['baseline_val_mrr']:+.3f} vs base")
            c[4].metric("Accepted", str(m["accepted"]))
            st.caption(f"Pair sources: {m['pair_sources']} · benchmark SKUs held out: {m['heldout_benchmark_skus']} · {m['seconds']} s")
            for col, ex in zip(st.columns(2), stg["6_training"]["examples"]):
                with col, st.container(border=True):
                    st.markdown(f"**Query:** _{ex['query']}_  \n**Positive:** {ex['title']}")
            show_img(S.plots_dir / "contrastive_training_loss.png", "Training loss and validation MRR")

    # ---- stage 7
    ov = stg["7_evaluation"]["metrics"]
    st.markdown("### ⑦ Overall metrics")
    keys = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10", "Zero-Hit Rate"]
    rows = []
    for model, vals in ov["current"].items():
        rows.append({"model": model, "encoder": "fine-tuned" if "finetuned" in ov["current_encoder"] else "base",
                     **{k: round(vals[k], 3) for k in keys}})
    if "baseline" in ov:
        for model, vals in ov["baseline"].items():
            rows.append({"model": model, "encoder": "base (before training)", **{k: round(vals[k], 3) for k in keys}})
    df = pd.DataFrame(rows)
    st.dataframe(df.sort_values(["model", "encoder"]), use_container_width=True, hide_index=True)
    if "delta_vs_baseline" in ov:
        dd = pd.DataFrame(ov["delta_vs_baseline"]).T
        st.markdown("**Change vs base encoder (metric deltas)**")
        st.dataframe(dd.style.format("{:+.3f}"), use_container_width=True)
    plot_df = df.melt(id_vars=["model", "encoder"], value_vars=["Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10"])
    plot_df["series"] = plot_df["model"] + " · " + plot_df["encoder"]
    st.plotly_chart(px.bar(plot_df, x="variable", y="value", color="series", barmode="group", height=420,
                           title="All models x all metrics"), use_container_width=True)
    pc = pd.DataFrame({m_: {c_: v["Recall@10"] for c_, v in d.items()} for m_, d in ov["per_category"].items()})
    st.markdown("**Recall@10 by category**")
    st.dataframe(pc.style.format("{:.2f}"), use_container_width=True)

# ================================================================== TAB 1
with tabs[0]:
    st.subheader("Live semantic search explorer")
    cols = st.columns(len(EXAMPLES))
    for i, ex in enumerate(EXAMPLES):
        if cols[i].button(ex, key=f"pill{i}", use_container_width=True):
            st.session_state["q1"] = ex
    q = st.text_input("Query", key="q1", value=st.session_state.get("q1", EXAMPLES[0]))
    c1, c2, c3, c4 = st.columns(4)
    mode_l = c1.selectbox("Retrieval mode", list(MODE_LABEL))
    top_k = c2.slider("Top-K", 1, 20, 5)
    ef = c3.slider("HNSW efSearch", 16, 256, 64, step=16)
    use_llm = c4.toggle("Qwen3 query parser", value=False, help="Falls back to rules if the server is offline")
    f1, f2, f3 = st.columns(3)
    in_stock = f1.checkbox("In-stock only")
    wp = f2.checkbox("Waterproof only")
    maxp = f3.number_input("Max price (0 = no limit)", 0.0, 2000.0, 0.0, step=10.0)
    if st.button("Search", type="primary") or q:
        res, _, code = run_search(q, MODE_LABEL[mode_l], top_k, ef, use_llm,
                                  {"in_stock_only": in_stock, "waterproof": True if wp else None, "max_price": maxp or None})
        if code != 200:
            st.error(res)
        else:
            if res.get("parser_source"):
                st.info(f"Parser ({res['parser_source']}): `{res['expanded_query']}` · filters: {res['parsed_filters']}")
            latency_bar(res["latency"])
            for h in res["hits"]:
                product_card(h, res["mode"])
            if not res["hits"]:
                st.warning("No results.")

# ================================================================== TAB 2
with tabs[1]:
    st.subheader("BM25 vs BGE-large vs Hybrid RRF")
    q2 = st.text_input("Query", value=EXAMPLES[0], key="q2")
    k2 = st.slider("Top-K", 1, 10, 5, key="k2")
    cols = st.columns(3)
    for col, (label, mode) in zip(cols, [("BM25 Lexical", "lexical"), ("BGE-large Dense", "dense"), ("Hybrid RRF", "hybrid")]):
        res, _, code = run_search(q2, mode, k2, 64, False, {})
        with col:
            st.markdown(f"### {label}")
            if code != 200:
                st.error(res)
                continue
            st.caption(f"{res['latency']['total_ms']:.1f} ms")
            if not res["hits"]:
                st.error("❌ 0 hits - keyword search fails (no lexical overlap)")
            for h in res["hits"]:
                st.markdown(f"**{h['rank']}. {h['title']}**  \n<small>{h['score_type']} `{h['score']:.3f}` · {h['category']}</small>",
                            unsafe_allow_html=True)

# ================================================================== TAB 3
with tabs[2]:
    st.subheader("Offline catalog enrichment & fine-tuning studio")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Enrich a SKU (Qwen3 or fallback)")
        with st.form("enrich"):
            title = st.text_input("Title", "Acme Mudgrip 3 Trail Running Shoes")
            cat = st.selectbox("Category", ["Trail Running", "Road Running", "Hiking Boots", "Waterproof Outerwear",
                                            "Camping Gear", "Recovery Footwear"])
            desc = st.text_area("Description", "Deep 6 mm lugs, rock plate and a gaiter trap.")
            terrain = st.text_input("Terrain", "soft ground")
            wpf = st.checkbox("Waterproof")
            use_llm_e = st.checkbox("Use Qwen3 (if online)", value=True)
            go_ = st.form_submit_button("Enrich")
        if go_:
            out, _, code = api("POST", "/api/v1/enrich", {"title": title, "category": cat, "description": desc,
                                                         "terrain": terrain, "waterproof": wpf, "use_llm": use_llm_e})
            if code == 200:
                st.success(f"Enrichment source: {out['source']}")
                st.markdown("**Before**"); st.markdown("> " + out["before"].replace("\n", " "))
                st.markdown("**After**"); st.markdown("> " + out["after"].replace("\n", " "))
            else:
                st.error(out)
    with b:
        st.markdown("#### Synthetic training pairs")
        n_items = st.slider("SKUs to sample", 1, 10, 4)
        if st.button("Generate sample pairs"):
            from src.data_generator import load_catalog
            from src.llm_enricher import generate_training_pairs
            items = load_catalog()[:n_items]
            pairs = generate_training_pairs(items, 3, use_llm=True)
            st.dataframe(pd.DataFrame(pairs)[["query", "title", "source"]], use_container_width=True)
        st.markdown("#### GPU contrastive fine-tuning (MultipleNegativesRankingLoss)")
        ep = st.number_input("Epochs", 1, 10, 3)
        ms = st.number_input("Max steps (0 = full)", 0, 5000, 0)
        st.caption("Training reloads BGE-large in fp32 + autocast and rebuilds the index afterwards. "
                   "The checkpoint is only promoted if it beats baseline validation MRR.")
        if st.button("Start fine-tuning", type="primary"):
            with st.spinner("Training on GPU ..."):
                out, _, code = api("POST", "/api/v1/train", {"epochs": int(ep), "max_steps": int(ms) or None})
            st.json(out) if code == 200 else st.error(out)
    th = S.metrics_dir / "training_history.json"
    if th.exists():
        h = json.loads(th.read_text())
        st.markdown(f"**Last run:** baseline val MRR `{h['baseline_val_mrr']:.3f}` → final `{h['final_val_mrr']:.3f}` "
                    f"· accepted: `{h.get('accepted')}` · {h['seconds']} s")
    show_img(S.plots_dir / "contrastive_training_loss.png", "Contrastive training loss / validation MRR")

# ================================================================== TAB 4
with tabs[3]:
    st.subheader("Retrieval evaluation, plots & feature visualizations")
    if st.button("Re-run evaluation"):
        with st.spinner("Evaluating ..."):
            api("GET", "/api/v1/evaluate?refresh=1")
    ev, _, code = api("GET", "/api/v1/evaluate")
    if code == 200 and "models" in ev:
        rows = [{"model": m, "metric": k, "value": v} for m, d in ev["models"].items()
                for k, v in d.items() if k not in ("n_queries", "Zero-Hit Rate")]
        fig = px.bar(pd.DataFrame(rows), x="metric", y="value", color="model", barmode="group",
                     color_discrete_map={"BM25 Lexical": "#9aa5b1", "BGE-large Dense": "#2563eb", "Hybrid RRF": "#f59e0b"})
        st.plotly_chart(fig, use_container_width=True)
        sw = pd.DataFrame(ev["ef_sweep"])
        st.plotly_chart(px.line(sw, x="mean_ann_ms", y="recall@10", text="efSearch", markers=True,
                                title="HNSW efSearch: recall vs latency"), use_container_width=True)
    csvp = S.metrics_dir / "eval_metrics_summary.csv"
    if csvp.exists():
        st.dataframe(pd.read_csv(csvp), use_container_width=True)
    st.markdown("#### Saved artifacts")
    for p in sorted(S.plots_dir.glob("*.png")) + sorted(S.viz_dir.glob("*.png")):
        show_img(p, p.name)

# ================================================================== TAB 5
with tabs[4]:
    st.subheader("System telemetry, logs & API playground")
    health, _, _ = api("GET", "/api/v1/health")
    c1, c2, c3 = st.columns(3)
    g = health["gpu"]
    c1.metric("GPU", g["device"])
    c2.metric("VRAM alloc / total (MB)", f"{g['allocated_mb']:.0f} / {g['total_mb']:.0f}")
    c3.metric("CUDA / SM", f"{g['cuda_version']} / {g['compute_capability']}")
    st.markdown("**FAISS HNSW**"); st.json(health["faiss_index"])
    st.markdown("**Encoder**"); st.write(health["bge_model_path"])
    st.markdown("**Qwen3 endpoint**"); st.json(health["llm"])
    try:
        import subprocess
        smi = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout.strip()
        st.code(f"nvidia-smi (util %, mem used, mem total, temp): {smi}", language=None)
    except Exception:
        pass
    lc1, lc2 = st.columns(2)
    for col, name in ((lc1, "pipeline_execution.log"), (lc2, "api_requests.jsonl")):
        with col:
            st.markdown(f"**tail {name}**")
            out, _, _ = api("GET", f"/api/v1/logs?name={name}&n=25")
            st.code("\n".join(out.get("lines", [])) or "(empty)", language=None)
    st.markdown("#### API inspector")
    ep = st.selectbox("Endpoint", ["POST /api/v1/search", "GET /api/v1/health", "GET /api/v1/evaluate",
                                   "GET /api/v1/artifacts", "POST /api/v1/enrich"])
    default = {"POST /api/v1/search": {"query": "footwear for muddy trails", "top_k": 3, "mode": "dense"},
               "POST /api/v1/enrich": {"title": "Test Shoe", "category": "Trail Running", "description": "deep lugs"}}.get(ep, {})
    body = st.text_area("Request JSON", json.dumps(default, indent=2), height=140)
    if st.button("Send"):
        method, path = ep.split(" ")
        t0 = time.perf_counter()
        try:
            out, via2, code = api(method, path, json.loads(body) if method == "POST" else None)
            st.caption(f"{code} via {via2} in {(time.perf_counter() - t0) * 1000:.0f} ms")
            st.json(out)
        except Exception as e:  # noqa: BLE001
            st.error(e)
