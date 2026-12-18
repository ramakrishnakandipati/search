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

tabs = st.tabs(["1 · Search Explorer", "2 · Model Comparison", "3 · Enrichment & Fine-Tuning",
                "4 · Evaluation & Visuals", "5 · Telemetry & API"])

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
                st.markdown("**Before**"); st.code(out["before"], language=None)
                st.markdown("**After**"); st.code(out["after"], language=None)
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
                     color_discrete_sequence=["#9aa5b1", "#2563eb", "#f59e0b"])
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
