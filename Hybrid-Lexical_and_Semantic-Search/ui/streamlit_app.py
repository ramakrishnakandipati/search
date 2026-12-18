"""Streamlit dashboard for the hybrid search platform (talks to the pipeline in-process)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import load_settings  # noqa: E402
from src.evaluator import (METHOD_LABELS, METRICS, SLICE_LABELS, Evaluator, load_queries,  # noqa: E402
                           plot_report, save_report)
from src.gpu_utils import gpu_info  # noqa: E402
from src.pipeline import HybridSearchPipeline  # noqa: E402

st.set_page_config(page_title="Hybrid Search Platform", page_icon="🔎", layout="wide")

PRESETS = ["footwear for muddy trails", "PRT-4092-B", "Krova ultralight stove", "XJ900REV2"]
ENGINES = {"BM25": "bm25", "SPLADE": "splade", "BM25 + SPLADE": "both"}


@st.cache_resource(show_spinner="Loading indexes…")
def get_pipeline() -> HybridSearchPipeline:
    p = HybridSearchPipeline(load_settings())
    try:
        p.load(warmup=True)
    except FileNotFoundError:
        pass
    return p


def build_index(p: HybridSearchPipeline) -> None:
    path = p.settings.paths.abs("catalog")
    if not path.exists():
        from data.generate_catalog import main as generate
        generate([])
    docs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l]
    with st.spinner(f"Building BM25 + SPLADE + BGE/FAISS indexes for {len(docs)} docs…"):
        p.build(docs)


def badge_html(text: str, kind: str) -> str:
    colors = {"sparse": "#2563eb", "dense": "#d97706", "rrf": "#059669", "rescue": "#db2777", "mute": "#6b7280"}
    return (f"<span style='background:{colors[kind]};color:#fff;padding:2px 8px;border-radius:10px;"
            f"font-size:0.78rem;margin-right:4px'>{text}</span>")


def hit_card(h: dict, show_badge: bool = True, rescued: bool = False) -> None:
    with st.container(border=True):
        head = f"**#{h['rank']}  {h['title']}**"
        st.markdown(head + ("  ✨ *rescued by hybrid*" if rescued else ""))
        bits = []
        if show_badge:
            if h.get("sparse_rank"):
                bits.append(badge_html(f"Sparse #{h['sparse_rank']}", "sparse"))
            if h.get("dense_rank"):
                bits.append(badge_html(f"Dense #{h['dense_rank']}", "dense"))
            if h.get("rrf_rank"):
                bits.append(badge_html(f"→ RRF #{h['rrf_rank']}", "rrf"))
            if h.get("rerank_score") is not None:
                bits.append(badge_html(f"rerank {h['rerank_score']:.2f}", "rescue"))
        bits.append(badge_html(h["sku"] or "no sku", "mute"))
        st.markdown(" ".join(bits), unsafe_allow_html=True)
        st.caption(f"{h['brand']} · {h['category']} · matched: {', '.join(h['matched_tokens']) or '—'}")
        scores = []
        if h.get("sparse_score") is not None:
            scores.append(f"sparse {h['sparse_score']}")
        if h.get("dense_score") is not None:
            scores.append(f"dense {h['dense_score']}")
        if h.get("rrf_score"):
            scores.append(f"rrf {h['rrf_score']}")
        if scores:
            st.caption(" · ".join(scores))
        with st.expander("description"):
            st.write(h["description"])


def timing_row(t: dict) -> None:
    cols = st.columns(5)
    for c, k in zip(cols, ("sparse_ms", "dense_ms", "rrf_ms", "rerank_ms", "total_ms")):
        c.metric(k, f"{t.get(k, 0):.1f}")


pipe = get_pipeline()

# ------------------------------------------------------------------ sidebar
sb = st.sidebar
sb.title("🔎 Search controls")
engine_label = sb.radio("Sparse engine", list(ENGINES), index=0, help="Lexical branch of the dual index")
sparse_mode = ENGINES[engine_label]
rrf_k = sb.slider("RRF k", 1, 200, pipe.settings.rrf.k)
auto_route = sb.toggle("Auto SKU routing", True, help="Regex SKU detector shifts weights to sparse 2.0 / dense 0.5")
manual = sb.checkbox("Manual weights (override router)", False)
sw = sb.slider("Sparse weight", 0.0, 4.0, 1.0, 0.1, disabled=not manual)
dw = sb.slider("Dense weight", 0.0, 4.0, 1.2, 0.1, disabled=not manual)
use_rerank = sb.toggle("Cross-encoder reranker (bge-reranker-large)", False)
top_k = sb.slider("Top-K", 1, 30, 10)
pool = sb.slider("Candidate pool", 20, 500, pipe.settings.rrf.candidate_pool, 10)
common = dict(top_k=top_k, candidate_pool=pool, sparse_mode=sparse_mode, rrf_k=rrf_k,
              sparse_weight=sw if manual else None, dense_weight=dw if manual else None, auto_route=auto_route)

st.title("GPU Hybrid Lexical + Semantic Search")
if not pipe.ready:
    st.warning("No index is loaded yet.")
    if st.button("Build indexes from the synthetic catalog", type="primary"):
        build_index(pipe)
        st.rerun()
    st.stop()
if sparse_mode in ("splade", "both") and len(pipe.splade) == 0:
    st.error("SPLADE index is not built — rebuild the indexes or choose BM25.")
    st.stop()

tabs = st.tabs(["1 · Hybrid Search", "2 · Retrieval Comparator", "3 · Token Inspector",
                "4 · IR Benchmark", "5 · Catalog & GPU"])

# ------------------------------------------------------------------ tab 1
with tabs[0]:
    st.session_state.setdefault("q", PRESETS[0])
    cols = st.columns(len(PRESETS))
    for c, preset in zip(cols, PRESETS):
        c.button(preset, key=f"preset_{preset}", width="stretch",
                 on_click=lambda v=preset: st.session_state.update(q=v))
    q = st.text_input("Query", key="q", placeholder="SKU, part number, brand or natural language")
    if q.strip():
        res = pipe.search(q, use_reranker=use_rerank, **common)
        r = res["routing"]
        st.caption(f"Route: **{r['route']}** · weights sparse={r['sparse_weight']} / dense={r['dense_weight']}"
                   + (f" · detected codes: {', '.join(r['detected_codes'])}" if r["detected_codes"] else "")
                   + (" · reranked" if res["reranked"] else ""))
        for k in ("warning", "note"):
            if res.get(k):
                st.info(res[k])
        timing_row(res["timings"])
        for h in res["hits"]:
            hit_card(h)
    else:
        st.info("Enter a query or click a preset.")

# ------------------------------------------------------------------ tab 2
with tabs[1]:
    st.caption("One retrieval pass, three views. ✨ marks hybrid results missing from a single index's top-K.")
    cq = st.text_input("Query", value=st.session_state.get("q", PRESETS[0]), key="cq")
    if cq.strip():
        cmp = pipe.compare(cq, **common)
        timing_row(cmp["timings"])
        c1, c2, c3 = st.columns(3)
        c1.subheader(f"Lexical sparse only ({engine_label})")
        c2.subheader("Dense semantic only")
        c3.subheader("Hybrid RRF fusion")
        with c1:
            if not cmp["sparse_only"]:
                st.warning("No lexical matches (zero-hit guard).")
            for h in cmp["sparse_only"]:
                hit_card(h, show_badge=False)
        with c2:
            for h in cmp["dense_only"]:
                hit_card(h, show_badge=False)
        with c3:
            for h in cmp["hybrid"]:
                hit_card(h, rescued=h["rescued"])
        n = sum(h["rescued"] for h in cmp["hybrid"])
        st.success(f"{n} of {len(cmp['hybrid'])} hybrid results were rescued from at least one single-index miss.")

# ------------------------------------------------------------------ tab 3
with tabs[2]:
    tq = st.text_input("Text to inspect", value="PRT-4092-B footwear for trails", key="tq")
    if tq.strip():
        info = pipe.inspect(tq)
        st.markdown(f"**Router:** `{info['route']['route']}` — sparse {info['route']['sparse_weight']} / "
                    f"dense {info['route']['dense_weight']}")
        left, right = st.columns(2)
        with left:
            st.subheader("SKU-aware tokenizer")
            st.dataframe(pd.DataFrame(info["runs"]).rename(columns={"is_code": "SKU-like?"}),
                         hide_index=True, width="stretch")
            st.caption("Hyphenated and stripped forms are both indexed, so `PRT-4092-B` and `PRT4092B` match each other.")
        with right:
            st.subheader("SPLADE expansion")
            exp = info.get("splade_expansion") or []
            if exp:
                df = pd.DataFrame(exp)
                st.bar_chart(df.set_index("token")["weight"])
                st.dataframe(df, hide_index=True, width="stretch")
            else:
                st.info(info.get("splade_error", "No expansion available."))

# ------------------------------------------------------------------ tab 4
with tabs[3]:
    mdir = pipe.settings.paths.abs("metrics_dir")
    report_path = mdir / "eval_report.json"
    c1, c2, c3 = st.columns([1, 1, 2])
    do_rerank = c1.checkbox("Include reranker", True)
    max_q = c2.number_input("Max queries (0 = all)", 0, 5000, 0)
    if c3.button("Run offline evaluation", type="primary"):
        queries = load_queries(pipe.settings.paths.abs("queries"))
        if max_q:
            queries = queries[:int(max_q)]
        bar = st.progress(0.0)
        report = Evaluator(pipe).run(queries, with_rerank=do_rerank,
                                     progress=lambda i, n: bar.progress(i / n))
        save_report(report, mdir)
        plot_report(report, pipe.settings.paths.abs("plots_dir"))
        st.success("Evaluation complete.")
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        st.caption(f"{report['n_queries']} queries · {report['slice_counts']} · generated {report['generated_at']}")
        metric = st.selectbox("Metric", METRICS, index=3)
        rows = []
        for m, per in report["metrics"].items():
            rows.append({"Method": METHOD_LABELS.get(m, m),
                         **{SLICE_LABELS[s]: per[s][metric] for s in SLICE_LABELS if s in per}})
        df = pd.DataFrame(rows).set_index("Method")
        st.dataframe(df.style.highlight_max(axis=0, color="#bbf7d0").format("{:.3f}"), width="stretch")
        st.bar_chart(df.T)
        with st.expander("Saved comparison charts"):
            for p in sorted(pipe.settings.paths.abs("plots_dir").glob("*.png")):
                st.image(str(p), caption=p.name)
    else:
        st.info("No evaluation report yet — run the evaluation above.")

# ------------------------------------------------------------------ tab 5
with tabs[4]:
    left, right = st.columns(2)
    with left:
        st.subheader("Ingest a product")
        with st.form("ingest", clear_on_submit=False):
            sku = st.text_input("SKU / part number", "NEW-9001-X")
            title = st.text_input("Title", "Krova Thermal Flask NEW-9001-X")
            brand = st.text_input("Brand", "Krova")
            category = st.text_input("Category", "outdoor")
            desc = st.text_area("Description", "Vacuum flask that keeps soup hot on glacier expeditions.")
            oem = st.text_input("OEM codes (comma separated)", "")
            go = st.form_submit_button("Add to live indexes", type="primary")
        if go:
            try:
                out = pipe.upsert([{"sku": sku, "title": title, "brand": brand, "category": category,
                                    "description": desc, "oem_codes": [x.strip() for x in oem.split(",") if x.strip()]}])
                st.session_state["last_sku"] = sku
                st.success(f"Indexed as {out['doc_ids'][0]} — catalog now {out['catalog_size']} products.")
            except ValueError as exc:
                st.error(str(exc))
        probe = st.text_input("Test query", value=st.session_state.get("last_sku", ""), key="probe")
        if probe.strip():
            res = pipe.search(probe, **{**common, "top_k": 3})
            timing_row(res["timings"])
            for h in res["hits"]:
                hit_card(h)
    with right:
        st.subheader("GPU telemetry")
        if st.button("Refresh"):
            st.rerun()
        g = gpu_info(pipe.settings.models.fp16)
        st.metric("Device", g["device_name"])
        a, b, c = st.columns(3)
        a.metric("Precision", g["precision"])
        b.metric("VRAM allocated", f"{g['vram_allocated_mb']} MB")
        c.metric("VRAM reserved", f"{g['vram_reserved_mb']} MB")
        if g["cuda_available"]:
            st.progress(min(1.0, g["vram_reserved_mb"] / max(g["vram_total_mb"], 1)),
                        text=f"{g['vram_reserved_mb']:.0f} / {g['vram_total_mb']:.0f} MB reserved")
        st.json(g, expanded=False)
        st.subheader("Index statistics")
        st.json(pipe.stats(), expanded=False)
