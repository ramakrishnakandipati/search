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
from src.flows import FLOW_BLURBS, FLOW_ORDER, FLOW_TITLES, run_all_flows  # noqa: E402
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
                "4 · IR Benchmark", "5 · Catalog & GPU", "6 · End-to-End Flow"])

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
        st.bar_chart(df.T, stack=False)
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


# ------------------------------------------------------------------ tab 6 · end-to-end flow
FLOW_GRAPH = """
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f1f5f9", color="#94a3b8", fontname="Helvetica"];
  A [label="A · Data & benchmark\\ncatalog.jsonl / queries.jsonl"];
  B [label="B · Index build\\nBM25 + SPLADE + BGE/FAISS"];
  C [label="C · Hybrid search\\nroute > sparse|dense > RRF > rerank"];
  D [label="D · Offline evaluation\\nRecall / MRR / NDCG by slice"];
  E [label="E · Live ingestion\\nupsert > searchable now"];
  A -> B -> C -> D; E -> C [style=dashed]; E -> B [style=dashed, label="updates"]; }
"""


def _fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if abs(v) <= 1:
            return f"{v:.3f}"
        return f"{v:,.3f}".rstrip("0").rstrip(".") if abs(v) < 100 else f"{v:,.1f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def metric_grid(metrics: dict, per_row: int = 6) -> None:
    short = {k: v for k, v in metrics.items() if len(_fmt(v)) <= 11}
    longer = {k: v for k, v in metrics.items() if k not in short}
    items = list(short.items())
    for i in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for c, (k, v) in zip(cols, items[i:i + per_row]):
            c.metric(k.replace("_", " "), _fmt(v))
    for k, v in longer.items():
        st.caption(f"**{k.replace('_', ' ')}:** {v}")


def stages_block(flow: dict) -> None:
    st.markdown("##### Metrics at each stage")
    for stg in flow["stages"]:
        with st.container(border=True):
            st.markdown(f"**{stg['stage']}**")
            metric_grid(stg["metrics"])


def render_flow(flow: dict) -> None:
    name = flow["name"]
    with st.container(key=f"flow_{name}"):
        st.subheader(FLOW_TITLES[name])
        st.caption(f"{FLOW_BLURBS[name]}  ·  ran in {flow.get('seconds', '?')} s")
        stages_block(flow)
        st.markdown(f"##### Worked examples ({len(flow['examples'])})")
        ex = flow["examples"]
        if name == "data_generation":
            docs = [e for e in ex if e["kind"] == "catalog document"]
            cols = st.columns(max(len(docs), 1))
            for c, e in zip(cols, docs):
                with c.container(border=True):
                    st.markdown(f"**{e['label']}**")
                    st.json(e["input"], expanded=False)
                    st.caption(e["explain"])
            qrows = [{"slice": e["input"]["slice"], "query": e["input"]["query"], "variant": e["input"]["variant"],
                      "relevant docs": e["input"]["relevant_docs"],
                      "e.g.": "; ".join(e["input"]["relevant_examples"][:2])} for e in ex if e["kind"] == "benchmark query"]
            st.dataframe(pd.DataFrame(qrows), hide_index=True, width="stretch")
        elif name == "index_build":
            rows = [{"example": e["label"], "indexed as": ", ".join(e["input"]["indexed_as"]),
                     "typed as": ", ".join(e["input"]["typed_as"]), "shared": ", ".join(e["input"]["shared_tokens"])}
                    for e in ex if e["kind"] == "tokenizer"]
            st.markdown("**SKU tokenizer** — hyphenated and stripped spellings meet on shared tokens")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            cols = st.columns(2)
            for c, e in zip(cols, [e for e in ex if e["kind"] == "SPLADE expansion"]):
                with c.container(border=True):
                    st.markdown(f"**SPLADE expansion · “{e['label']}”**")
                    st.write(" · ".join(e["input"]["top_terms"]))
            if flow.get("artifacts_mb"):
                st.caption("Persisted artifacts (MB): " + ", ".join(f"{k} {v}" for k, v in flow["artifacts_mb"].items()))
        elif name == "hybrid_search":
            lat = flow["latency"]
            st.caption(f"Latency over {flow['sample_queries']} stratified queries (ms, mean / p95): "
                       + " · ".join(f"{k.replace('_ms', '')} {v['mean']}/{v['p95']}" for k, v in lat.items()))
            for e in ex:
                with st.container(border=True):
                    st.markdown(f"**{e['kind']} · “{e['query']}”** — {e['total_ms']} ms")
                    st.success(f"Ground-truth rank trace: {e['trace']}")
                    rows = []
                    for sg in e["stages"]:
                        m = sg["metrics"]
                        if sg["stage"] == "route":
                            rows.append({"stage": "route", "ms": "", "ground-truth rank": "",
                                         "details / top-3 results": f"{m['route']} · sparse {m['sparse_weight']} / dense "
                                                                    f"{m['dense_weight']} · codes: {m['detected_codes']}"})
                        else:
                            rows.append({"stage": sg["stage"], "ms": _fmt(m["ms"]),
                                         "ground-truth rank": _fmt(m["ground_truth_rank"]),
                                         "details / top-3 results": " | ".join(sg["top3"]) if sg.get("top3") else "(no lexical match)"})
                    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                                 column_config={"ms": st.column_config.TextColumn(width="small"),
                                                "ground-truth rank": st.column_config.TextColumn(width="small"),
                                                "details / top-3 results": st.column_config.TextColumn(width="large")})
        elif name == "evaluation":
            lad = pd.DataFrame(flow["ladder"]).set_index("method")
            st.markdown("**Quality ladder** (overall, then NDCG@10 per slice)")
            st.dataframe(lad.style.highlight_max(axis=0, color="#bbf7d0").format("{:.3f}"), width="stretch")
            st.bar_chart(lad[["ndcg@10", "recall@20", "mrr@10"]], stack=False)
            rows = [{"case": e["kind"], "slice": e["slice"], "query": e["query"], "BM25 rank": _fmt(e["bm25_rank"]),
                     "dense rank": _fmt(e["dense_rank"]), "hybrid rank": _fmt(e["hybrid_rank"]),
                     "ground truth": e["ground_truth"]} for e in ex]
            st.markdown("**Mined cases** — rank of the first relevant document")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        elif name == "live_ingestion":
            for e in ex:
                with st.container(border=True):
                    st.markdown(f"{'✅' if e['passed'] else '❌'} **{e['label']}**")
                    st.caption(f"expectation: {e['expectation']} · catalog {e['catalog_before']} → {e['catalog_after']}"
                               f" · upsert {e['upsert_ms']} ms (" + ", ".join(
                                   f"{k.replace('_ms', '')} {v}" for k, v in e["stage_ms"].items() if k != "persist_ms") + ")")
                    st.dataframe(pd.DataFrame({"query": e["queries"], "rank before": [_fmt(r) for r in e["rank_before"]],
                                               "rank after": [_fmt(r) for r in e["rank_after"]],
                                               "query ms": e["query_ms_after"]}), hide_index=True, width="stretch")


def render_overall(res: dict) -> None:
    o = res["overall"]
    with st.container(key="flow_overall"):
        st.subheader("Overall metrics")
        lat = o.get("latency_ms", {})
        metric_grid({"catalog products": o.get("catalog_products"), "benchmark queries": o.get("benchmark_queries"),
                     "index build s": o.get("build_seconds"), "reload s": o.get("reload_seconds"),
                     "mean query ms": lat.get("total_ms"), "p95 query ms": o.get("p95_total_ms"),
                     "ingest ms": o.get("ingest_ms"), "query after ingest ms": o.get("query_after_ingest_ms"),
                     "GPU": o["gpu"].get("device_name"), "precision": o["gpu"].get("precision")}, per_row=5)
        left, right = st.columns([3, 2])
        with left:
            q = pd.DataFrame(o.get("quality", {})).T
            if not q.empty:
                st.markdown("**Retrieval quality (overall, 400-query benchmark)**")
                st.dataframe(q.style.highlight_max(axis=0, color="#bbf7d0").format("{:.3f}"), width="stretch")
        with right:
            if lat:
                st.markdown("**Mean latency per stage (ms)**")
                st.bar_chart(pd.Series({k.replace("_ms", ""): v for k, v in lat.items() if k != "total_ms"}))
        vb = o.get("hybrid_vs_branches")
        if vb:
            st.caption(f"Per-query fusion check on {vb['queries_mined']} sampled queries: matches the better branch on "
                       f"{vb['matches_better_branch']}, beats the weaker branch on {vb['beats_weaker_branch']}, "
                       f"worse than the better branch on {vb['worse_than_better_branch']}.")
        st.markdown("**Checks**  " + "  ".join(("✅ " if c["passed"] else "❌ ") + c["check"] + "  ·" for c in o["checks"]))


with tabs[5]:
    st.subheader("End-to-end flow")
    st.caption("Five flows, each with metrics at every stage and worked examples, then an overall scorecard. "
               "Flow E ingests demo products on a snapshot and rolls the index back, so your catalog is unchanged.")
    st.graphviz_chart(FLOW_GRAPH)
    report_file = pipe.settings.paths.abs("metrics_dir") / "flows_report.json"
    c1, c2 = st.columns([1, 3])
    flow_rerank = c1.checkbox("Include reranker", True, key="flow_rerank")
    if c2.button("▶ Run all five flows", type="primary", key="run_flows"):
        with st.spinner("Running flows A–E…"):
            st.session_state["flows"] = run_all_flows(pipe, use_reranker=flow_rerank)
            report_file.parent.mkdir(parents=True, exist_ok=True)
            report_file.write_text(json.dumps(st.session_state["flows"], indent=2), encoding="utf-8")
    if "flows" not in st.session_state and report_file.exists():
        st.session_state["flows"] = json.loads(report_file.read_text(encoding="utf-8"))
    res = st.session_state.get("flows")
    if res:
        st.caption(f"Last run {res['generated_at']} · {res['total_seconds']} s")
        render_overall(res)
        for name in FLOW_ORDER:
            render_flow(res["flows"][name])
    else:
        st.info("Click “Run all five flows” to generate the report.")
