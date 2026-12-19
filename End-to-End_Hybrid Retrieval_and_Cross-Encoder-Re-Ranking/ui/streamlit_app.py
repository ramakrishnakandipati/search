"""6-tab Streamlit workbench. Sidebar toggle: in-process engine or Flask API."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
import requests
import streamlit as st
from src.config import Paths, get_device, get_settings

st.set_page_config(page_title="Hybrid Retrieval + CE Re-Ranking", layout="wide")
PATHS = Paths()
SAMPLES = {"Exact SKU lookup": "KB-2824-MAX", "Semantic / synonym": "silent cordless keypad for macbook",
           "Multi-constraint": "quiet wireless mac keyboard under 150", "Hard-negative distractor": "windows wireless clicky keyboard"}


def _samples():
    """Curated sample queries: first eval query of each type (so they exist in whatever catalog is indexed)."""
    try:
        import json as _j
        pick = {}
        for line in open(PATHS.data / "qrels.jsonl", encoding="utf-8"):
            q = _j.loads(line); pick.setdefault(q["type"], q["query"])
        names = {"exact_sku": "Exact SKU lookup", "semantic": "Semantic / synonym", "multi_constraint": "Multi-constraint", "hard_negative": "Hard-negative distractor"}
        got = {names[t]: pick[t] for t in names if t in pick}
        return got or SAMPLES
    except Exception:
        return SAMPLES


STAGES = ["stage1_bm25_ms", "stage1_dense_ms", "stage2_rrf_ms", "stage3_ce_ms", "stage3_ltr_ms"]


@st.cache_resource(show_spinner="Loading engine (models + indexes)...")
def get_engine():
    from src.pipeline import SearchEngine
    return SearchEngine.load(PATHS)


class Backend:
    def __init__(self, mode, url):
        self.mode, self.url = mode, url.rstrip("/")

    def _post(self, path, payload):
        r = requests.post(self.url + path, json=payload, timeout=600); r.raise_for_status(); return r.json()

    def search(self, q, **kw):
        return self._post("/api/v1/search", {"query": q, **kw}) if self.mode == "API" else get_engine().search(q, **kw)

    def compare(self, q, **kw):
        if self.mode == "API": return self._post("/api/v1/compare", {"query": q, "final_top_k": kw.get("top_k", 10), "filters": kw.get("filters")})
        return get_engine().compare(q, **kw)

    def health(self):
        return requests.get(self.url + "/health", timeout=30).json() if self.mode == "API" else get_engine().health()

    def evaluate(self, n, onnx):
        if self.mode == "API": return self._post("/api/v1/evaluate", {"num_queries": n, "with_onnx": onnx})
        from src.data_generator import generate_queries
        from src.evaluation.benchmark import run_benchmark, train_meta_ranker
        e = get_engine(); qs = generate_queries(e.docs, n, 42)
        if e.ltr is None: train_meta_ranker(e, max(100, n), 42, qs)
        run_benchmark(e, qs, with_onnx=onnx); return {"status": "ok"}

    def judge(self, q, results):
        from src.evaluation.llm_judge import judge
        e = get_engine() if self.mode != "API" else None
        from src.llm_client import LocalLLM
        return judge(q, results, e.llm if e else LocalLLM(), PATHS)

    def rebuild(self, n):
        if self.mode == "API": return self._post("/api/v1/index/rebuild", {"num_docs": n})
        from src.data_generator import build_dataset
        from src.pipeline import SearchEngine
        df, _ = build_dataset(n, max(20, n // 10), 42, PATHS); get_engine.clear(); SearchEngine.build(df, PATHS); get_engine.clear()
        return {"status": "rebuilt", "documents": n}


# ------------------------------------------------------------------ sidebar
dm = get_device().info()
st.sidebar.title("Controls")
st.sidebar.markdown(f"**GPU:** :green[{dm['device']}]" if dm["cuda"] else "**GPU:** :red[CPU only]")
mode = st.sidebar.radio("Backend", ["In-process", "Flask API"], horizontal=True)
api_url = st.sidebar.text_input("API URL", f"http://127.0.0.1:{get_settings().api['port']}") if mode == "Flask API" else ""
be = Backend("API" if mode == "Flask API" else "local", api_url)
cfg = get_settings().retrieval
top_n = st.sidebar.slider("Stage 1 top_n", 10, 300, cfg["stage1_top_n"])
top_k = st.sidebar.slider("Stage 2 top_k (to CE)", 5, 100, cfg["stage2_top_k"])
final_k = st.sidebar.slider("Final top_k", 1, 30, cfg["final_top_k"])
rrf_k = st.sidebar.slider("RRF k", 1, 200, cfg["rrf_k"])
st.sidebar.subheader("Metadata pre-filters")
f_stock = st.sidebar.checkbox("In stock only"); f_cat = st.sidebar.selectbox("Category", ["(any)", "keyboard", "laptop", "monitor", "gpu", "headphones", "ssd", "mouse", "router"])
f_price = st.sidebar.number_input("Max price (0 = none)", 0.0, 10000.0, 0.0, 10.0)
use_onnx = st.sidebar.toggle("ONNX Runtime", False); bypass = st.sidebar.toggle("Dynamic Stage-3 bypass", True)
use_ltr = st.sidebar.toggle("Stage-3b business LTR", False); expand = st.sidebar.toggle("Qwen3 query expansion", False)
filters = {"in_stock": True if f_stock else None, "category": None if f_cat == "(any)" else f_cat, "max_price": f_price or None}
kw = dict(stage1_top_n=top_n, stage2_top_k=top_k, final_top_k=final_k, rrf_k=rrf_k, filters=filters, use_ltr_meta_ranker=use_ltr,
          use_onnx=use_onnx, enable_dynamic_bypass=bypass, enable_llm_query_expansion=expand)

st.title("Hybrid Retrieval + Cross-Encoder Re-Ranking")
if mode == "In-process" and not (PATHS.models / "docstore.parquet").exists():
    st.warning("No index found. Build one in Tab 5 or run `python scripts/run_end_to_end.py`.")
    n0 = st.number_input("Docs to generate", 50, 5000, 500)
    if st.button("Build index now"):
        with st.spinner("Generating + indexing..."): be.rebuild(int(n0))
        st.rerun()
    st.stop()

tabs = st.tabs(["1 Live search", "2 Stage diff", "3 Evaluation", "4 Qwen3 Studio", "5 Index & diagnostics", "6 End-to-end flows"])

# ------------------------------------------------------------------ tab 1
with tabs[0]:
    _S = _samples(); c = st.columns(len(_S))
    for col, (name, q) in zip(c, _S.items()):
        if col.button(name, width="stretch"): st.session_state["q"] = q
    query = st.text_input("Query", key="q", value=st.session_state.get("q", "quiet wireless mac keyboard under 150"))
    if query:
        try: res = be.search(query, **kw)
        except Exception as e: st.error(f"Search failed: {e}"); st.stop()
        lat = res["latency_ms"]
        m = st.columns(3); m[0].metric("Total", f"{lat['total_ms']:.0f} ms"); m[1].metric("Stage-3 bypassed", "yes" if res["stage3_bypassed"] else "no", res.get("bypass_reason") or None)
        m[2].metric("Retrieval query", res["retrieval_query"][:40])
        st.bar_chart(pd.DataFrame({"ms": [lat.get(s, 0) for s in STAGES]}, index=["1 BM25", "2 Dense", "3 RRF", "4 Cross-Encoder", "5 LTR"]))
        for r in res["results"]:
            with st.container(border=True):
                a, b = st.columns([5, 2])
                a.markdown(f"**#{r['final_rank']} {r['title']}**  \n`{r['sku']}` · {r['category']} · **${r['price']:.2f}** · " + (":green[in stock]" if r["in_stock"] else ":red[out of stock]"))
                d = r["rank_delta"]; arrow = f":green[▲ {d}]" if d > 0 else f":red[▼ {-d}]" if d < 0 else "="
                b.markdown(f"RRF #{r['rrf_rank']} → final #{r['final_rank']} {arrow}  \nBM25 #{r['bm25_rank'] or '–'} · Dense #{r['dense_rank'] or '–'}")
                if r["ce_prob"] is not None: b.progress(float(r["ce_prob"]), text=f"CE confidence {r['ce_prob']:.1%}")

# ------------------------------------------------------------------ tab 2
with tabs[1]:
    q2 = st.text_input("Query to compare", "quiet wireless mac keyboard", key="q2")
    if q2:
        cmp = be.compare(q2, top_k=final_k, stage1_top_n=top_n, stage2_top_k=top_k, rrf_k=rrf_k, filters=filters)
        rrf_rank = {d["doc_id"]: d["rank"] for d in cmp["strategies"]["hybrid_rrf"]}
        cols = st.columns(4)
        for col, (name, items) in zip(cols, cmp["strategies"].items()):
            col.subheader(name.replace("_", " "))
            for it in items:
                mv = ""
                if name == "hybrid_ce_rerank" and it["doc_id"] in rrf_rank:
                    dlt = rrf_rank[it["doc_id"]] - it["rank"]; mv = f" :green[▲{dlt}]" if dlt > 0 else f" :red[▼{-dlt}]" if dlt < 0 else ""
                elif name == "hybrid_ce_rerank": mv = " :blue[new]"
                col.markdown(f"{it['rank']}. `{it['sku']}`{mv}")
        ov = pd.Series(cmp["overlap"]).rename("top-k overlap"); st.bar_chart(ov, horizontal=True)

# ------------------------------------------------------------------ tab 3
with tabs[2]:
    mp = PATHS.metrics / "eval_metrics.csv"
    if mp.exists(): st.dataframe(pd.read_csv(mp).round(3), width="stretch", hide_index=True)
    else: st.info("No metrics yet.")
    lp = PATHS.metrics / "latency_benchmark.json"
    if lp.exists():
        import json
        L = json.loads(lp.read_text()); st.dataframe(pd.DataFrame(L["per_strategy_ms"]).T.round(2), width="stretch")
    nq = st.number_input("Queries", 10, 500, 50)
    if st.button("Run Benchmark Now"):
        with st.spinner("Evaluating (this loads the cross-encoder and runs all strategies)..."): be.evaluate(int(nq), True)
        st.rerun()
    for p in sorted(PATHS.plots.glob("*.png")): st.image(str(p), caption=p.name)

# ------------------------------------------------------------------ tab 4
with tabs[3]:
    from src.data_generator import llm_generate_products
    from src.llm_client import LocalLLM
    llm = get_engine().llm if mode == "In-process" else LocalLLM()
    st.caption(f"Local LLM `{llm.model}` at {llm.base_url}: " + ("online" if llm.is_online() else "offline, using deterministic mock fallback"))
    st.subheader("(a) Synthetic products and hard negatives")
    gc, gn = st.columns(2); cat = gc.selectbox("Category", ["keyboard", "laptop", "monitor", "gpu", "headphones", "ssd", "mouse", "router"]); n = gn.slider("Products", 3, 10, 5)
    if st.button("Generate with Qwen3"):
        g = llm_generate_products(llm, cat, n, seed=int(pd.Timestamp.now().timestamp()) % 1000); st.caption(f"source: {g['source']}")
        st.dataframe(pd.DataFrame(g["products"])); st.write("Queries"); st.dataframe(pd.DataFrame(g.get("queries", []))); st.write("Hard negatives"); st.dataframe(pd.DataFrame(g.get("hard_negatives", [])))
    st.subheader("(b) LLM-as-a-Judge: Hybrid RRF vs Cross-Encoder top-5")
    jq = st.text_input("Query to audit", "quiet wireless mac keyboard", key="jq")
    if st.button("Run judge audit"):
        cmp = be.compare(jq, top_k=5, stage1_top_n=top_n, stage2_top_k=top_k, rrf_k=rrf_k, filters=filters)
        docs = pd.read_parquet(PATHS.models / "docstore.parquet").set_index("doc_id")
        cc = st.columns(2)
        for col, name in zip(cc, ("hybrid_rrf", "hybrid_ce_rerank")):
            items = [{"doc_id": i["doc_id"], "title": i["title"], "sku": i["sku"], "price": float(docs.at[i["doc_id"], "price"])} for i in cmp["strategies"][name]]
            j = be.judge(jq, items); col.subheader(name.replace("_", " ")); col.metric("Mean grade (0-3)", f"{j['mean_grade']:.2f}"); col.caption(f"grader: {j['source']}")
            col.dataframe(pd.DataFrame([{"sku": it["sku"], "grade": g["grade"], "rationale": g["rationale"]} for it, g in zip(items, j["grades"])]), hide_index=True)

# ------------------------------------------------------------------ tab 5
with tabs[4]:
    h = be.health(); g = h.get("gpu", {})
    c = st.columns(4); c[0].metric("Documents", h.get("documents", 0)); c[1].metric("GPU", g.get("device", "-")); c[2].metric("VRAM used", f"{g.get('vram_used_gb', 0)} / {g.get('vram_total_gb', 0)} GB"); c[3].metric("FAISS", "GPU" if h.get("faiss_gpu") else "CPU HNSW")
    st.json(h)
    ds = PATHS.models / "docstore.parquet"
    if ds.exists(): st.dataframe(pd.read_parquet(ds).drop(columns=["text"], errors="ignore").sample(min(25, len(pd.read_parquet(ds))), random_state=1), width="stretch")
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Export Cross-Encoder to ONNX"):
            if mode == "Flask API": st.info("Use 'Run Benchmark Now' in Tab 3 (runs export + benchmark through the API).")
            else:
                with st.spinner("Exporting..."): st.json(get_engine().ce.export_to_onnx(PATHS.models / "cross_encoder.onnx")); get_engine()._onnx = None
    with b2:
        nd = st.number_input("Docs for rebuild", 50, 5000, 500)
        if st.button("Rebuild indexes (regenerate catalog)"):
            with st.spinner("Rebuilding..."): st.json(be.rebuild(int(nd)))

# ------------------------------------------------------------------ tab 6
def flow_dot(path, skipped=()):
    lab = {"query": "Query", "filter": "Metadata\\npre-filter", "llm_rewrite": "Qwen3\\nrewrite", "bm25": "Stage 1a\\nBM25", "dense": "Stage 1b\\nBGE dense",
           "rrf": "Stage 2\\nRRF", "bypass": "Dynamic\\nbypass", "ce": "Stage 3\\nCross-Encoder", "ltr": "Stage 3b\\nLTR", "onnx": "Stage 3\\nONNX CE",
           "judge": "Qwen3\\njudge", "results": "Results"}
    d = ["digraph G {rankdir=LR; bgcolor=transparent; node [shape=box, style=\"rounded,filled\", fontname=Helvetica, fontsize=11, color=\"#0072b2\", fillcolor=\"#dff0ff\"]; edge [color=\"#666666\"];"]
    for n in path: d.append(f'{n} [label="{lab[n]}"];')
    for n in skipped: d.append(f'{n} [label="{lab[n]}\\n(skipped)", style="rounded,dashed", fillcolor="#eeeeee", color="#999999"];')
    seq = [n for n in path if n != "dense"]
    for a, b in zip(seq, seq[1:]):
        if a == "filter" and b == "bm25":
            d.append("filter -> bm25; filter -> dense;")
        elif a == "bm25":
            d.append(f"bm25 -> {b}; dense -> {b};")
        else:
            d.append(f"{a} -> {b};")
    for n in skipped: d.append(f"rrf -> {n} [style=dashed, color=\"#bbbbbb\"];")
    return "\n".join(d) + "}"


def fmt_table(rows, pct=("recall@20", "recall@100", "mrr@10", "ndcg@10", "biz_ndcg@10")):
    df = pd.DataFrame(rows)
    for c in df.columns:
        if df[c].dtype.kind == "f": df[c] = df[c].round(3)
    return df


with tabs[5]:
    import json as _json
    fp = PATHS.metrics / "flows_report.json"
    if not fp.exists():
        st.info("No flows report yet.")
        if mode == "In-process" and st.button("Generate flows report (about 1-2 min)"):
            with st.spinner("Running 8 flows on the eval queries..."):
                from src.data_generator import load_dataset
                from src.flows import run_flows
                run_flows(get_engine(), load_dataset(PATHS)[1], PATHS)
            st.rerun()
    else:
        FR = _json.loads(fp.read_text(encoding="utf-8"))
        st.subheader("Overall system metrics")
        st.caption(f"{FR['n_queries']} queries over {FR['n_docs']} docs; each stage of the full pipeline scored on the same queries. Latency p50 per strategy (Stage 1 runs in parallel).")
        ov = FR["overall_system"]; lat = ov["latency_per_strategy_ms"]
        nice = {"bm25_only": "BM25", "dense_only": "Dense", "hybrid_rrf": "Hybrid RRF", "hybrid_ce": "Hybrid + CE", "hybrid_ce_bypass": "Hybrid + CE (bypass)", "hybrid_ce_ltr": "Hybrid + CE + LTR"}
        rows = [{"strategy": nice[k], **v, "p50 ms": lat[k]["p50"], "p95 ms": lat[k]["p95"]} for k, v in ov["overall"].items()]
        st.dataframe(fmt_table(rows), hide_index=True, width="stretch")
        best = ov["overall"]["hybrid_ce"]; rr = ov["overall"]["hybrid_rrf"]
        c = st.columns(4); c[0].metric("NDCG@10 (Hybrid + CE)", f"{best['ndcg@10']:.3f}", f"{best['ndcg@10'] - rr['ndcg@10']:+.3f} vs RRF")
        c[1].metric("MRR@10 (Hybrid + CE)", f"{best['mrr@10']:.3f}", f"{best['mrr@10'] - rr['mrr@10']:+.3f} vs RRF"); c[2].metric("Recall@100", f"{best['recall@100']:.3f}")
        c[3].metric("Bypass rate", f"{ov['bypass_rate']:.0%}")
        bt = pd.DataFrame({t: m["ndcg@10"] for t, m in ov["by_type"]["hybrid_ce"].items()}, index=["Hybrid + CE"])
        bt.loc["Hybrid RRF"] = {t: m["ndcg@10"] for t, m in ov["by_type"]["hybrid_rrf"].items()}
        st.caption("NDCG@10 by query type"); st.dataframe(bt.round(3), width="stretch")
        st.divider()
        ids = list(FR["flows"])
        fid = st.radio("Flow", ids, format_func=lambda i: f"{i} · {FR['flows'][i]['title']}", horizontal=True, key="flow_pick")
        F = FR["flows"][fid]
        st.markdown(f"### Flow {fid} · {F['title']}"); st.write(F["desc"])
        st.graphviz_chart(flow_dot(F["path"], ["ce"] if fid == "A" else []))
        st.markdown("#### Stage-level metrics")
        if F["stage_metrics"]:
            st.dataframe(fmt_table(F["stage_metrics"]), hide_index=True, width="stretch")
        else:
            st.warning("skipped")
        st.markdown("#### Flow-level metrics (overall for this flow)")
        items = list(F["overall"].items()); cols = st.columns(min(4, len(items)))
        for i, (k_, v_) in enumerate(items):
            if isinstance(v_, float): v_ = f"{v_:.1%}" if ("rate" in k_ or "agreement" in k_ or "overlap" in k_) else f"{v_:+.3f}" if ("delta" in k_ or "gain" in k_) else f"{v_:.3f}"
            cols[i % len(cols)].metric(k_, str(v_))
        st.markdown("#### Worked examples")
        for n, ex in enumerate(F["examples"], 1):
            with st.expander(f"Example {n}: {ex['query']}", expanded=True):
                lat_ = ex.get("latency_ms", {}); st.caption("latency: " + ", ".join(f"{k_.replace('_ms', '')} {v_:.1f} ms" for k_, v_ in lat_.items() if v_) + (" · Stage 3 bypassed" if ex.get("bypassed") else ""))
                for stp in ex["steps"]:
                    st.markdown(f"**{stp['stage']}**" + (f" · {stp['ms']} ms" if "ms" in stp else "") + f" · {stp['detail']}")
                    if stp.get("top"):
                        t_ = pd.DataFrame(stp["top"]); t_ = t_.rename(columns={"rel": "grade"}); st.dataframe(t_, hide_index=True, width="stretch")
