"""5-tab Streamlit workbench: typeahead sandbox, cascade X-ray, trie explorer, eval dashboard, batch analyzer."""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import streamlit as st

from src.config import out_path
from src.models.prefix_trie import PrefixTrie
from src.ui.flow_tab import render_flows_tab

st.set_page_config(page_title="Autocomplete & Reformulation Workbench", layout="wide", page_icon="🔎")

PRESETS = {
    "Over-constrained": "mens size 11.5 waterproof neon yellow goretex trail running shoes under $40",
    "Voice-to-text": "noice canceling head phones",
    "Voice-to-text (brand split)": "bow flex dumb bells",
    "Severe typo": "runnign shos waterprof",
    "Typo + constraints": "womens size 8.5 trial runing shoes hot pink under $30",
    "Off-catalog (should stay unresolved)": "quantum flux capacitor",
}


@st.cache_resource(show_spinner="Loading models (trie, T5, BGE, FAISS)…")
def get_services():
    from src.services import load_services
    return load_services()


svc = get_services()
eng = svc.engine

st.title("🔎 Autocomplete & Query Reformulation Workbench")
h = svc.llm.health()
c1, c2, c3 = st.columns(3)
c1.metric("GPU", __import__("torch").cuda.get_device_name(0) if __import__("torch").cuda.is_available() else "CPU")
c2.metric("Catalog / Trie / FAISS", f"{len(svc.idx.items):,} / {len(svc.trie.records):,} / {svc.matcher.index.ntotal:,}")
c3.metric("Local Qwen3-VL", "online" if h["online"] else "offline → rule fallback")

tabs = st.tabs(["1 · Typeahead & Search", "2 · Cascade X-Ray", "3 · Trie Explorer", "4 · Training & Evaluation", "5 · Batch Log Analyzer", "6 · End-to-End Flows"])

# ---------------------------------------------------------------- Tab 1
with tabs[0]:
    st.subheader("Live typeahead + search with automatic zero-result rescue")
    q = st.text_input("Type a query (suggestions update as you type)", value="", key="t1_q", placeholder="e.g. wirles headp")
    fuzzy = st.toggle("Fuzzy typo-prefix fallback (SymSpell)", True, key="t1_fuzzy")
    if q:
        sugg, ms = eng.autocomplete(q, 8, fuzzy)
        st.caption(f"{len(sugg)} suggestions in {ms:.3f} ms")
        if sugg:
            df = pd.DataFrame(sugg)[["suggestion", "score", "ctr", "cvr", "impressions", "catalog_hit_count", "in_stock_ratio", "fuzzy", "matched_prefix"]]
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info("No suggestions for this prefix.")
        with st.expander("Keystroke-by-keystroke simulation"):
            rows = []
            for i in range(1, len(q) + 1):
                s, m = eng.autocomplete(q[:i], 3, fuzzy)
                rows.append({"typed": q[:i], "top-3": " | ".join(x["suggestion"] for x in s), "ms": round(m, 3)})
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.divider()
    sq = st.text_input("Run full search", value=PRESETS["Over-constrained"], key="t1_search")
    if st.button("Search", type="primary", key="t1_btn"):
        hits = svc.idx.count_hits(sq)
        eff = sq
        if hits < 1:
            r = eng.reformulate(sq)
            if r["rewritten_query"]:
                eff = r["rewritten_query"]
                st.warning(f"Showing results for **{eff}** instead of *{sq}*  \n"
                           f"rescued by **{r['winning_stage']}** · similarity {r['semantic_similarity']:.3f} · {r['total_latency_ms']:.1f} ms")
            else:
                st.error("No results and the cascade could not find a safe rewrite (drift guardrail).")
            with st.expander("Cascade trace"):
                st.json(r["trace"])
        res = svc.idx.search(eff, 12) if eff else []
        st.write(f"{svc.idx.count_hits(eff)} matching items")
        if res:
            st.dataframe(pd.DataFrame(res), width="stretch", hide_index=True)

# ---------------------------------------------------------------- Tab 2
with tabs[1]:
    st.subheader("Reformulation cascade X-Ray: T5-small vs FAISS vs Qwen3-VL (side by side)")
    preset = st.selectbox("Preset adversarial query", list(PRESETS), key="t2_preset")
    xq = st.text_input("Or custom query", value=PRESETS[preset], key=f"t2_q_{preset}")
    if st.button("Run all tiers", type="primary", key="t2_btn"):
        cols = st.columns(3)
        for col, (title, mode) in zip(cols, (("T5-small (GPU)", "t5"), ("FAISS nearest query", "faiss"), ("Qwen3-VL / rule fallback", "llm"))):
            r = eng.reformulate(xq, mode, force_llm=True)
            tr = r["trace"][0]
            with col:
                st.markdown(f"#### {title}")
                if mode == "llm":
                    st.caption(f"source: **{tr.get('llm_source')}**")
                st.metric("Latency", f"{tr['latency_ms']:.1f} ms")
                if r["rewritten_query"]:
                    st.success(f"**{r['rewritten_query']}**  \nsim {r['semantic_similarity']:.3f} · hits {r['rewritten_hit_count']}")
                else:
                    st.error("no accepted rewrite")
                st.dataframe(pd.DataFrame(tr["candidates"]), width="stretch", hide_index=True)
        st.markdown("#### Full cascade")
        full = eng.reformulate(xq)
        st.write(f"winning stage: **{full['winning_stage']}** → `{full['rewritten_query']}` ({full['total_latency_ms']:.1f} ms)")
        st.json([{k: v for k, v in t.items() if k != "candidates"} for t in full["trace"]])

# ---------------------------------------------------------------- Tab 3
with tabs[2]:
    st.subheader("Prefix trie & catalog explorer")
    log_df = pd.read_csv(out_path("data", "query_log.csv"))
    cfg_t = svc.cfg["trie"]
    cc = st.columns(4)
    w1 = cc[0].slider("w1 log(impressions)", 0.0, 3.0, float(cfg_t["weights"]["w1"]), 0.1)
    w2 = cc[1].slider("w2 CTR", 0.0, 20.0, float(cfg_t["weights"]["w2"]), 0.5)
    w3 = cc[2].slider("w3 CVR", 0.0, 30.0, float(cfg_t["weights"]["w3"]), 0.5)
    w4 = cc[3].slider("w4 in-stock", 0.0, 10.0, float(cfg_t["weights"]["w4"]), 0.5)
    mode = st.radio("Zero-hit guardrail", ["drop", "downrank", "off (no suppression)"], horizontal=True)
    pref = st.text_input("Prefix", "wire", key="t3_pref")
    if "live_adds" not in st.session_state:
        st.session_state.live_adds = []

    @st.cache_resource(show_spinner=False)
    def build_variant(w, mode_):
        if mode_.startswith("off"):
            t = PrefixTrie(dict(zip(("w1", "w2", "w3", "w4"), w)), 10, min_in_stock=-1.0)
            d = log_df.copy(); d["catalog_hit_count"] = d["catalog_hit_count"].clip(lower=1)
            return t.build(d)
        return PrefixTrie(dict(zip(("w1", "w2", "w3", "w4"), w)), 10, 0.1, mode_, 0.01).build(log_df)

    t_var = build_variant((w1, w2, w3, w4), mode)
    for a in st.session_state.live_adds:
        if a["query"] not in t_var.index:
            t_var.add_query(**a)
    l, r_ = st.columns(2)
    with l:
        st.markdown("**Configured ranking**")
        st.dataframe(pd.DataFrame(t_var.suggest(pref, 10, True))[["suggestion", "score", "ctr", "cvr", "impressions", "catalog_hit_count", "in_stock_ratio"]]
                     if t_var.suggest(pref, 10, True) else pd.DataFrame(), width="stretch", hide_index=True)
    with r_:
        st.markdown("**Pure popularity baseline (impressions only)**")
        base = log_df[log_df["query"].str.startswith(pref.lower())].nlargest(10, "impressions")
        st.dataframe(base[["query", "impressions", "ctr", "cvr", "catalog_hit_count", "in_stock_ratio"]], width="stretch", hide_index=True)
    st.markdown(f"**Guardrail:** {len(t_var.suppressed):,} queries have zero catalog hits or in-stock ratio < 0.1")
    sup = log_df[(log_df.catalog_hit_count == 0) | (log_df.in_stock_ratio < 0.1)].nlargest(8, "impressions")
    st.dataframe(sup[["query", "impressions", "ctr", "catalog_hit_count", "in_stock_ratio"]], width="stretch", hide_index=True)
    with st.form("add_q"):
        st.markdown("**Add a live query to the trie**")
        a1, a2, a3, a4 = st.columns(4)
        nq = a1.text_input("query", "wireless headphones sale")
        nimp = a2.number_input("impressions", 1, 10_000_000, 500000)
        nclk = a3.number_input("clicks", 0, 10_000_000, 90000)
        nhit = a4.number_input("catalog hits", 0, 10000, 12)
        if st.form_submit_button("Add to trie"):
            st.session_state.live_adds.append(dict(query=nq, impressions=int(nimp), clicks=int(nclk), conversions=int(nclk * .1),
                                                   catalog_hit_count=int(nhit), in_stock_ratio=1.0))
            st.rerun()
    st.markdown("**Catalog browser**")
    st.dataframe(svc.catalog.sample(15, random_state=1)[["item_id", "title", "category", "brand", "price", "in_stock"]], width="stretch", hide_index=True)

# ---------------------------------------------------------------- Tab 4
with tabs[3]:
    st.subheader("Training & evaluation dashboard")
    rp = out_path("metrics", "evaluation_report.json")
    if rp.exists():
        rep = json.loads(rp.read_text(encoding="utf-8"))
        ac, rf = rep["autocomplete"], rep["reformulation"]
        k = st.columns(5)
        k[0].metric("ZRR reduction", f"{rf['zrr_reduction_pct']:.1f}%", f"{rf['zrr_before']:.0%} → {rf['zrr_after']:.1%}")
        k[1].metric("Prefix MRR@5", f"{ac['prefix_mrr_at_5']:.3f}")
        k[2].metric("Keystroke savings", f"{ac['keystroke_savings_rate']:.1%}")
        k[3].metric("Autocomplete p95", f"{ac['latency_ms']['p95']:.3f} ms")
        k[4].metric("BLEU", f"{rf['bleu_all']:.1f}")
        st.markdown("**Stage attribution**")
        st.bar_chart(pd.Series(rf["stage_attribution_pct"], name="% of failed queries"))
        if "standalone_stages" in rep:
            st.markdown("**Stages in isolation**")
            st.dataframe(pd.DataFrame({k_: {kk: vv for kk, vv in v.items() if kk != "latency_ms"} | {"p50_ms": v["latency_ms"]["p50"]}
                                       for k_, v in rep["standalone_stages"].items()}).T, width="stretch")
        with st.expander("Full evaluation_report.json"):
            st.json(rep)
    else:
        st.warning("Run `python scripts/run_e2e_pipeline.py` first.")
    pl = sorted(out_path("plots").glob("*.png"))
    for i in range(0, len(pl), 2):
        cols = st.columns(2)
        for c, p in zip(cols, pl[i:i + 2]):
            c.image(str(p), caption=p.name, width="stretch")

# ---------------------------------------------------------------- Tab 5
with tabs[4]:
    st.subheader("Batch zero-result log analyzer")
    up = st.file_uploader("CSV with a `query` column (zero-result searches)", type="csv")
    use_sample = st.checkbox("Use sample failed-search log (test split)", value=up is None)
    force = st.checkbox("Force Qwen3-VL stage for every unresolved query", False)
    if use_sample and up is None:
        df_in = pd.read_csv(out_path("data", "pairs_test.csv")).rename(columns={"source": "query"}).head(300)
    elif up is not None:
        df_in = pd.read_csv(up)
    else:
        df_in = None
    if df_in is not None and "query" in df_in.columns:
        st.write(f"{len(df_in)} queries loaded")
        if st.button("Reformulate batch", type="primary", key="t5_btn"):
            rows, prog, t0 = [], st.progress(0.0), time.time()
            qs = df_in["query"].astype(str).tolist()
            for i, qq in enumerate(qs):
                r = eng.reformulate(qq, force_llm=force)
                rows.append({"rewritten_query": r["rewritten_query"], "winning_stage": r["winning_stage"], "similarity": r["semantic_similarity"],
                             "rewritten_hits": r["rewritten_hit_count"], "latency_ms": r["total_latency_ms"]})
                if i % 10 == 0:
                    prog.progress((i + 1) / len(qs))
            prog.progress(1.0)
            out = pd.concat([df_in.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
            rescued = out.winning_stage.isin(["trie", "t5", "faiss", "llm"])
            m = st.columns(3)
            m[0].metric("Rescue rate", f"{rescued.mean():.1%}")
            m[1].metric("Throughput", f"{len(out) / (time.time() - t0):.1f} q/s")
            m[2].metric("Median latency", f"{out.latency_ms.median():.1f} ms")
            st.bar_chart(out.winning_stage.value_counts())
            st.dataframe(out, width="stretch", hide_index=True)
            buf = io.StringIO(); out.to_csv(buf, index=False)
            st.download_button("Download enriched CSV", buf.getvalue(), "reformulated.csv", "text/csv")
    elif df_in is not None:
        st.error("CSV must contain a `query` column.")

# ---------------------------------------------------------------- Tab 6
with tabs[5]:
    render_flows_tab(svc)
