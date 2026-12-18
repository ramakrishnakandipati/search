"""Streamlit workbench (port 8501). Talks to the Flask API when reachable, otherwise runs the router in-process."""
from __future__ import annotations

import html
import io
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, path  # noqa: E402
from src.pipeline.qu_router import CatalogIndex, summarize  # noqa: E402
from src.utils.gpu_monitor import gpu_stats  # noqa: E402

API_URL = os.getenv("QU_API_URL", "http://localhost:5000")
PRESETS = ["under $50 red dress for summer wedding", "wireless noise canceling headphones under 150 not sony",
           "waterproof trail running shoes size 10", "crimson maxi dress below 80 bucks without sleeveless",
           "cerave fragrance free moisturizer between $10 and $25", "gift for my mom"]
COLORS = {"COLOR": "#d9485f", "PRICE_EXPR": "#2f9e63", "CATEGORY": "#3b6fb6", "OCCASION": "#9b6bc2", "MATERIAL": "#c98a2b",
          "BRAND": "#1f9aa0", "NEGATION": "#8f3b3b"}

st.set_page_config(page_title="Query Understanding Workbench", layout="wide")


# ------------------------------------------------------------------ client (API or in-process)
@st.cache_resource(show_spinner="Loading router...")
def local_router():
    from src.pipeline.qu_router import QURouter
    return QURouter()


def api_alive() -> bool:
    try:
        return requests.get(f"{API_URL}/health", timeout=1.2).ok
    except requests.RequestException:
        return False


class Client:
    def __init__(self) -> None:
        self.http = api_alive()

    @property
    def mode(self) -> str:
        return f"Flask API @ {API_URL}" if self.http else "in-process router"

    def health(self) -> dict[str, Any]:
        if self.http:
            return requests.get(f"{API_URL}/health", timeout=5).json()
        r = local_router()
        h = r.health()
        return {"status": "ok", "active_backend": h["backend"], "teacher": {"model": r.teacher.model, "reachable": h["teacher_online"]},
                "confidence_threshold": h["threshold"], "gpu": gpu_stats()}

    def parse(self, q: str, llm: bool, thr: float) -> dict[str, Any]:
        if self.http:
            return requests.post(f"{API_URL}/api/v1/parse", json={"query": q, "use_llm_fallback": llm, "confidence_threshold": thr}, timeout=120).json()
        return local_router().parse(q, llm, thr)

    def batch(self, qs: list[str], llm: bool, thr: float) -> dict[str, Any]:
        if self.http:
            return requests.post(f"{API_URL}/api/v1/batch_parse", json={"queries": qs, "use_llm_fallback": llm, "confidence_threshold": thr},
                                 timeout=600).json()
        res = local_router().parse_batch(qs, llm, thr)
        return {"results": res, "summary": summarize(res)}

    def distill(self, qs: list[str], append: bool) -> dict[str, Any]:
        if self.http:
            r = requests.post(f"{API_URL}/api/v1/distill", json={"queries": qs, "append_to_train": append}, timeout=900)
            return r.json()
        from src.data_gen.llm_distiller import append_to_train
        t = local_router().teacher
        if not t.is_online(force=True):
            return {"error": {"code": "teacher_unavailable", "message": f"{t.model} is not reachable"}}
        rows = t.annotate_many(qs)
        return {"model": t.model, "annotated": len(rows), "rows": rows, "appended_to_train": append_to_train(rows) if append else 0}

    def set_threshold(self, v: float) -> None:
        if self.http:
            requests.post(f"{API_URL}/api/v1/config", json={"confidence_threshold": v}, timeout=5)
        else:
            local_router().threshold = v


@st.cache_resource
def catalog() -> CatalogIndex:
    return CatalogIndex()


def chips(tokens: list[dict[str, Any]]) -> str:
    out = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t["tag"] == "O":
            out.append(f"<span style='margin:2px;padding:3px 6px;color:#555'>{html.escape(t['word'])}</span>")
            i += 1
            continue
        label = t["tag"][2:]
        words = [t["word"]]
        j = i + 1
        while j < len(tokens) and tokens[j]["tag"] == f"I-{label}":
            words.append(tokens[j]["word"]); j += 1
        out.append(f"<span style='margin:2px;padding:3px 8px;border-radius:12px;background:{COLORS.get(label, '#666')};color:white;font-size:0.92em'>"
                   f"{html.escape(' '.join(words))} <small style='opacity:.8'>{label}</small></span>")
        i = j
    return "<div style='line-height:2.2'>" + "".join(out) + "</div>"


def items_df(items: list[dict[str, Any]]) -> pd.DataFrame:
    if not items:
        return pd.DataFrame(columns=["title", "price", "color", "brand"])
    return pd.DataFrame(items)[["title", "category", "color", "brand", "price", "rating"]]


client = Client()
cfg = load_config()
if "thr" not in st.session_state:
    st.session_state.thr = float(cfg["router"]["confidence_threshold"])

st.title("Query Understanding & Intent Routing")
st.caption(f"Backend mode: **{client.mode}** | student: **{client.health().get('active_backend')}** | threshold: **{st.session_state.thr:.2f}**")
tabs = st.tabs(["1 Query Inspector", "2 Batch Analyzer", "3 LLM Teacher Distillation", "4 Evaluation & Latency", "5 GPU Telemetry & Config", "6 End-to-End Flows"])

# ------------------------------------------------------------------ tab 1
with tabs[0]:
    cols = st.columns(len(PRESETS))
    for c, p in zip(cols, PRESETS):
        if c.button(p, width="stretch", key=f"preset-{p}"):
            st.session_state.q = p
    q = st.text_input("Query", key="q", value=st.session_state.get("q", PRESETS[0]))
    use_llm = st.checkbox("Allow qwen3-vl-30b-a3b-instruct fallback", value=True)
    if q.strip():
        r = client.parse(q, use_llm, st.session_state.thr)
        if "error" in r:
            st.error(r["error"]["message"])
        else:
            st.markdown(chips(r["token_spans"]), unsafe_allow_html=True)
            a, b, c3, d = st.columns(4)
            a.metric("Vertical", r["intent_vertical"])
            b.metric("Confidence", f"{r['confidence']:.3f}")
            c3.metric("Ranker", r["routing_target"])
            d.metric("Latency", f"{r['inference_time_ms']:.1f} ms")
            st.caption(f"execution path: `{r['execution_path']}` | filter mode: `{r['filter_mode']}` | normalized: `{r['normalized_query']}`"
                       + (f" | reasons: {'; '.join(r['fallback_reasons'])}" if r["fallback_reasons"] else ""))
            j1, j2 = st.columns(2)
            j1.subheader("Hard filters"); j1.json(r["hard_filters"])
            j2.subheader("Exclude / soft boosts"); j2.json({"exclude_filters": r["exclude_filters"], "soft_boosts": r["soft_boosts"]})
            st.markdown(f"**Residual semantic query:** `{r['residual_semantic_query']}`")
            naive, n_total = catalog().naive(q)
            l, rr = st.columns(2)
            l.subheader(f"Unfiltered noisy search ({n_total} hits)")
            l.dataframe(items_df(naive), width="stretch", hide_index=True)
            rr.subheader(f"QU-routed search ({r['matched_count']} hits)")
            rr.dataframe(items_df(r["matched_catalog_preview"]), width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 2
with tabs[1]:
    up = st.file_uploader("Upload a CSV (column `query`, or first column)", type="csv")
    c1, c2 = st.columns(2)
    n_syn = c2.number_input("Synthetic queries", 10, 500, 50)
    run_syn = c2.button("Run synthetic traffic")
    queries: list[str] = []
    if up is not None:
        df = pd.read_csv(io.BytesIO(up.getvalue()))
        queries = df["query"].dropna().astype(str).tolist() if "query" in df.columns else df.iloc[:, 0].dropna().astype(str).tolist()
    elif run_syn:
        from src.data_gen.synthetic_queries import generate
        queries = [r["query"] for r in generate(int(n_syn), random.randint(1, 10**6), forms=(0, 1, 2, 3, 4))]
    if queries:
        res = client.batch(queries, True, st.session_state.thr)
        if "error" in res:
            st.error(res["error"]["message"])
        else:
            s = res["summary"]
            naive_zero = sum(catalog().naive(x)[1] == 0 for x in queries) / len(queries)
            m = st.columns(5)
            m[0].metric("Queries", s["n"]); m[1].metric("Low-confidence rate", f"{s['low_confidence_rate']:.1%}")
            m[2].metric("Teacher fallback", f"{s['teacher_fallback_rate']:.1%}"); m[3].metric("Zero-result: naive", f"{naive_zero:.1%}")
            m[4].metric("Zero-result: routed", f"{s['zero_result_rate_routed']:.1%}", delta=f"{(s['zero_result_rate_routed'] - naive_zero):.1%}", delta_color="inverse")
            g1, g2 = st.columns(2)
            g1.subheader("Intent distribution"); g1.bar_chart(pd.Series(s["intent_distribution"]))
            g2.subheader("Attribute extraction coverage"); g2.bar_chart(pd.Series(s["attribute_coverage"]))
            st.caption(f"mean latency {s['mean_latency_ms']} ms | p99 {s['p99_latency_ms']} ms")
            st.dataframe(pd.DataFrame([{"query": x["query"], "vertical": x["intent_vertical"], "conf": x["confidence"], "ranker": x["routing_target"],
                                        "hard": json.dumps(x["hard_filters"]), "exclude": json.dumps(x["exclude_filters"]),
                                        "residual": x["residual_semantic_query"], "hits": x["matched_count"]} for x in res["results"]]),
                         width="stretch", hide_index=True)

# ------------------------------------------------------------------ tab 3
with tabs[2]:
    from src.data_gen.llm_distiller import RESPONSE_SCHEMA, SYSTEM_PROMPT
    h = client.health()
    online = h.get("teacher", {}).get("reachable", False)
    st.info(f"Teacher `{h.get('teacher', {}).get('model')}`: **{'online' if online else 'OFFLINE'}** "
            "(set LLM_BASE_URL in .env, or serve it on :8000 / :11434)")
    with st.expander("System prompt"):
        st.code(SYSTEM_PROMPT)
    with st.expander("JSON schema enforced"):
        st.json(RESPONSE_SCHEMA)
    raw = st.text_area("Raw queries (one per line)", "\n".join(PRESETS[:3]), height=120)
    append = st.checkbox("Append annotated rows to data/train.jsonl")
    qs = [x.strip() for x in raw.splitlines() if x.strip()]
    if st.button("Annotate with teacher", disabled=not online):
        out = client.distill(qs, append)
        if "error" in out:
            st.error(out["error"]["message"])
        else:
            st.success(f"annotated {out['annotated']}/{len(qs)}; appended {out['appended_to_train']} rows")
            for row in out["rows"]:
                st.markdown(chips([{"word": w, "tag": t} for w, t in zip(row["tokens"], row["tags"])]), unsafe_allow_html=True)
                st.caption(f"vertical: {row['vertical']}")
    if not online:
        st.warning("Teacher offline - showing the deterministic student/heuristic preview instead (no LLM call is made).")
        from src.pipeline.backends import HeuristicBackend
        hb = HeuristicBackend()
        for qq in qs:
            o = hb.infer([qq.split()])[0]
            st.markdown(chips([{"word": w, "tag": t} for w, t in zip(qq.split(), o.tags)]), unsafe_allow_html=True)

# ------------------------------------------------------------------ tab 4
with tabs[3]:
    plots, metrics = ROOT / "outputs" / "plots", ROOT / "outputs" / "metrics"
    tm = metrics / "train_metrics.json"
    if tm.exists():
        m = json.loads(tm.read_text(encoding="utf-8"))
        st.subheader("Held-out metrics")
        st.dataframe(pd.DataFrame({s: {k: round(v, 4) for k, v in m[s].items() if not isinstance(v, dict)} for s in ("val", "test", "ood_test")}).T)
        st.caption(f"temperature={m['temperature']:.3f} | ECE {m['ece_before']:.4f} -> {m['ece_after']:.4f} | trained {m['train_seconds']}s on {m['device']} ({m['amp_dtype']})")
    else:
        st.warning("Run training first (scripts/run_e2e.sh).")
    split = st.radio("Split", ["test", "ood_test", "val"], horizontal=True)
    p1, p2 = st.columns(2)
    for col, f in ((p1, f"confusion_matrix_{split}.png"), (p2, f"entity_f1_{split}.png")):
        if (plots / f).exists():
            col.image(str(plots / f))
    if (plots / "training_curves.png").exists():
        st.image(str(plots / "training_curves.png"))
    lb = metrics / "latency_benchmark.json"
    if lb.exists():
        b = json.loads(lb.read_text(encoding="utf-8"))
        st.subheader(f"Latency - {b['device']}, batch={b['batch_size']}, {b['iters']} iters")
        st.dataframe(pd.DataFrame(b["results"]).T.round(3))
        if "parity" in b:
            st.caption(f"ONNX parity vs PyTorch: {b['parity']}")
        if (plots / "latency_comparison.png").exists():
            st.image(str(plots / "latency_comparison.png"))

# ------------------------------------------------------------------ tab 5
with tabs[4]:
    @st.fragment(run_every="2s")
    def telemetry() -> None:
        g = gpu_stats()
        if not g.get("available"):
            st.warning("No CUDA GPU detected.")
            return
        st.subheader(g.get("device_name", "GPU"))
        c = st.columns(4)
        c[0].metric("GPU util", f"{g.get('gpu_util_pct', '-')}%")
        c[1].metric("VRAM", f"{g['vram_used_mb'] / 1024:.1f} / {g['vram_total_mb'] / 1024:.1f} GB")
        c[2].metric("Temperature", f"{g.get('temperature_c', '-')} C")
        c[3].metric("Power", f"{g.get('power_w', '-')} W")
        st.progress(min(g["vram_pct"] / 100, 1.0), text=f"VRAM {g['vram_pct']}%")
    telemetry()
    st.divider()
    thr = st.slider("Confidence threshold (below -> LLM fallback or soft downgrade)", 0.50, 0.95, st.session_state.thr, 0.01)
    if thr != st.session_state.thr:
        st.session_state.thr = thr
        client.set_threshold(thr)
        st.rerun()
    tax = json.loads(open(path("data", "taxonomy.json"), encoding="utf-8").read())
    sec = st.selectbox("Taxonomy", ["verticals", "colors", "materials", "occasions", "attributes"])
    st.json(tax[sec])

# ------------------------------------------------------------------ tab 6
def fmt(v: Any) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if isinstance(v, float) and abs(v) <= 1.0 else str(v)


def stage_md(stages: list[dict[str, Any]]) -> str:
    rows = ["| Stage | Metrics |", "|---|---|"]
    for s in stages:
        rows.append(f"| **{s['stage']}** | " + " &middot; ".join(f"{k.replace('_', ' ')} **{fmt(v)}**" for k, v in s["metrics"].items()) + " |")
    return "\n".join(rows)


def show_trace(tr: dict[str, Any]) -> None:
    st.markdown(chips(tr["token_spans"]), unsafe_allow_html=True)
    res = tr["result"]
    sim = " | **teacher: SIMULATED (not Qwen)**" if tr.get("teacher_simulated") else ""
    st.caption(f"threshold {tr['threshold']} | path `{res['execution_path']}` | filter mode `{res['filter_mode']}` | total {tr['total_ms']} ms{sim}")
    st.dataframe(pd.DataFrame([{"stage": s["stage"], "ms": s["ms"], "output": json.dumps(s["output"], ensure_ascii=False)[:420]} for s in tr["stages"]]),
                 width="stretch", hide_index=True)
    a, b, c = st.columns(3)
    a.markdown("**Hard filters**"); a.json(res["hard_filters"])
    b.markdown("**Exclude / soft boosts**"); b.json({"exclude": res["exclude_filters"], "soft": res["soft_boosts"]})
    c.markdown(f"**Residual:** `{res['residual_semantic_query']}`  \n**Ranker:** `{res['routing_target']}`  \n"
               f"**Vertical:** `{res['intent_vertical']}` ({res['confidence']:.4f})  \n**Matches:** {res['matched_count']}")


with tabs[5]:
    from src.flows import FLOWS, load_report, run_all_flows, trace_query
    rep = load_report()
    st.subheader("End-to-end flows")
    st.warning("Flow B uses a **simulated** teacher (a dictionary tagger) because no real qwen3-vl-30b-a3b-instruct server is reachable. "
               "Its numbers show the pipeline mechanics, not Qwen quality or latency.")
    if st.button("Recompute flows report (about 1 min)"):
        with st.spinner("Running 5 flows over the held-out sets..."):
            rep = run_all_flows(local_router())
    if not rep:
        st.info("No report yet - click recompute, or run `python -m src.flows`.")
    else:
        o = rep["overall"]
        st.caption(f"{o['rows_evaluated']} held-out queries (test + out-of-template) | student `{o['backend']}` | threshold {o['threshold']} | {rep['gpu']} | {rep['generated_at']}")
        h = o["headline"]
        m1 = st.columns(5)
        m1[0].metric("Intent accuracy", fmt(h["intent_accuracy"])); m1[1].metric("Entity span-F1", fmt(h["entity_span_f1"]))
        m1[2].metric("Hard-filter exact match", fmt(h["hard_filter_exact_match"])); m1[3].metric("Ranker accuracy", fmt(h["ranker_accuracy"]))
        m1[4].metric("Precision@8 vs oracle", fmt(h["precision_at_8_vs_oracle_constraints"]))
        m2 = st.columns(5)
        m2[0].metric("Zero-result: naive keyword", fmt(h["zero_result_rate_naive_keyword"])); m2[1].metric("Zero-result: routed", fmt(h["zero_result_rate_routed"]))
        m2[2].metric("Latency p50 / p99 (ms)", f"{o['latency_single_query_ms']['p50']} / {o['latency_single_query_ms']['p99']}")
        m2[3].metric("Batched throughput", f"{o['throughput_qps_batched']} qps"); m2[4].metric("Fallback trigger rate", fmt(h["fallback_trigger_rate"]))
        st.dataframe(pd.DataFrame(o["per_flow"]).rename(columns={"population_share": "share of eval set"}), width="stretch", hide_index=True)
        st.caption("Zero-result rates are dominated by the 150-item mock catalog; compare routed vs oracle (same pipeline with gold tags) per flow, not in absolute terms.")
        ftabs = st.tabs([f["name"] for f in rep["flows"]])
        for ft, f in zip(ftabs, rep["flows"]):
            with ft:
                st.markdown(f"**{f['description']}**")
                st.caption(f"threshold {f['threshold']} | teacher: {f['teacher']} | typo noise p={f['noise_p']} | population {f['population']} queries ({f['population_share']:.1%})")
                dot = next(x for x in FLOWS if x["id"] == f["id"])["diagram"]["dot"]
                st.graphviz_chart(dot, width="stretch")
                st.markdown("##### Metrics at each stage")
                st.markdown(stage_md(f["stages"]))
                st.markdown("##### Worked examples")
                for i, ex in enumerate(f["examples"], 1):
                    st.markdown(f"**Example {i}:** `{ex['query']}`")
                    show_trace(ex)
    st.divider()
    st.subheader("Trace any query")
    tq = st.text_input("Query to trace", PRESETS[0], key="trace_q")
    tc1, tc2 = st.columns(2)
    tthr = tc1.slider("Threshold for this trace", 0.50, 1.0, st.session_state.thr, 0.01, key="trace_thr")
    tmode = tc2.radio("Teacher", ["offline", "simulated"], horizontal=True, help="simulated = dictionary tagger stand-in, NOT Qwen")
    if tq.strip():
        if client.http:
            tr = requests.post(f"{API_URL}/api/v1/flows/trace", json={"query": tq, "confidence_threshold": tthr, "teacher": tmode}, timeout=60).json()
        else:
            tr = trace_query(local_router(), tq, tthr, tmode)
        if "error" in tr:
            st.error(tr["error"]["message"])
        else:
            show_trace(tr)
