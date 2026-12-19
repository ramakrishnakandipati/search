"""Streamlit tab 6: end-to-end flows with per-stage metrics, overall metrics and live worked examples."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import out_path
from src.flows import CASCADE_STAGES, FLOWS, STAGES, VALIDATE

OK, WARN, SKIP, WIN = "#d1fae5", "#fef3c7", "#e5e7eb", "#6ee7b7"


def _fmt_ms(l):
    return "–" if not l else f"{l['p50']:.2f} / {l['p95']:.2f}"


def _pct(x):
    return "–" if x is None else f"{x:.1%}"


def cascade_dot(metrics: dict | None = None, trace: list[dict] | None = None, winner: str | None = None) -> str:
    """Graphviz diagram of the cascade. With `trace`, highlights the path one query took."""
    by = {t["stage"]: t for t in (trace or [])}
    lines = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11]; edge [fontname="Helvetica", fontsize=9];',
             'q [label="zero / low-result\\nquery", fillcolor="#dbeafe"];']
    prev = "q"
    for st_, label, _ in CASCADE_STAGES:
        txt = label
        fill = "#f1f5f9"
        if metrics and not trace:
            m = metrics[st_]
            txt += f"\\nreached {m['reached']}\\nwon {m['won']} ({_pct(m['win_rate_of_reached'])})"
            if m["latency_ms"]:
                txt += f"\\np50 {m['latency_ms']['p50']:.1f} ms"
        if trace:
            t = by.get(st_)
            if t is None or t.get("skipped"):
                fill, txt = SKIP, txt + "\\n(not run)"
            else:
                n_ok = sum(c["accepted"] for c in t["candidates"])
                txt += f"\\n{t['n_candidates']} candidates, {n_ok} valid\\n{t['latency_ms']:.1f} ms"
                fill = WIN if st_ == winner else WARN
        lines.append(f'{st_} [label="{txt}", fillcolor="{fill}"];')
        lines.append(f"{prev} -> {st_}" + (' [label="no valid rewrite"]' if prev != "q" else "") + ";")
        prev = st_
    done = "#34d399" if winner in STAGES else "#fca5a5"
    lines.append(f'out [label="{("rewrite served\\n(winner: " + winner + ")") if winner in STAGES else "unresolved\\n(guardrail: no unsafe rewrite)"}", shape=ellipse, fillcolor="{done if trace else "#e5e7eb"}"];')
    lines.append(f"{prev} -> out [label=\"all failed\"];" if prev else "")
    for st_, _, _ in CASCADE_STAGES:
        lines.append(f'{st_} -> win [style=dashed, color="#10b981", label=""];' if False else "")
    lines.append("}")
    return "\n".join(lines)


def autocomplete_dot(flow: dict, metrics: dict) -> str:
    ids = [s[0] for s in flow["stages"]]
    lines = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f1f5f9", fontname="Helvetica", fontsize=11];',
             'p [label="typed prefix", fillcolor="#dbeafe"];']
    prev = "p"
    for sid, label, _ in flow["stages"]:
        m = metrics.get(sid, {})
        txt = label
        if m.get("value") is not None:
            v = m["value"]
            txt += f"\\n{m['metric']}: {v:.1%}" if isinstance(v, float) and v <= 1 else f"\\n{m['metric']}: {v:,}"
        elif m.get("metric"):
            txt += f"\\n{m['metric']}"
        if m.get("latency_ms"):
            txt += f"\\np50 {m['latency_ms']['p50']:.3f} ms"
        lines.append(f'{sid} [label="{txt}"];'); lines.append(f"{prev} -> {sid};"); prev = sid
    lines.append('out [label="suggestions\\n(score, CTR, CVR, hits)", shape=ellipse, fillcolor="#34d399"];')
    lines.append(f"{prev} -> out;}}")
    return "\n".join(lines)


def _stage_table(flow_def: dict, fr: dict) -> pd.DataFrame:
    sm = fr["stage_metrics"]
    if flow_def["kind"] == "autocomplete":
        rows = []
        for sid, label, desc in flow_def["stages"]:
            m = sm.get(sid, {})
            v = m.get("value")
            rows.append({"Stage": label, "What it does": desc, "Metric": m.get("metric", ""),
                         "Value": "–" if v is None else (f"{v:.1%}" if isinstance(v, float) and v <= 1 else f"{v:,}"),
                         "Latency p50 / p95 (ms)": _fmt_ms(m.get("latency_ms"))})
        return pd.DataFrame(rows)
    rows = []
    for st_, label, desc in CASCADE_STAGES:
        m = sm[st_]
        rows.append({"Stage": label, "What it does": desc, "Reached": m["reached"], "Won (rescued)": m["won"],
                     "Win rate of reached": _pct(m["win_rate_of_reached"]), "Avg candidates": round(m["avg_candidates"], 1),
                     "Rejected: 0 hits": m["rejected_no_hits"], "Rejected: drift < 0.70": m["rejected_by_drift_guardrail"],
                     "Latency p50 / p95 (ms)": _fmt_ms(m["latency_ms"])})
    return pd.DataFrame(rows)


def _trace_table(trace) -> pd.DataFrame:
    rows = []
    for t in trace:
        if t.get("skipped"):
            rows.append({"stage": t["stage"], "candidate": "(skipped)", "hits": "", "similarity": "", "accepted": "", "ms": ""})
            continue
        for i, c in enumerate(t["candidates"] or [{"candidate": "(no candidates)", "hit_count": "", "similarity": "", "accepted": False}]):
            rows.append({"stage": t["stage"], "candidate": c["candidate"], "hits": c["hit_count"], "similarity": c["similarity"],
                         "accepted": "✅" if c["accepted"] else "✗", "ms": round(t["latency_ms"], 1) if i == 0 else ""})
    return pd.DataFrame(rows)


def render_flows_tab(svc):
    st.subheader("End-to-end flows: stages, metrics and worked examples")
    rp = out_path("metrics", "flows_report.json")
    if not rp.exists():
        st.warning("Run `python -m src.flows` (or the full pipeline) to generate outputs/metrics/flows_report.json")
        return
    rep = json.loads(rp.read_text(encoding="utf-8"))
    ov, fl = rep["overall"], rep["flows"]
    ac, rf = ov["autocomplete"], ov["reformulation"]

    st.markdown("##### Overall metrics (all flows)")
    k = st.columns(6)
    k[0].metric("ZRR (failed queries)", f"{rf['zrr_after']:.1%}", f"{-rf['zrr_reduction_pct']:.1f} pts from 100%", delta_color="inverse")
    k[1].metric("Prefix MRR@5", f"{ac['prefix_mrr_at_5']:.3f}")
    k[2].metric("Keystroke savings", f"{ac['keystroke_savings_rate']:.1%}")
    k[3].metric("Exact match", f"{rf['exact_match_all']:.1%}")
    k[4].metric("BLEU", f"{rf['bleu_all']:.1f}")
    k[5].metric("Autocomplete p95", f"{ac['latency_ms']['p95']:.3f} ms")
    with st.expander("Flow comparison matrix (all 8 flows)", expanded=True):
        rows = []
        for r in rep["summary_rows"]:
            f = fl[r["flow"]]["overall"]
            rows.append({"Flow": f"{r['flow']} · {r['name']}", "Tier": r["tier"],
                         "Queries / trials": str(f.get("Queries", f.get("Trials", "–"))),
                         "Success rate": _pct(f.get("Rescue rate", f.get("Typo-prefix recovery (fuzzy)", f.get("Keystroke savings")))),
                         "Exact match": _pct(f.get("Exact match")),
                         "Latency p50 (ms)": round(f.get("p50 ms (end-to-end)", f.get("p50 ms", 0)), 3),
                         "Quality note": ("MRR@5 %.3f" % f["Prefix MRR@5"]) if "Prefix MRR@5" in f else
                         ("unresolved ✓ %s" % _pct(f["Correctly left unresolved"])) if "Correctly left unresolved" in f else
                         ("no-fuzzy baseline %s" % _pct(f["Recovery without fuzzy"])) if "Recovery without fuzzy" in f else
                         ("token F1 %.3f" % f["Token F1"]) if "Token F1" in f else ""})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    labels = {f["id"]: f"{f['id']} · {f['name']}" for f in FLOWS}
    fid = st.radio("Choose a flow", list(labels), format_func=labels.get, horizontal=True, key="flow_pick")
    fdef = next(f for f in FLOWS if f["id"] == fid)
    fr = fl[fid]
    st.markdown(f"**{fdef['tier']} · {fdef['name']}** — {fdef['summary']}")

    st.markdown("##### Flow diagram with stage-level metrics")
    if fdef["kind"] == "autocomplete":
        st.graphviz_chart(autocomplete_dot(fdef, fr["stage_metrics"]))
    else:
        st.graphviz_chart(cascade_dot(fr["stage_metrics"]))
        st.caption(VALIDATE[2])
    st.dataframe(_stage_table(fdef, fr), width="stretch", hide_index=True)

    st.markdown("##### Flow-level metrics")
    scalars = {k: v for k, v in fr["overall"].items() if not isinstance(v, dict)}
    cols = st.columns(min(len(scalars), 6) or 1)
    for c, (k_, v) in zip(cols, list(scalars.items())[:6]):
        c.metric(k_, _pct(v) if isinstance(v, float) and v <= 1 and "ms" not in k_ and "q/s" not in k_ else (f"{v:,.3f}" if isinstance(v, float) else f"{v:,}"))
    if "Stage attribution" in fr["overall"]:
        st.bar_chart(pd.Series(fr["overall"]["Stage attribution"], name="queries"))

    st.markdown("##### Worked examples (executed live against the loaded models)")
    tabs_ex = st.tabs([f"Example {i + 1}" for i in range(len(fdef["examples"]))])
    eng = svc.engine
    for tb, ex in zip(tabs_ex, fdef["examples"]):
        with tb:
            if fdef["kind"] == "autocomplete":
                sugg, ms = eng.autocomplete(ex, 5, True)
                exact = svc.trie.suggest(ex, 5, False)
                st.markdown(f"Typed prefix: **`{ex}`** · exact walk returned **{len(exact)}** suggestion(s) · full path {ms:.3f} ms")
                if sugg:
                    st.dataframe(pd.DataFrame(sugg)[["suggestion", "score", "ctr", "cvr", "impressions", "catalog_hit_count", "in_stock_ratio", "fuzzy", "matched_prefix"]],
                                 width="stretch", hide_index=True)
            elif fdef["kind"] == "batch":
                rows = []
                for q in ex:
                    r = eng.reformulate(q)
                    rows.append({"query": q, "winning_stage": r["winning_stage"], "rewrite": r["rewritten_query"], "similarity": r["semantic_similarity"],
                                 "latency_ms": r["total_latency_ms"]})
                df = pd.DataFrame(rows)
                st.dataframe(df, width="stretch", hide_index=True)
                st.markdown(f"Rescue rate for this mini-batch: **{df.winning_stage.isin(STAGES).mean():.0%}**")
            else:
                r = eng.reformulate(ex)
                st.markdown(f"Input: **`{ex}`** → hits **{r['original_hit_count']}** (zero-result)")
                if r["rewritten_query"]:
                    st.success(f"Winner: **{r['winning_stage']}** → `{r['rewritten_query']}` · similarity {r['semantic_similarity']:.3f} · "
                               f"hits {r['rewritten_hit_count']} · {r['total_latency_ms']:.1f} ms")
                else:
                    st.error(f"Unresolved after {sum(1 for t in r['trace'] if not t.get('skipped'))} stages — no candidate passed both hits ≥ 1 and similarity ≥ 0.70 "
                             f"(guardrail protects the shopper from unrelated results). {r['total_latency_ms']:.1f} ms")
                st.graphviz_chart(cascade_dot(trace=r["trace"], winner=r["winning_stage"]))
                st.dataframe(_trace_table(r["trace"]), width="stretch", hide_index=True)
