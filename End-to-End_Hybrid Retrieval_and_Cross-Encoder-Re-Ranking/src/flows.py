"""End-to-end flow catalogue: 8 flows, each with >=2 worked examples, per-stage metrics and flow-level (overall) metrics.

`python -m src.flows` runs every flow on the persisted indexes + eval qrels and writes outputs/metrics/flows_report.json,
which the Streamlit "End-to-end flows" tab and the README read.
"""
from __future__ import annotations
import json, time
import numpy as np
from .config import Paths, get_settings
from .evaluation.benchmark import business_weight
from .evaluation.metrics import mrr_at_k, ndcg_at_k, percentiles, recall_at_k
from .retrieval.fusion import decide_bypass

FLOWS = [
    dict(id="A", title="Exact SKU lookup", cohort="exact_sku", kind="standard",
         path=["query", "filter", "bm25", "dense", "rrf", "bypass", "results"],
         desc="A part number is typed verbatim. BM25 matches the intact SKU token, RRF ranks it first and the dynamic bypass skips the GPU Cross-Encoder and pins the exact hit to rank 1."),
    dict(id="B", title="Semantic / synonym query", cohort="semantic", kind="standard",
         path=["query", "filter", "bm25", "dense", "rrf", "ce", "results"],
         desc="The shopper uses different words than the catalog ('silent cordless keypad'). Dense retrieval bridges the vocabulary gap, RRF merges it with lexical hits and the Cross-Encoder re-orders the top-20."),
    dict(id="C", title="Multi-constraint query + metadata pre-filter", cohort="multi_constraint", kind="standard",
         path=["query", "filter", "bm25", "dense", "rrf", "ce", "results"],
         desc="Free text plus a structured price cap. The max_price constraint is applied as a pre-filter before Stage 1, so over-budget items never reach the Cross-Encoder."),
    dict(id="D", title="Hard-negative distractor query", cohort="hard_negative", kind="standard",
         path=["query", "filter", "bm25", "dense", "rrf", "ce", "results"],
         desc="Three attributes must all match, and the catalog is full of items matching two of three. This is where lexical and dense retrieval blur and the Cross-Encoder earns its latency."),
    dict(id="E", title="Qwen3 query expansion", cohort="semantic", kind="expansion",
         path=["query", "llm_rewrite", "filter", "bm25", "dense", "rrf", "ce", "results"],
         desc="The local Qwen3-VL rewrites the query with synonyms before Stage 1 (offline fallback: a synonym map). Compared against the same queries without expansion."),
    dict(id="F", title="Business LTR meta-ranking", cohort="all", kind="ltr",
         path=["query", "filter", "bm25", "dense", "rrf", "ce", "ltr", "results"],
         desc="LightGBM LambdaMART fuses the Cross-Encoder logit with RRF rank signals and CTR / CVR / margin, trading a little pure relevance for business value."),
    dict(id="G", title="LLM-as-a-Judge audit", cohort="all", kind="judge",
         path=["query", "filter", "bm25", "dense", "rrf", "ce", "results", "judge"],
         desc="Qwen3 grades the top-5 of Hybrid RRF and of the Cross-Encoder 0-3 with rationales, as an independent check on the re-ranker (offline fallback: a token-overlap heuristic)."),
    dict(id="H", title="ONNX Runtime serving", cohort="all", kind="onnx",
         path=["query", "filter", "bm25", "dense", "rrf", "onnx", "results"],
         desc="The same Stage-3 scoring through the exported ONNX graph on CUDA Runtime, checked against PyTorch FP16 for ranking agreement and throughput."),
]
STAGE_DESC = {"query": "Query", "filter": "Metadata pre-filter", "llm_rewrite": "Qwen3 rewrite", "bm25": "Stage 1a BM25", "dense": "Stage 1b BGE dense",
              "rrf": "Stage 2 RRF", "bypass": "Dynamic bypass", "ce": "Stage 3 Cross-Encoder", "ltr": "Stage 3b LTR", "onnx": "Stage 3 ONNX CE",
              "judge": "Qwen3 judge", "results": "Results"}


def _compose(top, tail):
    s = set(top); return list(top) + [d for d in tail if d not in s]


def _first_rel(ranked, rels):
    for i, d in enumerate(ranked, 1):
        if rels.get(d, 0) >= 2: return i
    return None


def _m(rk, rels, w):
    return {"recall@20": recall_at_k(rk, rels, 20), "recall@100": recall_at_k(rk, rels, 100), "mrr@10": mrr_at_k(rk, rels, 10),
            "ndcg@10": ndcg_at_k(rk, rels, 10), "biz_ndcg@10": ndcg_at_k(rk, rels, 10, w)}


def _mean(rows): return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} if rows else {}


def _run_query(eng, q, expand=False):
    """One full pass; returns every stage's ranking + timings. CE and LTR always computed so each stage can be scored."""
    t0 = time.perf_counter()
    r = eng._run(q["query"], 100, 20, 60, q["filters"], True, False, False, expand)
    wall = (time.perf_counter() - t0) * 1e3
    fused = [d for d, _ in r["fused"]]; c = r["cands"]
    ce = _compose([x["doc_id"] for x in sorted(c, key=lambda x: -x["ce_logit"])], fused)
    ltr = _compose([x["doc_id"] for x in sorted(c, key=lambda x: -x["ltr_score"])], fused) if r["ltr_applied"] else ce
    sku = eng.retriever.exact_sku_docs(q["query"])
    dec = decide_bypass(r["fused"], bool(sku), eng.cfg["bypass_margin_threshold"], True)
    pinned = sorted(fused, key=lambda d: d not in sku) if dec.reason == "exact_sku" else fused
    T = r["T"]
    return dict(r=r, bm25=[d for d, _ in r["bm25"]], dense=[d for d, _ in r["dense"]], rrf=fused, ce=ce, ltr=ltr, dec=dec, final_prod=pinned if dec.bypass else ce,
                T=T, wall=wall, sku=sku, q_ret=r["q_ret"])


def _trace(eng, q, o, final_key):
    docs, rels = eng.docs, q["rels"]; r = o["r"]; T = o["T"]
    def top(ids, scores=None, n=3):
        return [{"sku": docs.at[d, "sku"], "title": docs.at[d, "title"], "rel": rels.get(d, 0), **({"score": round(float(scores[d]), 4)} if scores and d in scores else {})} for d in ids[:n]]
    ce_prob = {x["doc_id"]: x["ce_prob"] for x in r["cands"] if x["ce_prob"] is not None}
    ltr_sc = {x["doc_id"]: x.get("ltr_score") for x in r["cands"] if x.get("ltr_score") is not None}
    steps = [{"stage": "Query", "detail": f"“{q['query']}” (type: {q['type']})" + (f", filters: {q['filters']}" if q["filters"] else "")}]
    if o["q_ret"] != q["query"]: steps.append({"stage": "Qwen3 rewrite", "detail": f"-> “{o['q_ret']}”", "ms": round(T.get("llm_rewrite_ms", 0), 1)})
    steps += [
        {"stage": "Stage 1a BM25", "detail": f"{len(o['bm25'])} candidates; first relevant at rank {_first_rel(o['bm25'], rels)}", "ms": round(T["stage1_bm25_ms"], 1), "top": top(o["bm25"], {d: s for d, s in r["bm25"]})},
        {"stage": "Stage 1b Dense", "detail": f"{len(o['dense'])} candidates; first relevant at rank {_first_rel(o['dense'], rels)}", "ms": round(T["stage1_dense_ms"], 1), "top": top(o["dense"], {d: s for d, s in r["dense"]})},
        {"stage": "Stage 2 RRF", "detail": f"{len(o['rrf'])} fused; first relevant at rank {_first_rel(o['rrf'], rels)}", "ms": round(T["stage2_rrf_ms"], 3), "top": top(o["rrf"], {d: s for d, s in r["fused"]})}]
    steps.append({"stage": "Dynamic bypass", "detail": f"{'BYPASS (' + o['dec'].reason + ')' if o['dec'].bypass else 'no bypass'} -> " + ("Cross-Encoder skipped, exact SKU pinned to #1" if o["dec"].reason == "exact_sku" else "Cross-Encoder skipped" if o["dec"].bypass else "Cross-Encoder runs")})
    steps.append({"stage": "Stage 3 Cross-Encoder", "detail": f"20 pairs scored; first relevant at rank {_first_rel(o['ce'], rels)}" + (" (computed for comparison; production would skip)" if o["dec"].bypass else ""), "ms": round(T["stage3_ce_ms"], 1), "top": top(o["ce"], ce_prob)})
    if final_key == "ltr": steps.append({"stage": "Stage 3b LTR", "detail": f"LightGBM re-score; first relevant at rank {_first_rel(o['ltr'], rels)}", "ms": round(T["stage3_ltr_ms"], 1), "top": top(o["ltr"], ltr_sc)})
    steps.append({"stage": "Final top-5", "detail": f"first relevant at rank {_first_rel(o[final_key], rels)}; relevant in top-5: {sum(rels.get(d, 0) >= 2 for d in o[final_key][:5])}", "top": top(o[final_key], None, 5)})
    return steps


def _standard_rows(os_, qs, w, final_key):
    cm = lambda key: _mean([_m(o[key], q["rels"], w) for o, q in zip(os_, qs)])
    T = lambda k: percentiles([o["T"][k] for o in os_])
    bm, de, rrf, ce, ltr = cm("bm25"), cm("dense"), cm("rrf"), cm("ce"), cm("ltr")
    byp = float(np.mean([o["dec"].bypass for o in os_]))
    rows = [
        {"stage": "Stage 1a BM25", **bm, "p50 ms": T("stage1_bm25_ms")["p50"], "note": f"avg {np.mean([len(o['bm25']) for o in os_]):.0f} candidates"},
        {"stage": "Stage 1b Dense", **de, "p50 ms": T("stage1_dense_ms")["p50"], "note": f"avg {np.mean([len(o['dense']) for o in os_]):.0f} candidates"},
        {"stage": "Stage 2 RRF", **rrf, "p50 ms": T("stage2_rrf_ms")["p50"], "note": "top-20 forwarded to Stage 3"},
        {"stage": "Stage 3 Cross-Encoder", **ce, "p50 ms": T("stage3_ce_ms")["p50"], "note": f"bypass would skip it for {byp:.0%} of queries"}]
    if final_key == "ltr": rows.append({"stage": "Stage 3b LTR", **ltr, "p50 ms": T("stage3_ltr_ms")["p50"], "note": "business-aware re-score"})
    return rows, byp


def run_flows(eng, queries: list[dict], paths: Paths | None = None, judge_n=12, expand_n=20, onnx_n=20) -> dict:
    from .evaluation.llm_judge import judge
    w = business_weight(eng.docs); paths = paths or eng.paths
    by_type = {t: [q for q in queries if q["type"] == t] for t in {q["type"] for q in queries}}
    for q in queries[:3]: _run_query(eng, q)  # warm-up
    report = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_queries": len(queries), "n_docs": len(eng.docs), "stage_descriptions": STAGE_DESC, "flows": {}}
    for f in FLOWS:
        cohort = queries if f["cohort"] == "all" else by_type.get(f["cohort"], [])
        out = {k: f[k] for k in ("title", "desc", "path", "kind")}; out["cohort"] = f["cohort"]
        k = f["kind"]
        if k in ("standard", "ltr"):
            fk = "ltr" if k == "ltr" else "final_prod"
            os_ = [_run_query(eng, q) for q in cohort]
            rows, byp = _standard_rows(os_, cohort, w, "ltr" if k == "ltr" else "ce")
            fin = _mean([_m(o[fk], q["rels"], w) for o, q in zip(os_, cohort)])
            e2e = percentiles([o["wall"] for o in os_])
            ov = {**fin, "bypass rate": byp, "e2e p50 ms": e2e["p50"], "e2e p95 ms": e2e["p95"], "queries": len(cohort)}
            base = _mean([_m(o["rrf"], q["rels"], w) for o, q in zip(os_, cohort)])
            ov["ndcg@10 gain vs RRF"] = fin["ndcg@10"] - base["ndcg@10"]
            exs = []
            pick = [i for i, q in enumerate(cohort) if q["filters"]] if f["id"] == "C" else list(range(len(cohort)))
            if f["id"] == "F":  # prefer examples where LTR actually changes the top-1
                pick = [i for i in range(len(cohort)) if os_[i]["ltr"][0] != os_[i]["ce"][0]] + list(range(len(cohort)))
            seen = set()
            for i in pick:
                if cohort[i]["query"] in seen: continue
                seen.add(cohort[i]["query"]); exs.append({"query": cohort[i]["query"], "type": cohort[i]["type"], "steps": _trace(eng, cohort[i], os_[i], "ltr" if k == "ltr" else ("final_prod" if False else "ce" if not os_[i]["dec"].bypass else "final_prod")),
                                                           "latency_ms": {kk: round(v, 2) for kk, v in os_[i]["T"].items()}, "bypassed": bool(os_[i]["dec"].bypass)})
                if len(exs) == 2: break
            out.update(stage_metrics=rows, overall=ov, examples=exs)
        elif k == "expansion":
            sub = cohort[:expand_n]; base = [_run_query(eng, q) for q in sub]; exp = [_run_query(eng, q, expand=True) for q in sub]
            rows = []
            rewr = [o["T"].get("llm_rewrite_ms", 0) for o in exp]
            rows.append({"stage": "Stage 0 Qwen3 rewrite", "p50 ms": float(np.median(rewr)), "note": f"{np.mean([o['q_ret'] != q['query'] for o, q in zip(exp, sub)]):.0%} of queries changed; LLM online={eng.llm.is_online()}"})
            for lab, key, tk in (("Stage 1a BM25", "bm25", "stage1_bm25_ms"), ("Stage 1b Dense", "dense", "stage1_dense_ms"), ("Stage 2 RRF", "rrf", "stage2_rrf_ms"), ("Stage 3 Cross-Encoder", "ce", "stage3_ce_ms")):
                for name, os_ in (("baseline", base), ("+ expansion", exp)):
                    rows.append({"stage": f"{lab} ({name})", **_mean([_m(o[key], q["rels"], w) for o, q in zip(os_, sub)]), "p50 ms": percentiles([o["T"][tk] for o in os_])["p50"], "note": ""})
            fb, fe = _mean([_m(o["ce"], q["rels"], w) for o, q in zip(base, sub)]), _mean([_m(o["ce"], q["rels"], w) for o, q in zip(exp, sub)])
            ov = {**{f"{m} (expanded)": v for m, v in fe.items()}, "ndcg@10 delta vs baseline": fe["ndcg@10"] - fb["ndcg@10"], "recall@100 delta": fe["recall@100"] - fb["recall@100"],
                  "e2e p50 ms (expanded)": percentiles([o["wall"] for o in exp])["p50"], "e2e p50 ms (baseline)": percentiles([o["wall"] for o in base])["p50"], "queries": len(sub)}
            changed = [i for i, (a, b) in enumerate(zip(sub, exp)) if b["q_ret"] != a["query"]]
            diff = changed + [i for i in range(len(sub)) if i not in changed]  # prefer rewritten queries, pad to 2 examples
            exs = [{"query": sub[i]["query"], "type": sub[i]["type"], "steps": _trace(eng, sub[i], exp[i], "ce"), "baseline_first_rel_rank": _first_rel(base[i]["ce"], sub[i]["rels"]),
                    "expanded_first_rel_rank": _first_rel(exp[i]["ce"], sub[i]["rels"]), "latency_ms": {kk: round(v, 2) for kk, v in exp[i]["T"].items()}, "bypassed": False} for i in diff[:2]]
            out.update(stage_metrics=rows, overall=ov, examples=exs)
        elif k == "judge":
            sub = cohort[:judge_n]; os_ = [_run_query(eng, q) for q in sub]; res = {"hybrid_rrf": [], "hybrid_ce": []}; src = set(); exs = []
            for o, q in zip(os_, sub):
                row = {}
                for name, key in (("hybrid_rrf", "rrf"), ("hybrid_ce", "ce")):
                    items = [{"doc_id": d, "title": eng.docs.at[d, "title"], "sku": eng.docs.at[d, "sku"], "price": float(eng.docs.at[d, "price"])} for d in o[key][:5]]
                    j = judge(q["query"], items, eng.llm, paths, log=False); src.add(j["source"])
                    p5 = float(np.mean([q["rels"].get(d, 0) >= 2 for d in o[key][:5]])); agree = float(np.mean([(g["grade"] >= 2) == (q["rels"].get(it["doc_id"], 0) >= 2) for g, it in zip(j["grades"], items)]))
                    res[name].append({"judge_mean_grade": j["mean_grade"], "qrel_precision@5": p5, "judge_vs_qrel_agreement": agree}); row[name] = (items, j)
                if len(exs) < 2:
                    exs.append({"query": q["query"], "type": q["type"], "steps": [{"stage": "Query", "detail": f"“{q['query']}” (type: {q['type']})"}] + [
                        {"stage": f"Judge: {n.replace('_', ' ')} top-5", "detail": f"mean grade {row[n][1]['mean_grade']:.2f} ({row[n][1]['source']})",
                         "top": [{"sku": it["sku"], "title": it["title"], "rel": g["grade"], "rationale": g["rationale"]} for it, g in zip(row[n][0], row[n][1]["grades"])]} for n in ("hybrid_rrf", "hybrid_ce")],
                        "latency_ms": {kk: round(v, 2) for kk, v in o["T"].items()}, "bypassed": False})
            mm = {n: _mean(v) for n, v in res.items()}
            rows = [{"stage": "Stage 2 RRF top-5", **mm["hybrid_rrf"], "note": "judged"}, {"stage": "Stage 3 Cross-Encoder top-5", **mm["hybrid_ce"], "note": "judged"}]
            ov = {"judge grade RRF": mm["hybrid_rrf"]["judge_mean_grade"], "judge grade CE": mm["hybrid_ce"]["judge_mean_grade"],
                  "judge grade gain (CE-RRF)": mm["hybrid_ce"]["judge_mean_grade"] - mm["hybrid_rrf"]["judge_mean_grade"],
                  "qrel P@5 gain (CE-RRF)": mm["hybrid_ce"]["qrel_precision@5"] - mm["hybrid_rrf"]["qrel_precision@5"],
                  "judge/qrel agreement": float(np.mean([mm["hybrid_rrf"]["judge_vs_qrel_agreement"], mm["hybrid_ce"]["judge_vs_qrel_agreement"]])), "queries": len(sub), "grader": ", ".join(sorted(src))}
            out.update(stage_metrics=rows, overall=ov, examples=exs)
        elif k == "onnx":
            sub = cohort[:onnx_n]; runner = eng.onnx()
            if runner is None:
                out.update(stage_metrics=[], overall={"status": "skipped: run scripts/run_end_to_end.py to export cross_encoder.onnx"}, examples=[]); report["flows"][f["id"]] = out; continue
            tt, to, top1, top5, dl, ndt, ndo, ex = [], [], [], [], [], [], [], []
            for q in sub:
                o = _run_query(eng, q); ids = o["rrf"][:20]; docs = [eng.docs.at[d, "text"] for d in ids]
                eng.ce.score(q["query"], docs); runner.score(q["query"], docs)  # warm
                t = time.perf_counter(); a = eng.ce.score(q["query"], docs); tt.append((time.perf_counter() - t) * 1e3)
                t = time.perf_counter(); b = runner.score(q["query"], docs); to.append((time.perf_counter() - t) * 1e3)
                ra, rb = [ids[i] for i in np.argsort(-a)], [ids[i] for i in np.argsort(-b)]
                top1.append(ra[0] == rb[0]); top5.append(len(set(ra[:5]) & set(rb[:5])) / 5); dl.append(float(np.abs(a - b).max()))
                ndt.append(ndcg_at_k(_compose(ra, o["rrf"]), q["rels"], 10)); ndo.append(ndcg_at_k(_compose(rb, o["rrf"]), q["rels"], 10))
                if len(ex) < 2:
                    ex.append({"query": q["query"], "type": q["type"], "steps": [{"stage": "Query", "detail": f"“{q['query']}” (type: {q['type']})"},
                        {"stage": "Stage 3 PyTorch FP16", "detail": f"20 pairs in {tt[-1]:.1f} ms", "top": [{"sku": eng.docs.at[ids[i], 'sku'], "title": eng.docs.at[ids[i], 'title'], "rel": q["rels"].get(ids[i], 0), "score": round(float(a[i]), 3)} for i in np.argsort(-a)[:3]]},
                        {"stage": "Stage 3 ONNX Runtime", "detail": f"20 pairs in {to[-1]:.1f} ms; max |dlogit| {dl[-1]:.4f}", "top": [{"sku": eng.docs.at[ids[i], 'sku'], "title": eng.docs.at[ids[i], 'title'], "rel": q["rels"].get(ids[i], 0), "score": round(float(b[i]), 3)} for i in np.argsort(-b)[:3]]}],
                        "latency_ms": {"pytorch_ms": round(tt[-1], 2), "onnx_ms": round(to[-1], 2)}, "bypassed": False})
            pt, po = percentiles(tt), percentiles(to)
            rows = [{"stage": "Stage 3 CE PyTorch FP16", "ndcg@10": float(np.mean(ndt)), "p50 ms": pt["p50"], "p95 ms": pt["p95"], "pairs/s": 20 / pt["p50"] * 1e3, "note": "20 pairs / query"},
                    {"stage": f"Stage 3 CE ONNX ({'/'.join(p.replace('ExecutionProvider', '') for p in runner.providers[:1])})", "ndcg@10": float(np.mean(ndo)), "p50 ms": po["p50"], "p95 ms": po["p95"], "pairs/s": 20 / po["p50"] * 1e3, "note": "exported graph"}]
            out.update(stage_metrics=rows, overall={"top-1 agreement": float(np.mean(top1)), "top-5 overlap": float(np.mean(top5)), "max |dlogit|": float(np.max(dl)), "ONNX speed vs PyTorch (x)": pt["p50"] / po["p50"],
                                                     "ndcg@10 delta (ONNX-PyTorch)": float(np.mean(ndo) - np.mean(ndt)), "queries": len(sub)}, examples=ex)
        report["flows"][f["id"]] = out
    # ---- system-wide overall: full ablation on the whole eval set
    from .evaluation.benchmark import run_ablation
    ab = run_ablation(eng, queries)
    report["overall_system"] = {"overall": ab["overall"], "by_type": ab["by_type"], "bypass_rate": ab["bypass_rate"], "latency_per_strategy_ms": ab["latency"]["per_strategy_ms"], "n_queries": ab["n_queries"]}
    paths.write_json(paths.metrics / "flows_report.json", report)
    return report


if __name__ == "__main__":
    from .data_generator import load_dataset
    from .pipeline import SearchEngine
    p = Paths(); eng = SearchEngine.load(p); _, qs = load_dataset(p)
    r = run_flows(eng, qs, p)
    for fid, f in r["flows"].items(): print(fid, f["title"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in f["overall"].items()})
