"""Regenerate the README 'End-to-end flows' section from outputs/metrics/flows_report.json.

    python scripts/render_readme_flows.py
Replaces the text between <!-- FLOWS:START --> and <!-- FLOWS:END --> so README numbers always match the report.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- FLOWS:START -->", "<!-- FLOWS:END -->"


def fm(v) -> str:
    if v is None:
        return "—"
    return f"{v:.3f}" if isinstance(v, float) and abs(v) <= 1 else str(v)


def row(*c) -> str:
    return "| " + " | ".join(str(x) for x in c) + " |"


def stage_table(f) -> list[str]:
    out = [row("Stage", "Metrics"), "|---|---|"]
    for s in f["stages"]:
        out.append(row(s["stage"], "; ".join(f"{k.replace('_', ' ')} **{fm(v)}**" for k, v in s["metrics"].items())))
    return out


def build(r: dict) -> str:
    F, O = r["flows"], r["overall"]
    L: list[str] = []
    A = L.append
    A("## End-to-end flows")
    A("")
    A("Five flows cover the platform from raw data to live ingestion. Each one reports **metrics at every stage** and includes "
      "**worked examples** (at least two each); an overall scorecard ties them together. They are computed by `src/flows.py`, "
      "shown in the Streamlit tab **6 · End-to-End Flow**, exposed over HTTP (`GET /api/v1/flows/<name>`, `POST /api/v1/flows/all`) and "
      "saved to `outputs/metrics/flows_report.json` (by `scripts/run_e2e.py` and `scripts/capture_screenshots.py`). "
      f"Numbers below are from that report (RTX 3090, FP16, faiss-cpu flat, {O['catalog_products']:,} products).")
    A("")
    A("```mermaid\nflowchart LR\n  A[A · Data & benchmark] --> B[B · Index build & persistence]\n  B --> C[C · Hybrid search & ablation]\n"
      "  C --> D[D · Offline evaluation]\n  E[E · Live ingestion] -. updates .-> B\n  E -. searchable now .-> C\n```")
    A("")
    A("![Overall metrics and flows](outputs/screenshots/06_overall_metrics.png)")
    A("")
    q, lat = O["quality"], O["latency_ms"]
    no_rr = round(lat["total_ms"] - lat["rerank_ms"], 1)
    A("### Overall metrics")
    A("")
    A(row("Catalog", "Benchmark", "Index build", "Reload", "Mean query (with rerank)", "p95 query", "Upsert", "Query right after upsert"))
    A("|---|---|---|---|---|---|---|---|")
    A(row(f"{O['catalog_products']:,} products", f"{O['benchmark_queries']} queries", f"{O['build_seconds']} s", f"{O['reload_seconds']} s",
          f"{lat['total_ms']} ms", f"{O['p95_total_ms']} ms", f"{O['ingest_ms']} ms", f"{O['query_after_ingest_ms']} ms"))
    A("")
    A(f"Mean latency per stage (ms): sparse {lat['sparse_ms']} · dense {lat['dense_ms']} · RRF {lat['rrf_ms']} · rerank {lat['rerank_ms']} · "
      f"total {lat['total_ms']}. Without the reranker a hybrid query takes about {no_rr} ms; the reranker scores the top-30 fused candidates.")
    A("")
    A(row("Method (overall, 400 queries)", "NDCG@10", "Recall@20", "MRR@10"))
    A("|---|---:|---:|---:|")
    for m, v in q.items():
        A(row(m, fm(v["ndcg@10"]), fm(v["recall@20"]), fm(v["mrr@10"])))
    vb = O["hybrid_vs_branches"]
    A("")
    A(f"Per-query fusion check on {vb['queries_mined']} sampled queries: hybrid matches the better of BM25/dense on {vb['matches_better_branch']}, "
      f"beats the weaker branch on {vb['beats_weaker_branch']}, and is worse than the better branch on {vb['worse_than_better_branch']}.")
    A("")
    A("Checks: " + " · ".join(("✅ " if c["passed"] else "❌ ") + c["check"] for c in O["checks"]))
    A("")

    f = F["data_generation"]
    A("### A · Synthetic data & benchmark generation"); A(""); A("![Flow A](outputs/screenshots/06a_flow_data_generation.png)"); A("")
    L += stage_table(f); A(""); A("**Examples**"); A("")
    for e in f["examples"]:
        if e["kind"] == "catalog document":
            d = e["input"]
            A(f"- *Catalog document* `{d['sku']}` — {d['title']} (OEM {', '.join(d['oem_codes'])}); {e['explain']}.")
        else:
            i = e["input"]
            A(f"- *{e['label']}* — variant `{i['variant']}`, {i['relevant_docs']} relevant doc(s), e.g. {i['relevant_examples'][0] if i['relevant_examples'] else '—'}.")
    A("")

    f = F["index_build"]
    A("### B · Dual-index build & persistence"); A(""); A("![Flow B](outputs/screenshots/06b_flow_index_build.png)"); A("")
    L += stage_table(f); A(""); A("**Examples**"); A("")
    for e in f["examples"]:
        i = e["input"]
        if e["kind"] == "tokenizer":
            A(f"- *Tokenizer* `{e['label']}`: indexed as `{', '.join(i['indexed_as'])}`; a user typing the other spelling gets "
              f"`{', '.join(i['typed_as'])}` → shared token `{', '.join(i['shared_tokens'])}`.")
        else:
            A(f"- *SPLADE expansion* “{e['label']}”: {', '.join(i['top_terms'][:6])}.")
    A("")

    f = F["hybrid_search"]
    A("### C · Hybrid search & ablation"); A(""); A("![Flow C](outputs/screenshots/06c_flow_hybrid_search.png)"); A("")
    L += stage_table(f); A("")
    A(f"Stage latency and “ground truth ranked #1/top-10” are measured over {f['sample_queries']} stratified labelled queries with the "
      "production-shaped path (top-30 candidates reranked). **Examples** (rank of the labelled relevant document after each stage):")
    A("")
    A(row("Query", "Slice", "Route", "Rank trace", "Total ms")); A("|---|---|---|---|---:|")
    for e in f["examples"]:
        A(row(f"`{e['query']}`", e["kind"], e["stages"][0]["metrics"]["route"], e["trace"], e["total_ms"]))
    A("")
    A("The first example is the case fusion exists for: dense search puts the exact part number at #17 (similar sibling parts crowd it out), "
      "BM25 has it at #1, and the router's 2.0/0.5 weights keep it at #1 after fusion. In “footwear for muddy trails” BM25 finds nothing "
      f"(zero-hit guard → no sparse contribution) and the dense branch carries the result. The reranker adds about {lat['rerank_ms']:.0f} ms for 30 candidates.")
    A("")

    f = F["evaluation"]
    A("### D · Offline IR evaluation"); A(""); A("![Flow D](outputs/screenshots/06d_flow_evaluation.png)"); A("")
    L += stage_table(f); A(""); A("**Mined examples** (rank of the first relevant document):"); A("")
    A(row("Case", "Slice", "Query", "BM25", "Dense", "Hybrid")); A("|---|---|---|---:|---:|---:|")
    for e in f["examples"]:
        A(row(e["kind"], e["slice"], f"`{e['query']}`", fm(e["bm25_rank"]), fm(e["dense_rank"]), fm(e["hybrid_rank"])))
    A("")
    A("The “worse” cases are honest regressions: for paraphrase queries BM25 has no useful match, so its noisy ranking drags the fused rank "
      "down from #1 (dense). This per-query mining runs without the reranker, so it does not show whether stage 2 recovers them. "
      "The full per-slice tables are in [Measured results](#measured-results).")
    A("")

    f = F["live_ingestion"]
    A("### E · Live ingestion & query"); A(""); A("![Flow E](outputs/screenshots/06e_flow_live_ingestion.png)"); A("")
    L += stage_table(f); A("")
    A("The flow runs on a snapshot of the index and rolls it back afterwards, so running it never changes your catalog. **Examples:**")
    A("")
    A(row("Scenario", "Queries", "Rank before → after", "Upsert (bm25 / splade / dense)", "Passed")); A("|---|---|---|---|---|")
    for e in f["examples"]:
        s = e["stage_ms"]
        A(row(e["label"], "; ".join(f"`{x}`" for x in e["queries"]),
              "; ".join(f"{fm(b)} → {fm(a)}" for b, a in zip(e["rank_before"], e["rank_after"])),
              f"{e['upsert_ms']} ms ({s['bm25_ms']} / {s['splade_ms']} / {s['dense_ms']})", "✅" if e["passed"] else "❌"))
    A("")
    A("(In the third scenario the doc_id already exists, so “before” is its old rank; the stale revision is tombstoned and never returned.)")
    A("")
    return "\n".join(L)


def main() -> int:
    report = json.loads((ROOT / "outputs/metrics/flows_report.json").read_text(encoding="utf-8"))
    path = ROOT / "README.md"
    s = path.read_text(encoding="utf-8")
    body = build(report)
    if START not in s:  # first run: wrap the existing section
        i, j = s.index("## End-to-end flows"), s.index("## Measured results")
        s = s[:i] + START + "\n" + s[i:j] + END + "\n\n" + s[j:]
    s = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _m: START + "\n" + body + "\n" + END, s, flags=re.S)
    path.write_text(s, encoding="utf-8")
    print("README flows section regenerated from flows_report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
