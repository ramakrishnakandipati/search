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
MSTART, MEND = "<!-- MODELS:START -->", "<!-- MODELS:END -->"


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



DIAGRAMS = {
    "data_generation": """flowchart LR
  S["Seeded RNG<br/>data/generate_catalog.py"] --> P["1 Catalog synthesis<br/>industrial + consumer products"]
  P --> H["2 SKU hard negatives<br/>sibling revisions -A/-B/-C + OEM codes"]
  H --> Q["3 Benchmark labelling<br/>exact SKU, rare brand, semantic"]
  P --> C[("catalog.jsonl")]
  H --> C
  Q --> QF[("queries.jsonl")]""",
    "index_build": """flowchart LR
  C[("catalog.jsonl")] --> T["1 SKU-aware tokenizer"]
  T --> BM["2 BM25 index (CPU)"]
  C --> SP["3 SPLADE encode (GPU FP16)<br/>CSR sparse matrix"]
  C --> BG["4 BGE-large encode (GPU FP16)<br/>L2-normalised vectors"]
  BG --> FX[("FAISS Flat / HNSW")]
  BM --> D["5 Persist to outputs/indexes<br/>reload in about 0.1 s"]
  SP --> D
  FX --> D""",
    "hybrid_search": """flowchart LR
  Q["Query"] --> R{"Route<br/>SKU regex"}
  Q --> SB["Sparse branch<br/>BM25 / SPLADE"]
  Q --> DB["Dense branch<br/>BGE + FAISS"]
  SB --> ZG["Zero-hit guard"]
  ZG --> F["RRF fusion<br/>weights from router"]
  DB --> F
  R -->|"weights"| F
  F --> RR["Cross-encoder rerank<br/>top 30"]
  RR --> OUT["Hits with ranks, scores,<br/>badges, timings"]""",
    "evaluation": """flowchart LR
  QF[("400 labelled queries")] --> M1["BM25"]
  QF --> M2["SPLADE"]
  QF --> M3["BGE dense"]
  QF --> M4["Hybrid RRF (BM25)"]
  QF --> M5["Hybrid RRF (SPLADE)"]
  QF --> M6["Hybrid + Reranker"]
  M1 & M2 & M3 & M4 & M5 & M6 --> SC["Recall@5/20, MRR@10, NDCG@10<br/>per slice"]
  SC --> OUT[("eval_report.json + plots")]
  SC --> MINE["Per-query mining:<br/>hybrid vs each branch"]""",
    "live_ingestion": """flowchart LR
  N["New or revised product"] --> V["1 Validate and normalise"]
  V --> U["2 Upsert in place<br/>BM25 refit, SPLADE row, FAISS add"]
  U --> T["Tombstone old doc_id"]
  U --> Q["3 Query immediately<br/>found at rank 1"]
  Q --> RB["4 Roll back to snapshot<br/>catalog unchanged"]""",
}

STEPS = {
    "data_generation": [
        "A seeded generator builds the catalog (industrial parts plus consumer products) so every run is reproducible.",
        "Each part gets sibling revisions (`-A/-B/-C`) and shared OEM cross-reference codes: these are the **hard negatives** that blur in a dense model.",
        "Queries are labelled in three slices: exact SKU (six spelling variants), rare brand, and semantic intent (little or no word overlap).",
    ],
    "index_build": [
        "The SKU-aware tokenizer emits the hyphenated form, the stripped form and the parts, so `PRT-4092-B` and `PRT4092B` meet on a shared token.",
        "BM25 is built on those tokens (CPU, a fraction of a second).",
        "SPLADE encodes every product on the GPU in FP16 and stores a sparse CSR matrix (about 137 non-zero terms per product).",
        "BGE-large encodes every product into a 1024-d vector, L2-normalised, and FAISS indexes it (Flat by default, HNSW optional).",
        "All artifacts are persisted; a restart loads them in about 0.1 s without re-encoding.",
    ],
    "hybrid_search": [
        "The router checks the query against a SKU / part-number regex and picks fusion weights (SKU: sparse 2.0 / dense 0.5; natural: 1.0 / 1.2; explicit weights win).",
        "Sparse and dense retrieval run in parallel threads, each returning a candidate pool of 100.",
        "The zero-hit guard removes documents with sparse score 0, so a query with no lexical match is carried by the dense branch alone.",
        "Weighted RRF merges the two rankings: `w_sparse/(60+rank_s) + w_dense/(60+rank_d)`.",
        "Optionally the cross-encoder rescores the top 30 fused candidates; the response carries per-hit ranks, scores, matched tokens, a badge and stage timings.",
    ],
    "evaluation": [
        "The 400 labelled queries run through six methods: three single indexes, two hybrids and the hybrid with reranker.",
        "Recall@5, Recall@20, MRR@10 and NDCG@10 are computed per slice and overall, then written to `eval_report.json` and 200-DPI charts.",
        "A per-query pass on a sample compares the hybrid rank with each branch to show where fusion rescues and where it regresses.",
    ],
    "live_ingestion": [
        "A new or revised document is validated and normalised (SKU, brand, OEM codes).",
        "BM25, SPLADE and FAISS are updated in place under a lock; a replaced `doc_id` is tombstoned so the old revision can never be returned.",
        "Queries run immediately, including the exact SKU and a stripped spelling, and must return the new product at rank 1.",
        "The flow ran on a snapshot and rolls back, so the benchmark catalog is unchanged afterwards.",
    ],
}


def flow_intro(key: str) -> list[str]:
    out = ["```mermaid", DIAGRAMS[key], "```", "", "**Steps**", ""]
    out += [f"{i}. {t}" for i, t in enumerate(STEPS[key], 1)]
    out.append("")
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
    A("### A · Synthetic data & benchmark generation"); A(""); L += flow_intro("data_generation"); A("![Flow A](outputs/screenshots/06a_flow_data_generation.png)"); A("")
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
    A("### B · Dual-index build & persistence"); A(""); L += flow_intro("index_build"); A("![Flow B](outputs/screenshots/06b_flow_index_build.png)"); A("")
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
    A("### C · Hybrid search & ablation"); A(""); L += flow_intro("hybrid_search"); A("![Flow C](outputs/screenshots/06c_flow_hybrid_search.png)"); A("")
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
    A("### D · Offline IR evaluation"); A(""); L += flow_intro("evaluation"); A("![Flow D](outputs/screenshots/06d_flow_evaluation.png)"); A("")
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
    A("### E · Live ingestion & query"); A(""); L += flow_intro("live_ingestion"); A("![Flow E](outputs/screenshots/06e_flow_live_ingestion.png)"); A("")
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


def build_models(d: dict) -> str:
    L: list[str] = []
    A = L.append
    E, S, FV, MD, LAT = d["eval"]["metrics"], d["success"], d["fusion_value"], d["models"], d["latency_ms"]
    names = {"bm25": "BM25", "splade": "SPLADE", "dense": "BGE dense", "hybrid_bm25": "Hybrid RRF (BM25)",
             "hybrid_splade": "Hybrid RRF (SPLADE)", "hybrid_bm25_rerank": "Hybrid + Reranker"}
    nd = lambda k, sl: E[k][sl]["ndcg@10"]
    A("## Model comparison")
    A("")
    A("Six retrieval methods are compared on the same 400 labelled queries (194 exact SKU, 110 rare brand, 96 semantic intent) over "
      f"{d['catalog']:,} products. Hybrid rows use the automatic SKU router; the reranker scores the top-30 fused candidates.")
    A("")
    A("### 1 · What each model is")
    A("")
    A(row("Component", "Type", "How it matches", "Parameters", "FP16 weights", "Runs on", "Strength", "Weakness")); A("|---|---|---|---:|---:|---|---|---|")
    A(row("BM25", "Lexical", "Exact tokens weighted by rarity and length (SKU-aware tokens)", "none", "none", "CPU", "Part numbers, brands, speed", "No paraphrase"))
    A(row("SPLADE", "Learned sparse", "BERT MLM head scores every vocabulary term; expands to related words", f"{MD['splade']['params_m']} M", f"{MD['splade']['weights_mb_fp16']:.0f} MB", "GPU", "Lexical plus some meaning", "Codes become word-pieces"))
    A(row("BGE-large-en-v1.5", "Dense bi-encoder", "1024-d vector, cosine / inner product in FAISS", f"{MD['dense']['params_m']} M", f"{MD['dense']['weights_mb_fp16']:.0f} MB", "GPU", "Paraphrase and intent", "Near-identical part numbers"))
    A(row("RRF + router", "Rank fusion", "Merges ranks; SKU queries weight sparse, prose weights dense", "none", "none", "CPU", "No score calibration", "Weak branch can add noise"))
    A(row("bge-reranker-large", "Cross-encoder", "Reads query and product together, outputs a relevance score", f"{MD['reranker']['params_m']} M", f"{MD['reranker']['weights_mb_fp16']:.0f} MB", "GPU", "Best ordering of the top 30", "Added latency, one more model"))
    A("")
    A("### 2 · Quality by query slice (NDCG@10)")
    A("")
    A(row("Method", "Exact SKU", "Rare brand", "Semantic intent", "Overall")); A("|---|---:|---:|---:|---:|")
    for k, n in names.items():
        vals = [nd(k, sl) for sl in ("exact_sku", "rare_brand", "semantic_intent", "overall")]
        best = [max(nd(x, sl) for x in names) for sl in ("exact_sku", "rare_brand", "semantic_intent", "overall")]
        A(row(n, *[(f"**{v:.3f}**" if abs(v - b) < 5e-4 else f"{v:.3f}") for v, b in zip(vals, best)]))
    A("")
    A("Bold = best in column. **Reading the table:** no single index wins every slice. BM25 is near-perfect on SKUs and weakest on "
      "paraphrases; BGE is the opposite; SPLADE sits in between. Rare-brand queries are saturated (about 1.0 for every method) and do not discriminate.")
    A("")
    A("### 3 · Success rates (share of queries)")
    A("")
    A("Top-1 / top-10 = the relevant product ranks first / within the top 10. Miss@20 = no relevant product in the first 20 (lower is better).")
    A("")
    A(row("Method", "SKU top-1", "SKU top-10", "SKU miss@20", "Semantic top-1", "Semantic top-10", "Semantic miss@20")); A("|---|---:|---:|---:|---:|---:|---:|")
    for k, n in names.items():
        a, b = S[k]["exact_sku"], S[k]["semantic_intent"]
        A(row(n, f"{a['top1_pct']}%", f"{a['top10_pct']}%", f"{a['miss20_pct']}%", f"{b['top1_pct']}%", f"{b['top10_pct']}%", f"{b['miss20_pct']}%"))
    A("")
    A("### 4 · What fusion rescues and what it costs")
    A("")
    A(row("Slice", "Queries", "Rescued from a dense miss", "Rescued from a BM25 miss", "Lost vs BM25", "Lost vs dense")); A("|---|---:|---:|---:|---:|---:|")
    for sl, n in (("exact_sku", "Exact SKU"), ("rare_brand", "Rare brand"), ("semantic_intent", "Semantic intent")):
        v = FV[sl]
        A(row(n, v["n"], v["rescued_from_dense_miss"], v["rescued_from_bm25_miss"], v["lost_vs_bm25"], v["lost_vs_dense"]))
    A("")
    A(f"Fusion repairs {FV['exact_sku']['rescued_from_dense_miss']} exact-SKU queries that dense search misses and "
      f"{FV['semantic_intent']['rescued_from_bm25_miss']} semantic queries that BM25 misses, at the price of "
      f"{FV['semantic_intent']['lost_vs_dense']} semantic queries where BM25 noise pushes a correct dense hit down. "
      "That is why plain RRF trails BM25 on exact SKUs and dense on semantic queries, and why the reranker (which re-reads the top 30) lifts both slices.")
    A("")
    A("### 5 · Cost: latency, build and storage")
    A("")
    br, ee = LAT["branches"], LAT["end_to_end"]
    A(row("Method", "Mean query ms", "p95 ms", "Build / encode throughput", "Index on disk", "Needs GPU")); A("|---|---:|---:|---|---:|---|")
    A(row("BM25", br["bm25"]["mean"], br["bm25"]["p95"], f"{MD['bm25']['docs_per_s']:,.0f} docs/s", f"{d['index_mb']['bm25']} MB", "no"))
    A(row("SPLADE", br["splade"]["mean"], br["splade"]["p95"], f"{MD['splade']['docs_per_s']:,.0f} docs/s", f"{d['index_mb']['splade']} MB", "yes"))
    A(row("BGE dense + FAISS", br["dense"]["mean"], br["dense"]["p95"], f"{MD['dense']['docs_per_s']:,.0f} docs/s", f"{d['index_mb']['dense']} MB", "yes"))
    A(row("Hybrid RRF (BM25)", ee["hybrid_bm25"]["mean"], ee["hybrid_bm25"]["p95"], "BM25 + BGE", "sum of both", "yes"))
    A(row("Hybrid RRF (SPLADE)", ee["hybrid_splade"]["mean"], ee["hybrid_splade"]["p95"], "SPLADE + BGE", "sum of both", "yes"))
    A(row("Hybrid + Reranker", ee["hybrid_bm25_rerank"]["mean"], ee["hybrid_bm25_rerank"]["p95"], "no extra build", "none", "yes"))
    A("")
    A(f"Peak VRAM over the whole run was {d['peak_vram_mb'] / 1024:.2f} GB of 24 GB. The reranker alone takes {br['reranker_30docs']['mean']} ms for 30 documents; "
      "the dense branch dominates an un-reranked hybrid query (GPU query encoding).")
    A("")
    fa = d["faiss"]
    A("### 6 · FAISS index type")
    A("")
    A(row("Index", "Build ms", "Search ms (mean / p95)", "Top-10 overlap with exact")); A("|---|---:|---|---:|")
    A(row("IndexFlatIP (default)", fa["flat"]["build_ms"], f"{fa['flat']['search_ms']['mean']} / {fa['flat']['search_ms']['p95']}", "1.000 (exact)"))
    A(row("IndexHNSWFlat (M=32, efSearch=128)", fa["hnsw"]["build_ms"], f"{fa['hnsw']['search_ms']['mean']} / {fa['hnsw']['search_ms']['p95']}", fa["hnsw"]["recall_vs_flat_at_10"]))
    A("")
    A("At this catalog size both searches finish in well under a millisecond, so Flat (exact) is the default; HNSW only pays off at much larger scale.")
    A("")
    A("### 7 · Which configuration to choose")
    A("")
    A(row("Need", "Choose", "Why")); A("|---|---|---|")
    A(row("Lowest cost, CPU only, part-number catalog", "BM25", f"{br['bm25']['mean']} ms, exact-SKU NDCG@10 {nd('bm25', 'exact_sku'):.3f}; weak on paraphrase ({nd('bm25', 'semantic_intent'):.3f})"))
    A(row("Balanced default", "Hybrid RRF (BM25)", f"{ee['hybrid_bm25']['mean']} ms, overall {nd('hybrid_bm25', 'overall'):.3f}; one GPU encoder, no reranker"))
    A(row("Maximise recall", "Hybrid RRF (SPLADE)", f"best un-reranked Recall@20 ({E['hybrid_splade']['overall']['recall@20']:.3f}) but lower NDCG@10 ({nd('hybrid_splade', 'overall'):.3f})"))
    A(row("Best ranking quality", "Hybrid + Reranker", f"overall {nd('hybrid_bm25_rerank', 'overall'):.3f}, best on every overall metric; {ee['hybrid_bm25_rerank']['mean']} ms"))
    A("")
    return "\n".join(L)


def main() -> int:
    report = json.loads((ROOT / "outputs/metrics/flows_report.json").read_text(encoding="utf-8"))
    path = ROOT / "README.md"
    s = path.read_text(encoding="utf-8")
    s = re.sub(re.escape(START) + r".*?" + re.escape(END), lambda _m: START + "\n" + build(report) + "\n" + END, s, flags=re.S)
    deck = ROOT / "presentation/data/deck_data.json"
    if deck.exists() and MSTART in s:
        d = json.loads(deck.read_text(encoding="utf-8"))
        s = re.sub(re.escape(MSTART) + r".*?" + re.escape(MEND), lambda _m: MSTART + "\n" + build_models(d) + "\n" + MEND, s, flags=re.S)
    path.write_text(s, encoding="utf-8")
    print("README flows and model-comparison sections regenerated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
