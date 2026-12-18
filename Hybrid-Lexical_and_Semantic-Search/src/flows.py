"""End-to-end flow reports: five flows, each with per-stage metrics and >= 2 worked examples.

Flows (same numbering as the README):
  A  data_generation   synthetic catalog + labelled benchmark
  B  index_build       tokenizer -> BM25 / SPLADE / BGE+FAISS -> persistence
  C  hybrid_search     route -> sparse | dense -> RRF -> rerank, with a ground-truth rank trace
  D  evaluation        quality ladder (sparse -> dense -> hybrid -> rerank) + rescue / regression cases
  E  live_ingestion    upsert -> immediately searchable (run on a snapshot, then rolled back)

Every function returns plain JSON-serialisable dicts so the Streamlit UI, the Flask API and the
screenshot script all show the same numbers.
"""
from __future__ import annotations

import copy
import json
import re
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from .evaluator import METHOD_LABELS, SLICE_LABELS, Evaluator, load_queries
from .fusion import rrf_fuse
from .gpu_utils import gpu_info
from .tokenizer import is_sku_like, tokenize

FLOW_ORDER = ["data_generation", "index_build", "hybrid_search", "evaluation", "live_ingestion"]
FLOW_TITLES = {
    "data_generation": "A · Synthetic data & benchmark generation",
    "index_build": "B · Dual-index build & persistence",
    "hybrid_search": "C · Hybrid search & ablation",
    "evaluation": "D · Offline IR evaluation",
    "live_ingestion": "E · Live ingestion & query",
}
FLOW_BLURBS = {
    "data_generation": "Seeded generator -> products with tricky SKUs, OEM cross-refs and rare brands, plus graded relevance labels in three query slices.",
    "index_build": "SKU-aware tokens -> BM25, GPU SPLADE (CSR) and GPU BGE + FAISS -> artifacts persisted so restarts reload in well under 2 s.",
    "hybrid_search": "Query router -> sparse and dense retrieval in parallel -> weighted RRF with zero-hit guard -> optional cross-encoder rerank.",
    "evaluation": "Recall@5/20, MRR@10, NDCG@10 per slice for every method; mined examples where fusion rescues or hurts a query.",
    "live_ingestion": "New or changed product -> all three indexes updated in place -> found by the very next query. Run on a snapshot and rolled back.",
}

DEMO_SKU_QUERIES = ["PRT-4092-B", "XJ900REV2"]
DEMO_SEMANTIC_QUERIES = ["footwear for muddy trails", "make river water safe to drink"]


# ----------------------------------------------------------------------------- helpers
def _r(x: float | None, n: int = 3) -> float | None:
    return None if x is None else round(float(x), n)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _sku_signature(sku: str) -> str:
    return re.sub(r"[A-Za-z]", "A", re.sub(r"\d", "9", sku))


def _best_rank(items: Sequence[Any], rel: dict[str, int]) -> int | None:
    """1-based rank of the first relevant doc id in a ranked list of ids."""
    for r, d in enumerate(items, start=1):
        if rel.get(d, 0) > 0:
            return r
    return None


def _pctl(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _lat_stats(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out = {}
    for k in ("sparse_ms", "dense_ms", "rrf_ms", "rerank_ms", "total_ms"):
        v = [r.get(k, 0.0) for r in rows]
        out[k] = {"mean": _r(statistics.fmean(v), 2) if v else 0.0, "p50": _r(_pctl(v, 0.5), 2),
                  "p95": _r(_pctl(v, 0.95), 2)}
    return out


def _title(pipe, doc_id: str) -> str:
    pos = pipe.id_to_pos.get(doc_id)
    return pipe.docs[pos]["title"] if pos is not None else doc_id


def _stratified(queries: Sequence[dict[str, Any]], per_slice: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    # deterministic spread: take every n-th query of each slice
    by_slice: dict[str, list[dict[str, Any]]] = {}
    for q in queries:
        by_slice.setdefault(q["slice"], []).append(q)
    for sl, qs in by_slice.items():
        step = max(1, len(qs) // per_slice)
        out.extend(qs[::step][:per_slice])
    return out


def _load_queries(pipe, queries: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    if queries is not None:
        return list(queries)
    p = pipe.settings.paths.abs("queries")
    return load_queries(p) if p.exists() else []


# ----------------------------------------------------------------------------- Flow A
def flow_data_generation(pipe, queries: Sequence[dict[str, Any]] | None = None) -> dict[str, Any]:
    cat_path = pipe.settings.paths.abs("catalog")
    docs = _read_jsonl(cat_path) or [d for i, d in enumerate(pipe.docs) if i not in pipe.deleted]
    qs = _load_queries(pipe, queries)
    by_id = {d["doc_id"]: d for d in docs}
    industrial = [d for d in docs if d.get("oem_codes")]
    sigs = Counter(_sku_signature(d["sku"]) for d in docs if d.get("sku"))
    try:
        from data.generate_catalog import RARE_BRANDS
    except Exception:  # pragma: no cover
        RARE_BRANDS = []
    brands = Counter(d["brand"] for d in docs)
    rare_docs = sum(c for b, c in brands.items() if b in RARE_BRANDS)
    groups = Counter(d["oem_codes"][0] for d in industrial)
    sibling_groups = [g for g, c in groups.items() if c > 1]
    slices = Counter(q["slice"] for q in qs)
    avg_rel = {sl: _r(statistics.fmean(len(q["relevant"]) for q in qs if q["slice"] == sl), 2) for sl in slices}
    variants = Counter(q.get("variant", "-") for q in qs if q["slice"] == "exact_sku")

    stages = [
        {"stage": "1 · Catalog synthesis", "metrics": {
            "products": len(docs), "industrial_parts": len(industrial), "consumer_products": len(docs) - len(industrial),
            "unique_skus": len({d.get("sku") for d in docs}), "distinct_sku_formats": len(sigs),
            "brands": len(brands), "rare_brand_share_pct": _r(100 * rare_docs / max(len(docs), 1), 1),
            "avg_description_words": _r(statistics.fmean(len(d.get("description", "").split()) for d in docs), 1) if docs else 0}},
        {"stage": "2 · SKU hard negatives", "metrics": {
            "sibling_groups": len(sibling_groups),
            "avg_revisions_per_group": _r(statistics.fmean(groups[g] for g in sibling_groups), 2) if sibling_groups else 0,
            "oem_cross_ref_codes": sum(len(d["oem_codes"]) for d in industrial),
            "top_sku_formats": ", ".join(f"{s} ×{c}" for s, c in sigs.most_common(4))}},
        {"stage": "3 · Benchmark labelling", "metrics": {
            "queries": len(qs), **{f"{sl}_queries": c for sl, c in slices.items()},
            **{f"avg_relevant_{sl}": v for sl, v in avg_rel.items()},
            "exact_sku_variants": ", ".join(f"{k} ×{v}" for k, v in variants.most_common())}},
    ]

    examples: list[dict[str, Any]] = []
    want = ["PRT-4092-B", "XJ900-REV2"]
    picks = [next((d for d in docs if d.get("sku") == w), None) for w in want]
    picks = [d for d in picks if d] or industrial[:2]
    for d in picks[:2]:
        examples.append({"kind": "catalog document", "label": d["title"], "input": {
            k: d.get(k) for k in ("doc_id", "sku", "oem_codes", "brand", "category", "title", "description")},
            "explain": f"SKU format {_sku_signature(d['sku'])}; shares OEM code {d['oem_codes'][0]} with its sibling revisions"
            if d.get("oem_codes") else f"consumer line, SKU format {_sku_signature(d['sku'])}"})
    demo = set(DEMO_SKU_QUERIES + DEMO_SEMANTIC_QUERIES)
    for sl in ("exact_sku", "rare_brand", "semantic_intent"):
        ordered = sorted((q for q in qs if q["slice"] == sl), key=lambda q: q["query"] not in demo)
        for q in ordered[:2]:
            rel_titles = [by_id[i]["title"] for i in q["relevant"] if i in by_id][:3]
            examples.append({"kind": "benchmark query", "label": f"{SLICE_LABELS[sl]} · {q['query']}",
                             "input": {"query": q["query"], "slice": sl, "variant": q.get("variant"),
                                       "relevant_docs": len(q["relevant"]), "relevant_examples": rel_titles}})
    return {"name": "data_generation", "title": FLOW_TITLES["data_generation"], "stages": stages,
            "examples": examples, "summary": {"products": len(docs), "queries": len(qs), "slices": dict(slices)}}


# ----------------------------------------------------------------------------- Flow B
def _dir_sizes(d: Path) -> dict[str, float]:
    if not d.exists():
        return {}
    return {f.name: _r(f.stat().st_size / 2**20, 3) for f in sorted(d.iterdir()) if f.is_file() and not f.name.startswith(".") and f.suffix != ".log"}


def flow_index_build(pipe) -> dict[str, Any]:
    build = (pipe.meta.get("build") or {})
    t = build.get("timings", {})
    # BM25
    n_tok = sum(len(x) for x in pipe.bm25.corpus_tokens)
    code_tokens = sum(1 for tk in pipe.bm25.postings if is_sku_like(tk))
    # SPLADE
    m = getattr(pipe.splade, "matrix", None)
    if m is not None and m.shape[0]:
        nnz, rows, vocab = int(m.nnz), int(m.shape[0]), int(m.shape[1])
        splade_m = {"docs": rows, "vocab_dim": vocab, "avg_nonzero_terms_per_doc": _r(nnz / rows, 1),
                    "sparsity_pct": _r(100 * (1 - nnz / (rows * vocab)), 2)}
    else:
        splade_m = {"docs": len(pipe.splade)}
    # dense
    fi = getattr(pipe.dense, "faiss_index", None)
    dense_m = {"vectors": len(pipe.dense), "dim": getattr(fi, "dim", None),
               "backend": getattr(fi, "backend", "n/a"), "precision": gpu_info(pipe.settings.models.fp16)["precision"]}
    # integrity probe: does a document's own title retrieve it?
    active = [i for i in range(len(pipe.docs)) if i not in pipe.deleted]
    probe = active[::max(1, len(active) // 40)][:40]
    ok_bm25 = ok_dense = 0
    for i in probe:
        title = pipe.docs[i]["title"]
        hb = pipe.bm25.search(title, 1)
        hd = pipe.dense.search(title, 1)
        ok_bm25 += bool(hb and hb[0][0] == i)
        ok_dense += bool(hd and hd[0][0] == i)
    sizes = _dir_sizes(pipe.index_dir)
    stages = [
        {"stage": "1 · SKU-aware tokenization", "metrics": {
            "documents": len(active), "avg_tokens_per_doc": _r(n_tok / max(len(pipe.bm25.corpus_tokens), 1), 1),
            "code_like_tokens": code_tokens}},
        {"stage": "2 · BM25 index", "metrics": {"vocabulary": len(pipe.bm25.postings),
                                                "build_seconds": t.get("bm25_build_s"),
                                                "title_to_doc_recall@1": _r(ok_bm25 / max(len(probe), 1), 3)}},
        {"stage": "3 · SPLADE index (GPU)", "metrics": {**splade_m, "build_seconds": t.get("splade_build_s")}},
        {"stage": "4 · BGE + FAISS index (GPU)", "metrics": {**dense_m, "build_seconds": t.get("dense_build_s"),
                                                           "title_to_doc_recall@1": _r(ok_dense / max(len(probe), 1), 3)}},
        {"stage": "5 · Persistence & reload", "metrics": {
            "artifacts": len(sizes), "disk_mb": _r(sum(sizes.values()), 2),
            "reload_seconds": pipe.meta.get("load_seconds"), "tombstoned_slots": len(pipe.deleted)}},
    ]
    examples = []
    for sku in DEMO_SKU_QUERIES[:1] + ["XJ900-REV2"]:
        stripped = re.sub(r"[^A-Za-z0-9]", "", sku)
        a, b = tokenize(sku), tokenize(stripped)
        examples.append({"kind": "tokenizer", "label": f"{sku}  vs  {stripped}", "input": {
            "indexed_as": a, "typed_as": b, "shared_tokens": sorted(set(a) & set(b)),
            "matches_each_other": bool(set(a) & set(b))}})
    for text in ("footwear for muddy trails", "stops oil leaking from a hydraulic cylinder"):
        try:
            exp = pipe.splade.explain_query(text, 8)
        except Exception as exc:  # pragma: no cover
            exp = [{"token": f"unavailable: {exc}", "weight": 0}]
        examples.append({"kind": "SPLADE expansion", "label": text, "input": {
            "top_terms": [f"{e['token']} ({e['weight']})" for e in exp]}})
    return {"name": "index_build", "title": FLOW_TITLES["index_build"], "stages": stages, "examples": examples,
            "artifacts_mb": sizes, "summary": {
                "total_build_seconds": _r(sum(v for v in t.values() if isinstance(v, (int, float))), 2) if t else None,
                "reload_seconds": pipe.meta.get("load_seconds"), "documents": len(active)}}


# ----------------------------------------------------------------------------- Flow C
def _trace_query(pipe, q: dict[str, Any], mode: str, use_reranker: bool) -> dict[str, Any]:
    """Run one labelled query through every stage and record the rank of its relevant doc after each.

    Sparse/dense/RRF ranks come from the raw branch lists (candidate pool), so they are not capped by top-k.
    Latency and the post-rerank rank come from a production-shaped search (top-30 reranked), so the numbers
    match what the API does by default.
    """
    rel, cfg = q["relevant"], pipe.settings.rrf
    raw = pipe.retrieve(q["query"], cfg.candidate_pool, mode)
    ids = lambda hits: [pipe.docs[i]["doc_id"] for i, _ in hits]  # noqa: E731
    sparse = pipe.sparse_branch(raw, mode, cfg.k)
    route = pipe.router.route(q["query"])
    fused = rrf_fuse(sparse, raw["dense"], k=cfg.k, sparse_weight=route.sparse_weight, dense_weight=route.dense_weight)
    ranks = {"sparse": _best_rank(ids(sparse), rel), "dense": _best_rank(ids(raw["dense"]), rel),
             "rrf": _best_rank(ids([(h["index"], 0) for h in fused]), rel)}
    res = pipe.search(q["query"], top_k=cfg.rerank_top_n, sparse_mode=mode, use_reranker=use_reranker)
    ranks["final"] = _best_rank([h["doc_id"] for h in res["hits"]], rel) if res.get("reranked") else ranks["rrf"]
    return {"ranks": ranks, "res": res}


def _pick_search_examples(qs: Sequence[dict[str, Any]], docs_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    by_text = {q["query"]: q for q in qs}
    picks: list[dict[str, Any]] = []
    for text in DEMO_SKU_QUERIES + DEMO_SEMANTIC_QUERIES:
        if text in by_text:
            picks.append(by_text[text])
    rare = [q for q in qs if q["slice"] == "rare_brand"]
    favoured = [q for q in rare if q["query"].split()[0] in ("Krova", "Vexilon", "Norrlandia")]
    picks.extend((favoured + rare)[:2])
    if not picks:
        picks = list(_stratified(qs, 2))
    return picks


def flow_hybrid_search(pipe, queries: Sequence[dict[str, Any]] | None = None, use_reranker: bool = True,
                       sample_per_slice: int = 12) -> dict[str, Any]:
    qs = _load_queries(pipe, queries)
    docs_by_id = {d["doc_id"]: d for d in pipe.docs}
    sparse_mode = "bm25"
    if use_reranker and qs:  # one throw-away call so cold model loads do not pollute the latency numbers
        pipe.search(qs[0]["query"], top_k=5, sparse_mode=sparse_mode, use_reranker=True)
    examples = []
    for q in _pick_search_examples(qs, docs_by_id):
        rel = q["relevant"]
        cmp = pipe.compare(q["query"], top_k=3, sparse_mode=sparse_mode)
        tr = _trace_query(pipe, q, sparse_mode, use_reranker)
        full, gt = tr["res"], tr["ranks"]
        reranked = bool(full.get("reranked"))
        tm = full["timings"]
        short = lambda hs: [f"{h['title']} [{h['sku']}]" for h in hs[:3]]  # noqa: E731
        rr_top = short(full["hits"]) if reranked else None  # post-rerank order of the top-30 candidates
        stages = [
            {"stage": "route", "metrics": {**{k: full["routing"][k] for k in ("route", "sparse_weight", "dense_weight")},
                                            "detected_codes": ", ".join(full["routing"]["detected_codes"]) or "-"}},
            {"stage": "sparse (BM25)", "metrics": {"ms": tm["sparse_ms"], "ground_truth_rank": gt["sparse"]}, "top3": short(cmp["sparse_only"])},
            {"stage": "dense (BGE+FAISS)", "metrics": {"ms": tm["dense_ms"], "ground_truth_rank": gt["dense"]}, "top3": short(cmp["dense_only"])},
            {"stage": "RRF fusion", "metrics": {"ms": tm["rrf_ms"], "ground_truth_rank": gt["rrf"]}, "top3": short(cmp["hybrid"])},
            {"stage": "rerank (cross-encoder)", "metrics": {"ms": tm["rerank_ms"] if reranked else None,
                                                             "ground_truth_rank": gt["final"] if reranked else None},
             "top3": rr_top},
        ]
        trace = " → ".join(f"{n} {'#' + str(v) if v else '—'}" for n, v in
                           (("Sparse", gt["sparse"]), ("Dense", gt["dense"]), ("RRF", gt["rrf"])) + ((("Rerank", gt["final"]),) if reranked else ()))
        examples.append({"kind": SLICE_LABELS.get(q["slice"], q["slice"]), "label": q["query"], "query": q["query"],
                         "slice": q["slice"], "trace": trace, "stages": stages, "total_ms": tm["total_ms"],
                         "ground_truth": [docs_by_id[i]["title"] for i in rel if i in docs_by_id][:2]})

    sample = _stratified(qs, sample_per_slice)
    lat_rows, tops = [], {"sparse": [], "dense": [], "rrf": [], "final": []}
    for q in sample:
        tr = _trace_query(pipe, q, sparse_mode, use_reranker)
        lat_rows.append(tr["res"]["timings"])
        for k in tops:
            tops[k].append(tr["ranks"][k])
    lat = _lat_stats(lat_rows)

    def rate(k: str, n: int) -> float:
        return _r(sum(1 for r in tops[k] if r is not None and r <= n) / max(len(tops[k]), 1), 3) or 0.0

    stage_quality = {s: {"top1": rate(k, 1), "top10": rate(k, 10)} for s, k in
                     (("sparse (BM25)", "sparse"), ("dense (BGE)", "dense"), ("RRF fusion", "rrf"), ("rerank", "final"))}
    stages = [
        {"stage": "Per-stage latency · mean ms", "metrics": {k.replace("_ms", ""): v["mean"] for k, v in lat.items()}},
        {"stage": "Per-stage latency · p95 ms", "metrics": {k.replace("_ms", ""): v["p95"] for k, v in lat.items()}},
        {"stage": "Ground truth ranked #1, by stage", "metrics": {n: v["top1"] for n, v in stage_quality.items()}},
        {"stage": "Ground truth in top-10, by stage", "metrics": {n: v["top10"] for n, v in stage_quality.items()}},
    ]
    return {"name": "hybrid_search", "title": FLOW_TITLES["hybrid_search"], "stages": stages, "examples": examples,
            "latency": lat, "stage_quality": stage_quality, "sample_queries": len(sample),
            "reranker_used": bool(use_reranker and any(e["stages"][4]["metrics"]["ms"] is not None for e in examples)),
            "summary": {"sample_queries": len(sample), "mean_total_ms": lat["total_ms"]["mean"],
                        "p95_total_ms": lat["total_ms"]["p95"]}}


# ----------------------------------------------------------------------------- Flow D
def flow_evaluation(pipe, queries: Sequence[dict[str, Any]] | None = None, report: dict[str, Any] | None = None,
                    mine_per_slice: int = 40) -> dict[str, Any]:
    qs = _load_queries(pipe, queries)
    source = "eval_report.json"
    if report is None:
        rp = pipe.settings.paths.abs("metrics_dir") / "eval_report.json"
        if rp.exists():
            report = json.loads(rp.read_text(encoding="utf-8"))
        else:
            sample = _stratified(qs, 20)
            report = Evaluator(pipe).run(sample, with_rerank=True, with_splade=False)
            source = f"on-the-fly sample ({len(sample)} queries)"
    met = report["metrics"]
    ladder = []
    for m in Evaluator.METHODS:
        if m in met:
            o = met[m]["overall"]
            ladder.append({"method": METHOD_LABELS[m], "ndcg@10": o["ndcg@10"], "recall@5": o["recall@5"],
                           "recall@20": o["recall@20"], "mrr@10": o["mrr@10"],
                           **{f"ndcg@10 {SLICE_LABELS[s]}": met[m][s]["ndcg@10"] for s in ("exact_sku", "rare_brand", "semantic_intent") if s in met[m]}})
    stages = [
        {"stage": f"1 · Benchmark ({source})", "metrics": {"queries": report["n_queries"], **{f"{k}": v for k, v in report["slice_counts"].items()},
                                                          "catalog_size": report["catalog_size"], "eval_seconds": report.get("eval_seconds")}},
        {"stage": "2 · Quality ladder (overall NDCG@10)", "metrics": {r["method"]: r["ndcg@10"] for r in ladder}},
    ]

    # mine per-query examples: where fusion rescues a branch, and where it loses to one
    ev = Evaluator(pipe)
    wins = ties = losses = 0
    rescues, regressions = [], []
    docs_by_id = {d["doc_id"]: d for d in pipe.docs}
    for q in _stratified(qs, mine_per_slice):
        ranks = ev._rank_all(q["query"], with_rerank=False, with_splade=False)
        rb, rd, rh = (_best_rank(ranks[k], q["relevant"]) for k in ("bm25", "dense", "hybrid_bm25"))
        rr = lambda r: 1 / r if r and r <= 10 else 0.0  # noqa: E731
        hy, lo, hi = rr(rh), min(rr(rb), rr(rd)), max(rr(rb), rr(rd))
        case = {"query": q["query"], "slice": SLICE_LABELS[q["slice"]], "bm25_rank": rb, "dense_rank": rd,
                "hybrid_rank": rh, "ground_truth": next((docs_by_id[i]["title"] for i in q["relevant"] if i in docs_by_id), "?")}
        if hy > hi:
            wins += 1
        elif hy < hi:
            losses += 1
        else:
            ties += 1
        if hy > lo:
            rescues.append((hy - lo, case))
        if hy < hi:
            regressions.append((hi - hy, case))
    rescues.sort(key=lambda x: -x[0])
    regressions.sort(key=lambda x: -x[0])
    chosen, used = [], set()
    for sl in SLICE_LABELS.values():  # best rescue per slice first, then the next-best overall
        c = next((c for _, c in rescues if c["slice"] == sl), None)
        if c:
            chosen.append(c)
            used.add(c["query"])
    chosen += [c for _, c in rescues if c["query"] not in used][:max(0, 3 - len(chosen))]
    examples = [{"kind": "hybrid rescues the weaker branch", "label": c["query"], **c} for c in chosen]
    examples += [{"kind": "hybrid worse than the better branch", "label": c["query"], **c} for _, c in regressions[:2]]
    stages.append({"stage": "3 · Hybrid vs each branch (per-query, mined sample)", "metrics": {
        "queries_mined": wins + ties + losses, "matches_better_branch": wins + ties,
        "beats_weaker_branch": len(rescues), "worse_than_better_branch": losses}})
    return {"name": "evaluation", "title": FLOW_TITLES["evaluation"], "stages": stages, "examples": examples,
            "ladder": ladder, "report": {k: report[k] for k in ("n_queries", "slice_counts", "catalog_size", "generated_at") if k in report},
            "summary": {"best_method": max(ladder, key=lambda r: r["ndcg@10"])["method"] if ladder else None,
                        "best_ndcg@10": max((r["ndcg@10"] for r in ladder), default=None),
                        "matches_better_branch": wins + ties, "beats_weaker_branch": len(rescues),
                        "worse_than_better_branch": losses, "queries_mined": wins + ties + losses}}


# ----------------------------------------------------------------------------- Flow E
DEMO_DOCS = {
    "sku": {"doc_id": "FLOW-DEMO-1", "sku": "FLW-4410-Z", "brand": "Krova", "category": "valves",
            "title": "Krova Pressure Relief Valve FLW-4410-Z", "oem_codes": ["OEM-FL-44100"],
            "description": "Adjustable cartridge vents excess pressure to protect pumps and circuits. Revision 1."},
    "semantic": {"doc_id": "FLOW-DEMO-2", "sku": "TVX-GS0042", "brand": "Tavrix", "category": "outdoor",
                 "title": "Tavrix Glacier Soup Flask", "oem_codes": [],
                 "description": "Vacuum flask that keeps soup piping hot during glacier expeditions and winter camps."},
}


def _rank_of_doc(pipe, query: str, doc_id: str) -> tuple[int | None, float]:
    res = pipe.search(query, top_k=20, sparse_mode="bm25")
    for h in res["hits"]:
        if h["doc_id"] == doc_id:
            return h["rank"], res["timings"]["total_ms"]
    return None, res["timings"]["total_ms"]


def flow_live_ingestion(pipe) -> dict[str, Any]:
    """Runs three ingestion scenarios on a snapshot and restores the original index afterwards."""
    meta_backup = copy.deepcopy(pipe.meta)
    size_before = pipe.active_count()
    examples: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        pipe.save(tmp)
        try:
            # 1) brand-new part number: exact SKU + stripped variant
            doc1 = DEMO_DOCS["sku"]
            qs1 = [doc1["sku"], re.sub(r"[^A-Za-z0-9]", "", doc1["sku"]).lower()]
            n0 = pipe.active_count()
            before = [_rank_of_doc(pipe, q, doc1["doc_id"])[0] for q in qs1]
            up = pipe.upsert([doc1], persist=False)
            after = [_rank_of_doc(pipe, q, doc1["doc_id"]) for q in qs1]
            examples.append(_ing_example("New part number", doc1, qs1, before, after, up, n0))
            # 2) brand-new product found by a paraphrase
            doc2 = DEMO_DOCS["semantic"]
            q2 = ["flask for hot soup on a glacier", "keep my soup warm on an ice expedition"]
            n0 = pipe.active_count()
            before = [_rank_of_doc(pipe, q, doc2["doc_id"])[0] for q in q2]
            up = pipe.upsert([doc2], persist=False)
            after = [_rank_of_doc(pipe, q, doc2["doc_id"]) for q in q2]
            examples.append(_ing_example("New product, semantic query", doc2, q2, before, after, up, n0))
            # 3) revision of an existing doc: the stale SKU text must disappear from every result list
            doc3 = {**doc1, "sku": "FLW-4411-Z", "title": "Krova Pressure Relief Valve FLW-4411-Z",
                    "description": doc1["description"].replace("Revision 1", "Revision 2")}
            q3 = ["FLW-4410-Z", "FLW-4411-Z"]
            n0 = pipe.active_count()
            before = [_rank_of_doc(pipe, q, doc1["doc_id"])[0] for q in q3]
            up = pipe.upsert([doc3], persist=False)
            after = [_rank_of_doc(pipe, q, doc1["doc_id"]) for q in q3]
            stale = sum(1 for q in q3 for h in pipe.search(q, top_k=20)["hits"] if h["sku"] == doc1["sku"])
            ex = _ing_example("Revise an existing doc (replace)", doc3, q3, before, after, up, n0)
            ex["expectation"] = ("old revision is tombstoned (0 stale hits); rank = position of this doc_id, now the revised "
                                 "version, and the new SKU ranks #1")
            ex["stale_hits"] = stale
            ex["passed"] = stale == 0 and after[1][0] == 1
            examples.append(ex)
            peak = pipe.stats()
        finally:
            pipe.load(tmp)          # roll back to the snapshot (persisted index on disk was never touched)
            pipe.meta = meta_backup
    ups = [e["upsert_ms"] for e in examples]
    qms = [m for e in examples for m in e["query_ms_after"]]
    stages = [
        {"stage": "1 · Validate & normalise", "metrics": {"documents_ingested": len(examples), "replaced": peak["tombstoned"]}},
        {"stage": "2 · Update BM25 / SPLADE / dense in place", "metrics": {
            "mean_upsert_ms": _r(statistics.fmean(ups), 1),
            "mean_bm25_ms": _r(statistics.fmean(e["stage_ms"]["bm25_ms"] for e in examples), 1),
            "mean_splade_ms": _r(statistics.fmean(e["stage_ms"]["splade_ms"] for e in examples), 1),
            "mean_dense_ms": _r(statistics.fmean(e["stage_ms"]["dense_ms"] for e in examples), 1)}},
        {"stage": "3 · Query immediately", "metrics": {
            "mean_query_ms": _r(statistics.fmean(qms), 1), "found_at_rank_1": f"{sum(e['rank1_hits'] for e in examples)}/{sum(len(e['query_ms_after']) for e in examples)}",
            "scenarios_passed": f"{sum(1 for e in examples if e['passed'])}/{len(examples)}"}},
        {"stage": "4 · Roll back to snapshot", "metrics": {"catalog_before": size_before, "catalog_after_rollback": pipe.active_count(),
                                                          "tombstones_after_rollback": len(pipe.deleted)}},
    ]
    return {"name": "live_ingestion", "title": FLOW_TITLES["live_ingestion"], "stages": stages, "examples": examples,
            "summary": {"mean_upsert_ms": _r(statistics.fmean(ups), 1), "mean_query_ms": _r(statistics.fmean(qms), 1),
                        "all_passed": all(e["passed"] for e in examples)}}


def _ing_example(label: str, doc: dict[str, Any], queries: list[str], before: list[int | None],
                 after: list[tuple[int | None, float]], up: dict[str, Any], size_before: int) -> dict[str, Any]:
    ranks = [a[0] for a in after]
    return {"kind": label, "label": f"{label}: {doc['title']}", "document": {k: doc[k] for k in ("doc_id", "sku", "brand", "title")},
            "queries": queries, "rank_before": before, "rank_after": ranks, "query_ms_after": [a[1] for a in after],
            "upsert_ms": _r(sum(v for k, v in up["timings"].items() if k != "persist_ms"), 1), "stage_ms": up["timings"],
            "catalog_before": size_before, "catalog_after": up["catalog_size"], "replaced": up["replaced"],
            "rank1_hits": sum(1 for r in ranks if r == 1), "expectation": "found within the top 3 right after upsert",
            "passed": all(r is not None and r <= 3 for r in ranks)}


# ----------------------------------------------------------------------------- orchestration
FLOW_FUNCS: dict[str, Callable[..., dict[str, Any]]] = {
    "data_generation": flow_data_generation, "index_build": flow_index_build, "hybrid_search": flow_hybrid_search,
    "evaluation": flow_evaluation, "live_ingestion": flow_live_ingestion,
}


def overall_metrics(pipe, flows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Cross-flow scorecard plus pass/fail checks."""
    out: dict[str, Any] = {"gpu": {k: v for k, v in gpu_info(pipe.settings.models.fp16).items()
                                   if k in ("device_name", "precision", "vram_allocated_mb", "vram_reserved_mb", "faiss_gpu")}}
    checks: list[dict[str, Any]] = []
    if "data_generation" in flows:
        s = flows["data_generation"]["summary"]
        out["catalog_products"], out["benchmark_queries"] = s["products"], s["queries"]
    if "index_build" in flows:
        s = flows["index_build"]["summary"]
        out["build_seconds"], out["reload_seconds"] = s["total_build_seconds"], s["reload_seconds"]
        if s["reload_seconds"] is not None:
            checks.append({"check": "indexes reload in < 2 s", "passed": s["reload_seconds"] < 2.0})
    if "hybrid_search" in flows:
        f = flows["hybrid_search"]
        out["latency_ms"] = {k: v["mean"] for k, v in f["latency"].items()}
        out["p95_total_ms"] = f["summary"]["p95_total_ms"]
        sku = [e for e in f["examples"] if e["slice"] == "exact_sku"]
        checks.append({"check": "exact-SKU examples rank the part #1 after fusion",
                       "passed": bool(sku) and all(re.search(r"RRF #1(?!\d)", e["trace"]) for e in sku)})
    if "evaluation" in flows:
        f = flows["evaluation"]
        lad = {r["method"]: r for r in f["ladder"]}
        out["quality"] = {m: {k: lad[m][k] for k in ("ndcg@10", "recall@20", "mrr@10")} for m in lad}
        out["hybrid_vs_branches"] = {k: f["summary"][k] for k in (
            "queries_mined", "matches_better_branch", "beats_weaker_branch", "worse_than_better_branch")}
        singles = [lad[m]["ndcg@10"] for m in ("BM25", "SPLADE", "BGE dense") if m in lad]
        if singles and "Hybrid RRF (BM25)" in lad:
            checks.append({"check": "hybrid overall NDCG@10 beats every single index",
                           "passed": lad["Hybrid RRF (BM25)"]["ndcg@10"] > max(singles)})
    if "live_ingestion" in flows:
        s = flows["live_ingestion"]["summary"]
        out["ingest_ms"], out["query_after_ingest_ms"] = s["mean_upsert_ms"], s["mean_query_ms"]
        checks.append({"check": "ingested documents are searchable immediately", "passed": s["all_passed"]})
    for name, f in flows.items():
        checks.append({"check": f"{name}: >= 2 worked examples", "passed": len(f["examples"]) >= 2})
    out["checks"] = checks
    out["all_checks_passed"] = all(c["passed"] for c in checks)
    return out


def run_flow(pipe, name: str, **kw: Any) -> dict[str, Any]:
    if name not in FLOW_FUNCS:
        raise ValueError(f"unknown flow {name!r}; choose from {FLOW_ORDER}")
    t0 = time.perf_counter()
    res = FLOW_FUNCS[name](pipe, **kw) if kw else FLOW_FUNCS[name](pipe)
    res["blurb"] = FLOW_BLURBS[name]
    res["seconds"] = round(time.perf_counter() - t0, 2)
    return res


def run_all_flows(pipe, queries: Sequence[dict[str, Any]] | None = None, use_reranker: bool = True) -> dict[str, Any]:
    """Run flows A-E in order and attach the overall scorecard."""
    flows: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    flows["data_generation"] = run_flow(pipe, "data_generation", queries=queries)
    flows["index_build"] = run_flow(pipe, "index_build")
    flows["hybrid_search"] = run_flow(pipe, "hybrid_search", queries=queries, use_reranker=use_reranker)
    flows["evaluation"] = run_flow(pipe, "evaluation", queries=queries)
    flows["live_ingestion"] = run_flow(pipe, "live_ingestion")
    return {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "total_seconds": round(time.perf_counter() - t0, 1),
            "flows": flows, "overall": overall_metrics(pipe, flows)}
