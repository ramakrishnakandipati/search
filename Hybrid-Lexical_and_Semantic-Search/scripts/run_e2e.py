"""Single-command end-to-end run: generate data -> build indexes -> evaluate -> verify the Flask API.

    python scripts/run_e2e.py [--index-type flat|hnsw] [--no-rerank] [--skip-generate] [--max-queries N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.app import create_app  # noqa: E402
from data.generate_catalog import main as generate  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.evaluator import (METHOD_LABELS, METRICS, SLICE_LABELS, Evaluator, load_queries,  # noqa: E402
                           plot_report, save_report)
from src.flows import run_all_flows  # noqa: E402
from src.gpu_utils import gpu_info  # noqa: E402
from src.pipeline import HybridSearchPipeline  # noqa: E402


def step(msg: str) -> None:
    print(f"\n=== {msg} " + "=" * max(0, 70 - len(msg)), flush=True)


def check(cond: bool, label: str, failures: list[str]) -> None:
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")
    if not cond:
        failures.append(label)


def print_table(report: dict, metric: str) -> None:
    metrics = report["metrics"]
    methods = [m for m in METHOD_LABELS if m in metrics]
    slices = [s for s in SLICE_LABELS if s in metrics[methods[0]]]
    print(f"\n  {metric.upper()}")
    print("  " + "method".ljust(22) + "".join(SLICE_LABELS[s].rjust(17) for s in slices))
    for m in methods:
        print("  " + METHOD_LABELS[m].ljust(22) + "".join(f"{metrics[m][s][metric]:17.3f}" for s in slices))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index-type", choices=["flat", "hnsw"], default=None)
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    ap.add_argument("--max-queries", type=int, default=None)
    a = ap.parse_args()
    failures: list[str] = []
    t_start = time.perf_counter()
    settings = load_settings()
    if a.index_type:
        settings.faiss.index_type = a.index_type

    step("1/6 generate synthetic catalog + benchmark")
    if a.skip_generate and settings.paths.abs("catalog").exists():
        print("  skipped (existing files)")
    else:
        generate([])
    docs = [json.loads(l) for l in settings.paths.abs("catalog").read_text(encoding="utf-8").splitlines() if l]
    queries = load_queries(settings.paths.abs("queries"))
    check(len(docs) >= 2500, f"catalog has {len(docs)} docs (>= 2500)", failures)

    step("2/6 build BM25 + SPLADE + BGE/FAISS indexes")
    print("  gpu:", {k: v for k, v in gpu_info().items() if k in ("device_name", "precision", "faiss_gpu")})
    pipe = HybridSearchPipeline(settings)
    build = pipe.build(docs)
    print("  build timings:", build["timings"], "| faiss:", pipe.stats()["faiss_backend"])
    t0 = time.perf_counter()
    reload_pipe = HybridSearchPipeline(settings)
    reload_pipe.load()
    load_s = time.perf_counter() - t0
    check(load_s < 2.0, f"persisted indexes reload in {load_s:.2f}s (< 2s)", failures)
    check(reload_pipe.active_count() == len(docs), "reloaded catalog size matches", failures)
    pipe = reload_pipe

    step("3/6 hybrid search + zero-hit guard")
    for q in ["footwear for muddy trails", "PRT-4092-B", "Krova ultralight stove", "XJ900REV2"]:
        r = pipe.search(q, top_k=3, sparse_mode="both")
        print(f"  {q!r} [{r['routing']['route']}] total={r['timings']['total_ms']}ms")
        for h in r["hits"]:
            print(f"     {h['badge']:<34} {h['title']}")
    r = pipe.search("PRT-4092-B", top_k=1)
    check(r["hits"][0]["sku"] == "PRT-4092-B", "exact SKU 'PRT-4092-B' ranks first", failures)
    r = pipe.search("XJ900REV2", top_k=1)
    check(r["hits"][0]["sku"] == "XJ900-REV2", "stripped 'XJ900REV2' finds XJ900-REV2", failures)
    r = pipe.search("footwear for muddy trails", top_k=10)
    check(all(h["sparse_rank"] is None or (h["sparse_score"] or 0) > 0 for h in r["hits"]),
          "zero-hit guard: no sparse rank without a sparse score", failures)

    step("4/6 offline IR evaluation")
    qs = queries[:a.max_queries] if a.max_queries else queries
    report = Evaluator(pipe).run(qs, with_rerank=not a.no_rerank)
    path = save_report(report, settings.paths.abs("metrics_dir"))
    plots = plot_report(report, settings.paths.abs("plots_dir"))
    print(f"  {report['n_queries']} queries in {report['eval_seconds']}s -> {path}")
    print(f"  {len(plots)} charts -> {settings.paths.abs('plots_dir')}")
    for m in METRICS:
        print_table(report, m)
    met = report["metrics"]
    nd = lambda m, sl: met[m][sl]["ndcg@10"]  # noqa: E731
    singles = [m for m in ("bm25", "splade", "dense") if m in met]
    check(nd("hybrid_bm25", "overall") > max(nd(m, "overall") for m in singles),
          "hybrid RRF overall NDCG@10 beats every single index", failures)
    check(nd("hybrid_bm25", "exact_sku") > nd("dense", "exact_sku"),
          "hybrid rescues exact-SKU queries that dense-only misses", failures)
    check(nd("hybrid_bm25", "semantic_intent") > nd("bm25", "semantic_intent"),
          "hybrid rescues semantic queries that BM25-only misses", failures)
    if "hybrid_bm25_rerank" in met:
        check(nd("hybrid_bm25_rerank", "overall") >= nd("hybrid_bm25", "overall"),
              "reranker does not hurt overall NDCG@10", failures)
    for sl in ("exact_sku", "rare_brand", "semantic_intent"):  # informational, not a pass/fail gate
        best = max(singles, key=lambda m: nd(m, sl))
        print(f"  info {sl}: hybrid {nd('hybrid_bm25', sl):.3f} vs best single ({best}) {nd(best, sl):.3f}")

    step("5/6 verify Flask API")
    app = create_app(pipeline=pipe, settings=settings)
    c = app.test_client()
    check(c.get("/api/v1/health").get_json()["index_ready"], "GET /api/v1/health", failures)
    check("device_name" in c.get("/health/gpu").get_json(), "GET /health/gpu", failures)
    s = c.post("/api/v1/search", json={"query": "PRT-4092-B", "top_k": 3, "use_reranker": not a.no_rerank})
    check(s.status_code == 200 and s.get_json()["hits"][0]["sku"] == "PRT-4092-B", "POST /api/v1/search", failures)
    check(c.post("/api/v1/search/compare", json={"query": "Krova ultralight stove"}).status_code == 200,
          "POST /api/v1/search/compare", failures)
    up = c.post("/api/v1/index/upsert", json={"documents": [{"sku": "NEW-9001-X", "brand": "Krova",
                "title": "Krova Thermal Flask NEW-9001-X", "description": "keeps soup hot on glacier expeditions"}]})
    check(up.status_code == 200, "POST /api/v1/index/upsert", failures)
    live = c.post("/api/v1/search", json={"query": "NEW-9001-X", "top_k": 1}).get_json()
    check(live["hits"][0]["sku"] == "NEW-9001-X", "upserted SKU searchable immediately", failures)
    live = c.post("/api/v1/search", json={"query": "flask for hot soup on a glacier", "top_k": 3}).get_json()
    check(any(h["sku"] == "NEW-9001-X" for h in live["hits"]), "upserted doc found by semantic query", failures)
    ev = c.post("/api/v1/evaluate", json={"max_queries": 20, "use_reranker": False, "save": False})
    check(ev.status_code == 200, "POST /api/v1/evaluate", failures)
    # undo the demo upsert so the persisted index equals the generated catalog
    pipe.build(docs)

    step("6/6 end-to-end flows A-E (stage metrics, examples, overall scorecard)")
    flows = run_all_flows(pipe, use_reranker=not a.no_rerank)
    fpath = settings.paths.abs("metrics_dir") / "flows_report.json"
    fpath.write_text(json.dumps(flows, indent=2), encoding="utf-8")
    for name, f in flows["flows"].items():
        print(f"  {f['title']}: {len(f['stages'])} stages, {len(f['examples'])} examples ({f['seconds']}s)")
    for c in flows["overall"]["checks"]:
        check(c["passed"], c["check"], failures)
    print(f"  report -> {fpath}")

    print(f"\nDone in {time.perf_counter() - t_start:.0f}s - {'ALL CHECKS PASSED' if not failures else 'FAILED: ' + '; '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
