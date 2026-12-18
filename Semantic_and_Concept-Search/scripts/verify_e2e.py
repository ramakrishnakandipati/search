"""Verify outputs/ artifacts, metrics sanity and every Flask route. Exit code 0 on success."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import get_settings  # noqa: E402

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def make_client(url: str | None):
    if url:
        import requests

        class C:
            def get(self, p, **k): return R(requests.get(url + p, timeout=300, **k))
            def post(self, p, json=None): return R(requests.post(url + p, json=json, timeout=900))
        class R:
            def __init__(self, r): self.status_code, self._r = r.status_code, r
            def get_json(self): return self._r.json()
        return C()
    from api.app import create_app
    return create_app().test_client()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="test a live server instead of the in-process Flask client")
    ap.add_argument("--rebuild", action="store_true", help="also exercise POST /index/build")
    a = ap.parse_args()
    s = get_settings()
    from src.pipeline import get_pipeline
    if not (s.metrics_dir / "eval_metrics.json").exists():
        print("outputs missing; running pipeline first ...")
        get_pipeline().run_all(use_llm=True)

    for sub in ("models", "plots", "feature_visualizations", "metrics", "logs"):
        files = [p for p in (s.outputs / sub).rglob("*") if p.is_file() and p.stat().st_size > 0]
        check(f"outputs/{sub} populated", bool(files), f"({len(files)} files)")
    required = ["models/faiss_hnsw/catalog.index", "models/faiss_hnsw/embeddings.npy", "models/faiss_hnsw/catalog_meta.json",
                "plots/retrieval_metrics_comparison.png", "plots/latency_breakdown_p50_p95.png", "plots/hnsw_efsearch_tradeoff.png",
                "feature_visualizations/embedding_space_projection.png", "feature_visualizations/query_sku_cosine_heatmap.png",
                "feature_visualizations/catalog_enrichment_impact.png", "metrics/eval_metrics.json",
                "metrics/eval_metrics_summary.csv", "metrics/latency_benchmark.csv", "logs/pipeline_execution.log",
                "logs/pipeline_events.jsonl"]
    for rel in required:
        p = s.outputs / rel
        check(rel, p.exists() and p.stat().st_size > 0)
    # Training artifacts only exist after `make train`; report, don't fail.
    for rel in ("plots/contrastive_training_loss.png", "metrics/training_history.json", "logs/training.log"):
        print(f"[INFO] optional {rel}: {'present' if (s.outputs / rel).exists() else 'absent (run make train)'}")

    m = json.loads((s.metrics_dir / "eval_metrics.json").read_text())["models"]
    check("dense Recall@10 > BM25 Recall@10", m["BGE-large Dense"]["Recall@10"] > m["BM25 Lexical"]["Recall@10"],
          f"({m['BGE-large Dense']['Recall@10']:.3f} vs {m['BM25 Lexical']['Recall@10']:.3f})")

    c = make_client(a.url)
    r = c.get("/api/v1/health"); j = r.get_json()
    check("GET /api/v1/health", r.status_code == 200 and "gpu" in j and "llm" in j, f"llm_online={j['llm']['online']}")
    r = c.post("/api/v1/search", json={"query": "footwear for muddy trails", "top_k": 5, "mode": "dense"}); j = r.get_json()
    check("POST /api/v1/search (dense)", r.status_code == 200 and len(j["hits"]) == 5, f"top1={j['hits'][0]['title']}")
    for mode in ("lexical", "hybrid"):
        r = c.post("/api/v1/search", json={"query": "jacket that keeps me dry in a downpour", "mode": mode, "use_llm_parser": True})
        check(f"POST /api/v1/search ({mode}+parser)", r.status_code == 200)
    check("POST /api/v1/search validation 400", c.post("/api/v1/search", json={"query": ""}).status_code == 400)
    r = c.post("/api/v1/enrich", json={"title": "Test Trail Shoe", "category": "Trail Running", "description": "deep lugs"})
    check("POST /api/v1/enrich", r.status_code == 200 and "after" in r.get_json())
    r = c.get("/api/v1/evaluate"); check("GET /api/v1/evaluate", r.status_code == 200 and "models" in r.get_json())
    r = c.get("/api/v1/artifacts"); j = r.get_json()
    check("GET /api/v1/artifacts", r.status_code == 200 and all(j.get(k) for k in ("models", "plots", "metrics", "logs")))
    r = c.get("/api/v1/flow"); j = r.get_json()
    check("GET /api/v1/flow", r.status_code == 200 and len(j["stages"]) == 7 and
          all(len(j["stages"][k]["examples"]) >= 2 for k in ("1_data", "2_enrichment", "4_parse", "5_retrieval")))
    check("GET /api/v1/logs", c.get("/api/v1/logs?name=pipeline_execution.log&n=3").status_code == 200)
    if a.rebuild:
        r = c.post("/api/v1/index/build", json={"use_llm": True}); check("POST /api/v1/index/build", r.status_code == 200)
    else:
        print("[INFO] POST /api/v1/index/build skipped (use --rebuild); covered by pipeline run + validation test")
        check("POST /api/v1/index/build validation", c.post("/api/v1/index/build", json={"use_llm": "x"}).status_code == 400)
    if not a.url:
        check("Swagger /apidocs", c.get("/apidocs/").status_code == 200)
    print("\nRESULT:", "ALL CHECKS PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
