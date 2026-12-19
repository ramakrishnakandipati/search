"""Flask REST API + Flasgger Swagger UI (/apidocs)."""
from __future__ import annotations
import sys, threading
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flasgger import Swagger
from flask import Flask, jsonify, request
from flask_cors import CORS
from src.config import Paths, get_settings
from src.logger import get_logger

log = get_logger("api", "api.log")
BOOL = ("use_ltr_meta_ranker", "use_onnx", "enable_dynamic_bypass", "enable_llm_query_expansion")
INTS = {"stage1_top_n": (1, 1000), "stage2_top_k": (1, 200), "final_top_k": (1, 100), "rrf_k": (0, 1000)}


class ApiError(Exception):
    def __init__(self, msg, code=400): self.msg, self.code = msg, code


def create_app(engine=None, outputs_dir=None, llm=None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    app.config["SWAGGER"] = {"title": "Hybrid Retrieval + Cross-Encoder Re-Ranking API", "uiversion": 3}
    Swagger(app)
    state = {"engine": engine, "paths": Paths(outputs_dir) if outputs_dir else (engine.paths if engine else Paths())}
    init_lock, job_lock = threading.Lock(), threading.Lock()

    def get_engine():
        with init_lock:
            if state["engine"] is None:
                from src.pipeline import SearchEngine
                p = state["paths"]
                if not (p.models / "docstore.parquet").exists(): raise ApiError("no index found; POST /api/v1/index/rebuild first", 503)
                state["engine"] = SearchEngine.load(p, llm)
            return state["engine"]

    def body():
        d = request.get_json(silent=True)
        if not isinstance(d, dict): raise ApiError("JSON object body required")
        return d

    def parse_search(d):
        q = d.get("query")
        if not isinstance(q, str) or not q.strip(): raise ApiError("'query' must be a non-empty string")
        c = get_settings().retrieval
        kw = {"stage1_top_n": c["stage1_top_n"], "stage2_top_k": c["stage2_top_k"], "final_top_k": c["final_top_k"], "rrf_k": c["rrf_k"]}
        for k, (lo, hi) in INTS.items():
            if k in d:
                if not isinstance(d[k], int) or isinstance(d[k], bool) or not lo <= d[k] <= hi: raise ApiError(f"'{k}' must be an integer in [{lo}, {hi}]")
                kw[k] = d[k]
        for k in BOOL:
            if k in d:
                if not isinstance(d[k], bool): raise ApiError(f"'{k}' must be boolean")
                kw[k] = d[k]
        f = d.get("filters", {})
        if f is None: f = {}
        if not isinstance(f, dict): raise ApiError("'filters' must be an object")
        if f.get("max_price") is not None and not isinstance(f["max_price"], (int, float)): raise ApiError("filters.max_price must be a number")
        if f.get("in_stock") is not None and not isinstance(f["in_stock"], bool): raise ApiError("filters.in_stock must be boolean")
        kw["filters"] = f
        return q.strip(), kw

    @app.errorhandler(ApiError)
    def _api_err(e): return jsonify(error=e.msg), e.code

    @app.errorhandler(404)
    def _nf(e): return jsonify(error="not found"), 404

    @app.errorhandler(Exception)
    def _err(e):
        log.exception("unhandled error")
        return jsonify(error="internal error", detail=str(e)), 500

    @app.get("/health")
    def health():
        """Service health
        ---
        responses: {200: {description: health, CUDA, GPU VRAM, index size, models, LLM reachability}}
        """
        try: return jsonify(get_engine().health())
        except ApiError:
            from src.config import get_device
            from src.llm_client import LocalLLM
            return jsonify(status="no_index", gpu=get_device().info(), llm={"reachable": (llm or LocalLLM()).is_online()})

    @app.post("/api/v1/search")
    def search():
        """Multi-stage search
        ---
        parameters:
          - {in: body, name: body, required: true, schema: {type: object, required: [query], properties: {query: {type: string}, stage1_top_n: {type: integer}, stage2_top_k: {type: integer}, final_top_k: {type: integer}, rrf_k: {type: integer}, filters: {type: object}, use_ltr_meta_ranker: {type: boolean}, use_onnx: {type: boolean}, enable_dynamic_bypass: {type: boolean}, enable_llm_query_expansion: {type: boolean}}}}
        responses: {200: {description: ranked results with per-stage scores and latency}, 400: {description: validation error}}
        """
        q, kw = parse_search(body()); out = get_engine().search(q, **kw)
        log.info("search q=%r total_ms=%.1f bypass=%s", q, out["latency_ms"]["total_ms"], out["stage3_bypassed"])
        return jsonify(out)

    @app.post("/api/v1/compare")
    def compare():
        """Side-by-side bm25_only / dense_only / hybrid_rrf / hybrid_ce_rerank
        ---
        parameters:
          - {in: body, name: body, required: true, schema: {type: object, required: [query], properties: {query: {type: string}, final_top_k: {type: integer}, filters: {type: object}}}}
        responses: {200: {description: per-strategy rankings, overlap and rank shifts}}
        """
        q, kw = parse_search(body())
        return jsonify(get_engine().compare(q, top_k=kw["final_top_k"], stage1_top_n=kw["stage1_top_n"], stage2_top_k=kw["stage2_top_k"], rrf_k=kw["rrf_k"], filters=kw["filters"]))

    @app.post("/api/v1/index/rebuild")
    def rebuild():
        """Rebuild BM25 + FAISS from uploaded documents or regenerate the synthetic catalog
        ---
        parameters:
          - {in: body, name: body, schema: {type: object, properties: {documents: {type: array, items: {type: object}}, num_docs: {type: integer}, seed: {type: integer}}}}
        responses: {200: {description: rebuilt}, 409: {description: another job running}}
        """
        d = request.get_json(silent=True) or {}
        if not job_lock.acquire(blocking=False): raise ApiError("another build/evaluation is running", 409)
        try:
            import pandas as pd
            from src.data_generator import build_dataset
            from src.pipeline import SearchEngine
            p = state["paths"]
            if d.get("documents"):
                df = pd.DataFrame(d["documents"]); need = {"sku", "title", "category", "brand", "price", "in_stock"}
                if not need <= set(df.columns): raise ApiError(f"documents need fields {sorted(need)}")
                df["doc_id"] = range(len(df)); df["description"] = df.get("description", "")
                for c, v in (("ctr_30d", .05), ("cvr_30d", .02), ("profit_margin", .2)):
                    if c not in df: df[c] = v
                df["text"] = df["title"].astype(str) + ". " + df["description"].astype(str)
                df.to_parquet(p.data / "catalog.parquet", index=False)
            else:
                n = d.get("num_docs", 500)
                if not isinstance(n, int) or not 10 <= n <= 20000: raise ApiError("num_docs must be an integer in [10, 20000]")
                df, _ = build_dataset(n, max(20, n // 10), d.get("seed", 42), p, llm)
            state["engine"] = SearchEngine.build(df, p, llm)
            return jsonify(status="rebuilt", documents=len(df))
        finally: job_lock.release()

    @app.post("/api/v1/evaluate")
    def evaluate():
        """Run the offline evaluation suite; refreshes outputs/metrics and outputs/plots
        ---
        parameters:
          - {in: body, name: body, schema: {type: object, properties: {num_queries: {type: integer}, with_onnx: {type: boolean}}}}
        responses: {200: {description: metrics}, 409: {description: another job running}}
        """
        d = request.get_json(silent=True) or {}
        nq = d.get("num_queries", 50)
        if not isinstance(nq, int) or not 4 <= nq <= 1000: raise ApiError("num_queries must be an integer in [4, 1000]")
        eng = get_engine()
        if not job_lock.acquire(blocking=False): raise ApiError("another build/evaluation is running", 409)
        try:
            from src.data_generator import generate_queries
            from src.evaluation.benchmark import run_benchmark, train_meta_ranker
            qs = generate_queries(eng.docs, nq, 42)
            if eng.ltr is None: train_meta_ranker(eng, max(100, nq), 42, qs)
            res = run_benchmark(eng, qs, with_onnx=bool(d.get("with_onnx", False)))
            return jsonify(status="ok", n_queries=len(qs), overall=res["ablation"]["overall"], bypass_rate=res["ablation"]["bypass_rate"],
                           plots=sorted(x.name for x in eng.paths.plots.glob("*.png")))
        finally: job_lock.release()

    @app.post("/api/v1/llm/judge")
    def judge():
        """LLM-as-a-Judge: grade top-K results 0-3
        ---
        parameters:
          - {in: body, name: body, required: true, schema: {type: object, required: [query], properties: {query: {type: string}, top_k: {type: integer}, use_ltr_meta_ranker: {type: boolean}}}}
        responses: {200: {description: grades and rationales}}
        """
        from src.evaluation.llm_judge import judge as run_judge
        d = body(); q, kw = parse_search(d); eng = get_engine()
        kw["final_top_k"] = int(d.get("top_k", 5)) if isinstance(d.get("top_k", 5), int) else 5
        res = eng.search(q, **kw)
        return jsonify(run_judge(q, res["results"], eng.llm, eng.paths))

    return app


if __name__ == "__main__":
    a = get_settings().api
    create_app().run(host=a["host"], port=a["port"], threaded=True)
