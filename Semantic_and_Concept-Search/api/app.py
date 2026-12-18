"""Production Flask REST API with Swagger docs (flasgger) and request telemetry."""
from __future__ import annotations

import sys
import time
import uuid
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flasgger import Swagger
from flask import Flask, g, jsonify, request
from flask_cors import CORS
from pydantic import ValidationError

from api.schemas import EnrichRequest, IndexBuildRequest, SearchRequest, TrainRequest
from config.settings import get_settings
from src.logging_utils import append_jsonl, get_logger
from src.pipeline import get_pipeline

SWAGGER_TEMPLATE = {
    "info": {"title": "Semantic & Concept Search API", "version": "1.0.0",
             "description": "BGE-large + FAISS HNSW + BM25 + RRF with local Qwen3-coder enrichment."},
    "basePath": "/",
}


def create_app() -> Flask:
    s = get_settings()
    app = Flask(__name__)
    CORS(app)
    Swagger(app, template=SWAGGER_TEMPLATE)
    log = get_logger("flask_api", "flask_api.log")
    pipe = get_pipeline

    @app.before_request
    def _start():
        g.t0 = time.perf_counter()
        g.rid = uuid.uuid4().hex[:10]

    @app.after_request
    def _log(resp):
        if request.path.startswith(("/flasgger_static", "/apidocs", "/apispec")):
            return resp
        ms = (time.perf_counter() - g.t0) * 1000
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "request_id": g.rid, "method": request.method,
               "endpoint": request.path, "status": resp.status_code, "latency_ms": round(ms, 2)}
        if request.method == "POST" and request.is_json:
            body = request.get_json(silent=True) or {}
            rec["mode"] = body.get("mode")
            rec["query"] = str(body.get("query", ""))[:120] or None
        append_jsonl(s.logs_dir / "api_requests.jsonl", rec)
        log.info("%s %s -> %s (%.1f ms)", request.method, request.path, resp.status_code, ms)
        resp.headers["X-Request-Id"] = g.rid
        return resp

    def bad(e: ValidationError):
        return jsonify({"error": "validation_error", "details": e.errors(include_url=False, include_context=False)}), 400

    def body_json():
        return request.get_json(silent=True) or {}

    @app.errorhandler(404)
    def nf(_):
        return jsonify({"error": "not_found"}), 404

    @app.errorhandler(Exception)
    def boom(e):
        log.exception("unhandled error")
        return jsonify({"error": "internal_error", "message": str(e)[:300]}), 500

    @app.get("/api/v1/health")
    def health():
        """Health check: GPU, FAISS index, BGE model and local Qwen3 endpoint status.
        ---
        tags: [System]
        responses:
          200:
            description: Service status
        """
        return jsonify(pipe().health())

    @app.post("/api/v1/search")
    def search():
        """Semantic / lexical / hybrid product search.
        ---
        tags: [Search]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [query]
              properties:
                query: {type: string, example: footwear for muddy trails}
                top_k: {type: integer, default: 10}
                mode: {type: string, enum: [dense, lexical, hybrid], default: dense}
                use_llm_parser: {type: boolean, default: false}
                ef_search: {type: integer, example: 64}
                filters:
                  type: object
                  properties:
                    in_stock_only: {type: boolean}
                    waterproof: {type: boolean}
                    max_price: {type: number}
                    category: {type: string}
        responses:
          200: {description: Ranked results with scores and stage latencies}
          400: {description: Validation error}
        """
        try:
            req = SearchRequest(**body_json())
        except ValidationError as e:
            return bad(e)
        return jsonify(pipe().search(req.query, req.mode, req.top_k, req.filters.model_dump(),
                                     req.use_llm_parser, req.ef_search))

    @app.post("/api/v1/index/build")
    def build():
        """Generate/enrich the catalog, rebuild the HNSW index and regenerate visualizations.
        ---
        tags: [Index]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                regenerate_data: {type: boolean}
                re_enrich: {type: boolean, default: true}
                use_llm: {type: boolean, default: true}
                regenerate_visualizations: {type: boolean, default: true}
        responses:
          200: {description: Build summary}
        """
        try:
            req = IndexBuildRequest(**body_json())
        except ValidationError as e:
            return bad(e)
        p = pipe()
        if req.regenerate_data:
            p.generate_data(force=True)
        out = p.build_index(use_llm=req.use_llm, re_enrich=req.re_enrich or req.regenerate_data)
        if req.regenerate_visualizations:
            out["visualizations"] = p.visualize()
        return jsonify(out)

    @app.post("/api/v1/enrich")
    def enrich():
        """Enrich a single product on the fly (before/after semantic representation).
        ---
        tags: [Enrichment]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [title]
              properties:
                title: {type: string, example: Acme Mudgrip 3 Trail Running Shoes}
                category: {type: string}
                description: {type: string}
                terrain: {type: string}
                price: {type: number}
                waterproof: {type: boolean}
                use_llm: {type: boolean, default: true}
        responses:
          200: {description: before/after representation}
          400: {description: Validation error}
        """
        try:
            req = EnrichRequest(**body_json())
        except ValidationError as e:
            return bad(e)
        d = req.model_dump()
        use_llm = d.pop("use_llm")
        return jsonify(pipe().enrich_single(d, use_llm=use_llm))

    @app.get("/api/v1/evaluate")
    def evaluate():
        """Benchmark BM25 vs BGE-large Dense vs Hybrid RRF (cached unless refresh=1).
        ---
        tags: [Evaluation]
        parameters:
          - {in: query, name: refresh, type: integer, enum: [0, 1], default: 0}
        responses:
          200: {description: Metrics}
        """
        return jsonify(pipe().evaluate(refresh=request.args.get("refresh") in ("1", "true")))

    @app.get("/api/v1/artifacts")
    def artifacts():
        """List all saved artifacts under outputs/.
        ---
        tags: [System]
        responses:
          200: {description: Files grouped by outputs/ subfolder}
        """
        return jsonify(pipe().artifacts())

    @app.post("/api/v1/train")
    def train():
        """(Extra) Run GPU contrastive fine-tuning with MultipleNegativesRankingLoss.
        ---
        tags: [Training]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                epochs: {type: integer, default: 3}
                max_steps: {type: integer}
                use_llm: {type: boolean, default: true}
        responses:
          200: {description: Training history summary}
        """
        try:
            req = TrainRequest(**body_json())
        except ValidationError as e:
            return bad(e)
        h = pipe().train(**req.model_dump())
        return jsonify({k: h.get(k) for k in ("baseline_val_mrr", "final_val_mrr", "accepted", "saved_to", "seconds", "config")})

    @app.get("/api/v1/flow")
    def flow():
        """(Extra) End-to-end flow report: per-stage metrics and worked examples (cached unless refresh=1).
        ---
        tags: [Evaluation]
        parameters:
          - {in: query, name: refresh, type: integer, enum: [0, 1], default: 0}
        responses:
          200: {description: Stage metrics and examples}
        """
        return jsonify(pipe().flow_report(refresh=request.args.get("refresh") in ("1", "true")))

    @app.get("/api/v1/logs")
    def logs():
        """(Extra) Tail a log file from outputs/logs.
        ---
        tags: [System]
        parameters:
          - {in: query, name: name, type: string, default: pipeline_execution.log}
          - {in: query, name: n, type: integer, default: 100}
        responses:
          200: {description: Log lines}
        """
        try:
            n = max(1, min(int(request.args.get("n", 100)), 1000))
            return jsonify({"lines": pipe().logs(request.args.get("name", "pipeline_execution.log"), n)})
        except ValueError as e:
            return jsonify({"error": "validation_error", "message": str(e)}), 400

    return app


app = create_app()

if __name__ == "__main__":
    st = get_settings()
    app.run(host=st.flask_host, port=st.flask_port, debug=False, threaded=True)
