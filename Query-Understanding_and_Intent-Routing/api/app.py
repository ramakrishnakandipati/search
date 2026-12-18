"""Flask REST API (port 5000) with CORS, Pydantic validation, structured errors and Swagger UI at /apidocs."""
from __future__ import annotations

import json
import threading
import time
from typing import Any

from flasgger import Swagger
from flask import Flask, jsonify, request
from flask_cors import CORS
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException

from api.schemas import BatchParseRequest, ConfigUpdate, DistillRequest, ParseRequest, TraceRequest
from src.config import load_config, path
from src.pipeline.qu_router import QURouter, summarize
from src.utils.gpu_monitor import gpu_stats
from src.utils.logger import get_logger

log = get_logger("api")
_router: QURouter | None = None
_lock = threading.Lock()


def get_router() -> QURouter:
    global _router
    if _router is None:
        with _lock:
            if _router is None:
                _router = QURouter()
    return _router


def set_router(r: QURouter | None) -> None:
    global _router
    _router = r


def err(code: str, message: str, status: int, details: Any = None):
    return jsonify({"error": {"code": code, "message": message, "details": details}}), status


def create_app(router: QURouter | None = None) -> Flask:
    if router is not None:
        set_router(router)
    app = Flask(__name__)
    CORS(app)
    app.config["JSON_SORT_KEYS"] = False
    app.config["SWAGGER"] = {"title": "Query Understanding & Intent Routing API", "uiversion": 3}
    Swagger(app, template={"info": {"title": "Query Understanding & Intent Routing API", "version": "1.0",
                                    "description": "Student DeBERTa-v3+CRF with qwen3-vl-30b-a3b-instruct teacher fallback"}})

    @app.errorhandler(ValidationError)
    def _validation(e: ValidationError):
        return err("validation_error", "Request validation failed", 422, json.loads(e.json(include_url=False)))

    @app.errorhandler(HTTPException)
    def _http(e: HTTPException):
        return err(e.name.lower().replace(" ", "_"), e.description or e.name, e.code or 500)

    @app.errorhandler(Exception)
    def _unhandled(e: Exception):
        log.exception("unhandled error")
        return err("internal_error", "Unexpected server error", 500, str(e))

    def body() -> dict[str, Any]:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise ValueError("body must be a JSON object")
        return data

    @app.errorhandler(ValueError)
    def _value(e: ValueError):
        if isinstance(e, ValidationError):  # pydantic v2 errors subclass ValueError
            return _validation(e)
        return err("bad_request", str(e), 400)

    @app.get("/health")
    def health():
        """Service status, active inference backend, teacher reachability and GPU stats.
        ---
        tags: [system]
        responses:
          200: {description: service health}
        """
        r = get_router()
        h = r.health()
        return jsonify({"status": "ok", "active_backend": h["backend"], "teacher": {"model": r.teacher.model, "reachable": h["teacher_online"],
                        "base_url": h["teacher_url"], "enabled": r.teacher.enabled}, "confidence_threshold": h["threshold"],
                        "gpu": gpu_stats(), "catalog_items": len(r.catalog.items)})

    @app.post("/api/v1/parse")
    def parse():
        """Parse one query into filters, residual query and a ranker routing target.
        ---
        tags: [query-understanding]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [query]
              properties:
                query: {type: string, example: "under $50 red dress for summer wedding"}
                use_llm_fallback: {type: boolean, default: true}
                confidence_threshold: {type: number, example: 0.7}
        responses:
          200: {description: parsed query}
          422: {description: validation error}
        """
        req = ParseRequest.model_validate(body())
        out = get_router().parse(req.query, req.use_llm_fallback, req.confidence_threshold)
        return jsonify(out)

    @app.post("/api/v1/batch_parse")
    def batch_parse():
        """GPU-batched parsing for offline query-log backfills.
        ---
        tags: [query-understanding]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [queries]
              properties:
                queries: {type: array, items: {type: string}}
                use_llm_fallback: {type: boolean, default: true}
                batch_size: {type: integer, default: 64}
                include_preview: {type: boolean, default: false}
        responses:
          200: {description: results and aggregate summary}
        """
        req = BatchParseRequest.model_validate(body())
        r = get_router()
        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        for i in range(0, len(req.queries), req.batch_size):
            results += r.parse_batch(req.queries[i:i + req.batch_size], req.use_llm_fallback, req.confidence_threshold)
        wall = time.perf_counter() - t0
        if not req.include_preview:
            for x in results:
                x["matched_catalog_preview"] = []
        return jsonify({"results": results, "summary": summarize(results), "wall_time_s": round(wall, 3),
                        "throughput_qps": round(len(results) / max(wall, 1e-9), 1)})

    @app.post("/api/v1/distill")
    def distill():
        """Annotate raw queries with the qwen3-vl-30b-a3b-instruct teacher (silver BIO labels).
        ---
        tags: [distillation]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [queries]
              properties:
                queries: {type: array, items: {type: string}}
                append_to_train: {type: boolean, default: false}
        responses:
          200: {description: teacher annotations}
          503: {description: teacher unreachable}
        """
        from src.data_gen.llm_distiller import append_to_train
        req = DistillRequest.model_validate(body())
        t = get_router().teacher
        if not t.is_online(force=True):
            return err("teacher_unavailable", f"{t.model} is not reachable (probed {t._probe_urls}); start a local OpenAI-compatible server "
                       "or set LLM_BASE_URL", 503)
        rows = t.annotate_many(req.queries)
        appended = append_to_train(rows) if req.append_to_train else 0
        return jsonify({"model": t.model, "requested": len(req.queries), "annotated": len(rows), "appended_to_train": appended, "rows": rows})

    @app.get("/api/v1/config")
    def get_config():
        """Runtime configuration and taxonomy.
        ---
        tags: [system]
        responses:
          200: {description: config}
        """
        r = get_router()
        cfg = load_config()
        return jsonify({"confidence_threshold": r.threshold, "max_tokens_before_llm": r.max_tokens, "rankers": r.rankers,
                        "verticals": cfg["model"]["verticals"], "tags": cfg["model"]["tags"],
                        "taxonomy": json.loads(open(path("data", "taxonomy.json"), encoding="utf-8").read())})

    @app.post("/api/v1/config")
    def set_config():
        """Update the runtime confidence threshold (0.50-0.95).
        ---
        tags: [system]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                confidence_threshold: {type: number, example: 0.7}
        responses:
          200: {description: updated}
        """
        req = ConfigUpdate.model_validate(body())
        get_router().threshold = req.confidence_threshold
        return jsonify({"confidence_threshold": req.confidence_threshold})

    @app.get("/api/v1/flows")
    def flows_report():
        """Saved end-to-end flows report (stage metrics, worked examples, overall scorecard).
        ---
        tags: [flows]
        responses:
          200: {description: flows report}
          404: {description: report not generated yet}
        """
        from src.flows import load_report
        rep = load_report()
        if rep is None:
            return err("report_missing", "Run `python -m src.flows` (or scripts/run_e2e.sh) to generate outputs/metrics/flows_report.json", 404)
        return jsonify(rep)

    @app.post("/api/v1/flows/trace")
    def flows_trace():
        """Stage-by-stage trace of one query with per-stage latency. `teacher=simulated` uses a dictionary-based stand-in, NOT Qwen.
        ---
        tags: [flows]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [query]
              properties:
                query: {type: string, example: "under $50 red dress for summer wedding"}
                confidence_threshold: {type: number, example: 0.7}
                teacher: {type: string, enum: [offline, simulated], default: offline}
        responses:
          200: {description: trace}
        """
        from src.flows import trace_query
        req = TraceRequest.model_validate(body())
        return jsonify(trace_query(get_router(), req.query, req.confidence_threshold, req.teacher))

    return app


app = None  # created lazily by `flask run`/__main__ so imports stay cheap

if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=5000, debug=False, threaded=True)
