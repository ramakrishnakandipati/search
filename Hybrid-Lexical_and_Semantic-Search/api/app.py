"""Flask REST API for the hybrid search platform (Swagger UI at /apidocs)."""
from __future__ import annotations

import json
import logging
import os
import time
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from flasgger import Swagger
from flask import Flask, g, jsonify, request
from flask_cors import CORS
from pydantic import BaseModel, ValidationError
from werkzeug.exceptions import HTTPException

from api.schemas import BuildRequest, CompareRequest, EvaluateRequest, SearchRequest, UpsertRequest
from src.config import ROOT, Settings, load_settings
from src.evaluator import Evaluator, load_queries, plot_report, save_report
from src.flows import FLOW_BLURBS, FLOW_ORDER, FLOW_TITLES, run_all_flows, run_flow
from src.gpu_utils import gpu_info
from src.pipeline import HybridSearchPipeline, PipelineNotReady

log = logging.getLogger("hybrid.api")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
                   "logger": record.name, "msg": record.getMessage()}
        payload.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    fh = RotatingFileHandler(log_dir / "api.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(JsonFormatter())
    sh = logging.StreamHandler()
    sh.setFormatter(JsonFormatter())
    log.addHandler(fh)
    log.addHandler(sh)


def _within_project(path_str: str) -> Path:
    p = Path(path_str)
    p = p if p.is_absolute() else ROOT / p
    p = p.resolve()
    if ROOT.resolve() not in p.parents and p != ROOT.resolve():
        raise ValueError("path must be inside the project directory")
    if not p.is_file():
        raise ValueError(f"file not found: {path_str}")
    return p


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def create_app(pipeline: HybridSearchPipeline | None = None, settings: Settings | None = None,
               load_index: bool = True, log_dir: str | Path | None = None) -> Flask:
    settings = settings or (pipeline.settings if pipeline else load_settings())
    _setup_logging(Path(log_dir) if log_dir else settings.paths.abs("log_dir"))
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False
    CORS(app)
    Swagger(app, template={
        "info": {"title": "Hybrid Lexical + Semantic Search API", "version": "1.0.0",
                 "description": "BM25/SPLADE + BGE/FAISS fused with RRF, optional cross-encoder reranker."},
        "basePath": "/",
    })

    if pipeline is None:
        pipeline = HybridSearchPipeline(settings)
        if load_index:
            try:
                info = pipeline.load(warmup=True)
                log.info("index loaded", extra={"extra_fields": info})
            except FileNotFoundError:
                log.warning("no persisted index found; POST /api/v1/index/build to create one")
    app.extensions["pipeline"] = pipeline
    pipe: HybridSearchPipeline = pipeline

    def body(model: type[BaseModel]) -> Any:
        data = request.get_json(silent=True)
        if data is None:
            raise ValueError("request body must be valid JSON with Content-Type: application/json")
        return model.model_validate(data)

    # ------------------------------------------------------------------ hooks
    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()
        g.rid = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])

    @app.after_request
    def _finish(resp):
        ms = round((time.perf_counter() - g.get("t0", time.perf_counter())) * 1000, 2)
        resp.headers["X-Request-ID"] = g.get("rid", "-")
        log.info("request", extra={"extra_fields": {"rid": g.get("rid"), "method": request.method,
                                                    "path": request.path, "status": resp.status_code, "ms": ms}})
        return resp

    def err(status: int, code: str, message: str, details: Any = None):
        out = {"error": {"code": code, "message": message}}
        if details is not None:
            out["error"]["details"] = details
        return jsonify(out), status

    @app.errorhandler(ValidationError)
    def _validation(e: ValidationError):
        details = [{"field": ".".join(str(x) for x in d["loc"]), "message": d["msg"]} for d in e.errors()]
        return err(400, "validation_error", "invalid request", details)

    @app.errorhandler(PipelineNotReady)
    def _not_ready(e: PipelineNotReady):
        return err(503, "index_not_ready", str(e))

    @app.errorhandler(ValueError)
    def _value(e: ValueError):
        return err(400, "bad_request", str(e))

    @app.errorhandler(HTTPException)
    def _http(e: HTTPException):
        return err(e.code or 500, (e.name or "error").lower().replace(" ", "_"), e.description or e.name)

    @app.errorhandler(Exception)
    def _unhandled(e: Exception):
        log.exception("unhandled error", extra={"extra_fields": {"rid": g.get("rid")}})
        return err(500, "internal_error", "internal server error")

    # ------------------------------------------------------------------ routes
    def _health() -> dict[str, Any]:
        s = pipe.stats()
        return {"status": "ok" if s["ready"] else "degraded", "index_ready": s["ready"],
                "catalog_size": s["catalog_size"], "index": s, "gpu": gpu_info(settings.models.fp16),
                "load_seconds": pipe.meta.get("load_seconds")}

    @app.get("/api/v1/health")
    def health():
        """Service status, index readiness, catalog size and GPU telemetry.
        ---
        tags: [health]
        responses:
          200: {description: Service status}
        """
        return jsonify(_health())

    @app.get("/health/gpu")
    @app.get("/api/v1/health/gpu")
    def health_gpu():
        """CUDA device, VRAM allocated/reserved and active precision.
        ---
        tags: [health]
        responses:
          200: {description: GPU telemetry}
        """
        return jsonify(gpu_info(settings.models.fp16))

    @app.post("/api/v1/index/build")
    def index_build():
        """Build or rebuild all indexes from a JSONL dataset path or inline documents.
        ---
        tags: [index]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                dataset_path: {type: string, example: data/catalog.jsonl}
                documents: {type: array, items: {type: object}}
                index_type: {type: string, enum: [flat, hnsw]}
                engines: {type: array, items: {type: string, enum: [bm25, splade, dense]}}
        responses:
          200: {description: Build summary}
          400: {description: Invalid request}
        """
        req = body(BuildRequest) if request.data else BuildRequest()
        if req.documents:
            docs = [d.model_dump() for d in req.documents]
        else:
            path = _within_project(req.dataset_path) if req.dataset_path else settings.paths.abs("catalog")
            if not path.is_file():
                raise ValueError(f"catalog not found at {path}; run data/generate_catalog.py")
            docs = _read_jsonl(path)
        if req.index_type:
            settings.faiss.index_type = req.index_type
        summary = pipe.build(docs, engines=req.engines)
        return jsonify({"status": "built", **summary, "stats": pipe.stats()})

    @app.post("/api/v1/index/upsert")
    def index_upsert():
        """Add or replace products in the live sparse and dense indexes.
        ---
        tags: [index]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [documents]
              properties:
                documents:
                  type: array
                  items:
                    type: object
                    properties:
                      doc_id: {type: string}
                      sku: {type: string, example: NEW-9001-X}
                      title: {type: string}
                      brand: {type: string}
                      category: {type: string}
                      description: {type: string}
                      oem_codes: {type: array, items: {type: string}}
                persist: {type: boolean, default: true}
        responses:
          200: {description: Upsert summary}
        """
        req = body(UpsertRequest)
        return jsonify({"status": "upserted", **pipe.upsert([d.model_dump() for d in req.documents],
                                                           persist=req.persist)})

    @app.post("/api/v1/search")
    def search():
        """Hybrid search (sparse + dense fused with RRF).
        ---
        tags: [search]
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
                candidate_pool: {type: integer, default: 100}
                sparse_mode: {type: string, enum: [bm25, splade, both], default: bm25}
                rrf_k: {type: integer, default: 60}
                sparse_weight: {type: number}
                dense_weight: {type: number}
                auto_route: {type: boolean, default: true}
                use_reranker: {type: boolean, default: false}
        responses:
          200: {description: Ranked hits with explainability metadata and stage latencies}
          400: {description: Invalid request}
          503: {description: Index not ready}
        """
        r = body(SearchRequest)
        return jsonify(pipe.search(r.query, r.top_k, r.candidate_pool, r.sparse_mode, r.rrf_k,
                                   r.sparse_weight, r.dense_weight, r.auto_route, r.use_reranker))

    @app.post("/api/v1/search/compare")
    def compare():
        """Sparse-only vs dense-only vs hybrid RRF, side by side.
        ---
        tags: [search]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [query]
              properties:
                query: {type: string, example: Krova ultralight stove}
                top_k: {type: integer, default: 10}
                sparse_mode: {type: string, enum: [bm25, splade, both], default: bm25}
        responses:
          200: {description: Three ranked lists plus latency breakdown}
        """
        r = body(CompareRequest)
        return jsonify(pipe.compare(r.query, r.top_k, r.candidate_pool, r.sparse_mode, r.rrf_k,
                                    r.sparse_weight, r.dense_weight, r.auto_route))

    @app.post("/api/v1/evaluate")
    def evaluate():
        """Run the offline IR evaluation suite and return metrics by query slice.
        ---
        tags: [evaluation]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              properties:
                queries_path: {type: string}
                max_queries: {type: integer}
                use_reranker: {type: boolean, default: true}
                save: {type: boolean, default: true}
        responses:
          200: {description: Metrics per method and slice}
        """
        req = body(EvaluateRequest) if request.data else EvaluateRequest()
        if not pipe.ready:
            raise PipelineNotReady("index not built")
        path = _within_project(req.queries_path) if req.queries_path else settings.paths.abs("queries")
        if not path.is_file():
            raise ValueError(f"queries file not found at {path}")
        queries = load_queries(path)
        if req.max_queries:
            queries = queries[:req.max_queries]
        report = Evaluator(pipe).run(queries, with_rerank=req.use_reranker)
        if req.save:
            report["report_path"] = str(save_report(report, settings.paths.abs("metrics_dir")))
            report["plots"] = [str(p) for p in plot_report(report, settings.paths.abs("plots_dir"))]
        return jsonify(report)

    @app.get("/api/v1/flows")
    def flows_index():
        """List the end-to-end flows (A-E) and which HTTP method runs each.
        ---
        tags: [flows]
        responses:
          200: {description: Flow catalogue}
        """
        return jsonify({"flows": [{"name": n, "title": FLOW_TITLES[n], "description": FLOW_BLURBS[n],
                                   "method": "POST" if n == "live_ingestion" else "GET",
                                   "url": f"/api/v1/flows/{n}"} for n in FLOW_ORDER]
                        + [{"name": "all", "title": "All flows + overall scorecard", "method": "POST",
                            "url": "/api/v1/flows/all"}]})

    @app.route("/api/v1/flows/<name>", methods=["GET", "POST"])
    def flow_run(name: str):
        """Run one flow (or `all`) and return per-stage metrics, worked examples and the overall scorecard.
        Flow `live_ingestion` (and `all`) upserts demo documents on a snapshot and rolls the index back, so it needs POST.
        ---
        tags: [flows]
        parameters:
          - {in: path, name: name, required: true, type: string,
             enum: [data_generation, index_build, hybrid_search, evaluation, live_ingestion, all]}
          - {in: query, name: use_reranker, type: boolean, default: true}
        responses:
          200: {description: Flow report}
          400: {description: Unknown flow or wrong HTTP method}
          503: {description: Index not ready}
        """
        if name not in FLOW_ORDER + ["all"]:
            raise ValueError(f"unknown flow {name!r}; choose from {FLOW_ORDER + ['all']}")
        if request.method == "GET" and name in ("live_ingestion", "all"):
            raise ValueError(f"flow {name!r} modifies the live index (then rolls back); use POST")
        if not pipe.ready:
            raise PipelineNotReady("index not built")
        rerank = request.args.get("use_reranker", "true").lower() not in ("0", "false", "no")
        if name == "all":
            return jsonify(run_all_flows(pipe, use_reranker=rerank))
        return jsonify(run_flow(pipe, name, **({"use_reranker": rerank} if name == "hybrid_search" else {})))

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", "5000")),
                    threaded=True)
