"""Production Flask REST API with Swagger UI at /apidocs."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from flasgger import Swagger
from flask import Flask, g, jsonify, request
from flask_cors import CORS
from pydantic import BaseModel, Field, ValidationError

from src.config import out_path
from src.utils.gpu_utils import cuda_info
from src.utils.logger import get_logger

log = get_logger("api", "api.log")


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    min_hits: int = Field(default=1, ge=1, le=1000)
    limit: int = Field(default=10, ge=1, le=100)
    force_llm: bool = False


class ReformulateRequest(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    mode: str = Field(default="cascade", pattern="^(cascade|trie|t5|faiss|llm)$")
    force_llm: bool = False
    min_hits: int = Field(default=1, ge=1, le=1000)


class AutocompleteParams(BaseModel):
    q: str = Field(default="", max_length=200)
    k: int = Field(default=8, ge=1, le=50)
    fuzzy: bool = True


def create_app(services=None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    app.config["SWAGGER"] = {"title": "Autocomplete & Query Reformulation API", "uiversion": 3}
    Swagger(app, template={"info": {"title": "Autocomplete & Query Reformulation API", "version": "1.0",
                                    "description": "Two-tier typeahead (CTR trie) and zero-result reformulation cascade (trie → T5 → FAISS → Qwen3-VL)."}})
    state = {"svc": services, "lock": threading.Lock()}
    counters, lat = Counter(), []

    def svc():
        if state["svc"] is None:
            with state["lock"]:
                if state["svc"] is None:
                    from src.services import load_services
                    state["svc"] = load_services()
        return state["svc"]

    @app.before_request
    def _start():
        g.t0 = time.perf_counter()
        g.rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]

    @app.after_request
    def _end(resp):
        ms = (time.perf_counter() - g.t0) * 1000
        resp.headers["X-Latency-Ms"] = f"{ms:.3f}"
        resp.headers["X-Request-ID"] = g.rid
        if request.path.startswith("/api/") or request.path == "/health":
            counters[f"{request.method} {request.path}"] += 1
            counters["total"] += 1
            counters[f"status_{resp.status_code}"] += 1
            lat.append(ms)
            del lat[:-5000]
            log.info(f"{request.method} {request.path} {resp.status_code} {ms:.2f}ms", extra={"extra_fields": {"request_id": g.rid}})
        return resp

    @app.errorhandler(ValidationError)
    def _val(e):
        return jsonify({"error": "validation_error", "details": json.loads(e.json()), "request_id": g.rid}), 400

    @app.errorhandler(404)
    def _404(e):
        return jsonify({"error": "not_found", "request_id": g.rid}), 404

    @app.errorhandler(Exception)
    def _500(e):
        log.exception("unhandled")
        return jsonify({"error": "internal_error", "message": str(e), "request_id": g.rid}), 500

    @app.get("/health")
    def health():
        """Service health: GPU, loaded artifacts, local LLM connectivity.
        ---
        tags: [system]
        responses:
          200: {description: health report}
        """
        s = svc()
        llm_h = s.llm.health(force=True)
        return jsonify({"status": "ok", "gpu": cuda_info(), "artifacts": {
            "catalog_items": len(s.idx.items), "trie_queries": len(s.trie.records), "trie_suppressed": len(s.trie.suppressed),
            "faiss_vectors": int(s.matcher.index.ntotal), "faiss_gpu": s.matcher.faiss_gpu, "t5_loaded": s.t5 is not None and s.t5.model is not None,
            "llm_cache_entries": len(s.llm.cache)},
            "local_llm": llm_h, "llm_fallback": "rule-based" if not llm_h["online"] else "not needed"})

    @app.get("/api/v1/autocomplete")
    def autocomplete():
        """CTR-weighted typeahead with fuzzy typo-prefix fallback.
        ---
        tags: [autocomplete]
        parameters:
          - {name: q, in: query, type: string, required: true, description: prefix typed so far}
          - {name: k, in: query, type: integer, default: 8}
          - {name: fuzzy, in: query, type: boolean, default: true}
        responses:
          200: {description: ranked suggestions with scores and CTR/CVR metadata}
          400: {description: validation error}
        """
        p = AutocompleteParams(q=request.args.get("q", ""), k=request.args.get("k", 8),
                               fuzzy=request.args.get("fuzzy", "true").lower() in ("1", "true", "yes"))
        res, ms = svc().engine.autocomplete(p.q, p.k, p.fuzzy)
        return jsonify({"prefix": p.q, "k": p.k, "fuzzy": p.fuzzy, "suggestions": res, "engine_ms": round(ms, 4)})

    @app.post("/api/v1/search")
    def search():
        """Search; on zero/low results, automatically run the reformulation cascade.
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
                query: {type: string, example: "mens size 11.5 waterproof neon yellow goretex trail running shoes under $40"}
                min_hits: {type: integer, default: 1}
                limit: {type: integer, default: 10}
                force_llm: {type: boolean, default: false}
        responses:
          200: {description: results plus reformulation trace}
        """
        b = SearchRequest(**(request.get_json(silent=True) or {}))
        s = svc()
        hits = s.idx.count_hits(b.query)
        out = {"original_query": b.query, "original_hit_count": hits, "zero_result_triggered": hits < b.min_hits, "winning_stage": "none",
               "rewritten_query": b.query, "confidence": 1.0, "semantic_similarity": 1.0, "trace": []}
        eff = b.query
        if hits < b.min_hits:
            r = s.engine.reformulate(b.query, "cascade", b.force_llm, b.min_hits)
            out.update({k: r[k] for k in ("winning_stage", "rewritten_query", "confidence", "semantic_similarity", "trace")})
            eff = r["rewritten_query"] or b.query
            out["reformulation_latency_ms"] = r["total_latency_ms"]
        out["results"] = s.idx.search(eff, b.limit) if out["winning_stage"] != "unresolved" else []
        out["total_hits"] = s.idx.count_hits(eff) if out["winning_stage"] != "unresolved" else 0
        return jsonify(out)

    @app.post("/api/v1/reformulate")
    def reformulate():
        """Standalone reformulation (single stage or full cascade).
        ---
        tags: [reformulation]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [query]
              properties:
                query: {type: string, example: "bow flex dumb bells"}
                mode: {type: string, enum: [cascade, trie, t5, faiss, llm], default: cascade}
                force_llm: {type: boolean, default: false}
                min_hits: {type: integer, default: 1}
        responses:
          200: {description: reformulation result with per-stage trace}
        """
        b = ReformulateRequest(**(request.get_json(silent=True) or {}))
        return jsonify(svc().engine.reformulate(b.query, b.mode, b.force_llm, b.min_hits))

    @app.get("/api/v1/metrics")
    def metrics():
        """Latest offline evaluation metrics and live request counters.
        ---
        tags: [system]
        responses:
          200: {description: metrics}
        """
        f = out_path("metrics", "evaluation_report.json")
        rep = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
        arr = sorted(lat)
        live = {"counters": dict(counters), "latency_ms": {"n": len(arr), "p50": arr[len(arr) // 2] if arr else None,
                                                            "p95": arr[int(len(arr) * .95)] if arr else None}}
        return jsonify({"offline_evaluation": rep, "live": live})

    return app


if __name__ == "__main__":
    port = int(os.environ.get("API_PORT", 5055))
    create_app().run(host=os.environ.get("API_HOST", "127.0.0.1"), port=port, threaded=True)
