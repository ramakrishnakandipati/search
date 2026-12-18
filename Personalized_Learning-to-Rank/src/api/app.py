"""Flask REST API for the personalized LTR funnel (Swagger UI at /apidocs)."""
from __future__ import annotations

import json
import os
import time
from typing import Any

import numpy as np
from flasgger import Swagger
from flask import Flask, g, jsonify, request
from flask_cors import CORS

from ..engine import Engine
from ..utils.config import load_config, path
from ..utils.gpu_utils import gpu_info
from ..utils.logger import get_logger
from .schemas import ValidationError, parse_rank, parse_retrieve

log = get_logger("api", "api.log")

SWAGGER_TEMPLATE = {
    "info": {"title": "Personalized LTR Search API", "version": "1.0",
             "description": "4-stage funnel: hybrid retrieval -> feature crossing -> LTR scoring -> guardrails/MMR."},
}


def _clean(o: Any) -> Any:
    """Make numpy scalars JSON-safe."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def create_app(engine: Engine | None = None, cfg: dict[str, Any] | None = None) -> Flask:
    """Application factory. The engine is loaded lazily on first use unless provided."""
    app = Flask(__name__)
    app.json.sort_keys = False
    CORS(app)
    Swagger(app, template=SWAGGER_TEMPLATE)
    cfg = cfg or load_config()
    state: dict[str, Engine | None] = {"engine": engine}

    def eng() -> Engine:
        if state["engine"] is None:
            state["engine"] = Engine(cfg)
        return state["engine"]  # type: ignore[return-value]

    @app.before_request
    def _start() -> None:
        g.t0 = time.perf_counter()

    @app.after_request
    def _timing(resp):
        ms = (time.perf_counter() - g.get("t0", time.perf_counter())) * 1000
        resp.headers["X-Inference-Time-Ms"] = f"{ms:.2f}"
        if not request.path.startswith(("/apidocs", "/flasgger", "/apispec", "/static")):
            log.info(f"{request.method} {request.path} -> {resp.status_code} in {ms:.1f} ms")
        return resp

    @app.errorhandler(ValidationError)
    def _bad(e: ValidationError):
        return jsonify({"error": "validation_error", "details": e.errors}), 400

    @app.errorhandler(404)
    def _nf(_):
        return jsonify({"error": "not_found"}), 404

    @app.errorhandler(Exception)
    def _err(e: Exception):
        from werkzeug.exceptions import HTTPException
        if isinstance(e, HTTPException):
            return jsonify({"error": e.name.lower().replace(" ", "_"), "details": e.description}), e.code
        log.exception("unhandled error")
        return jsonify({"error": "internal_error", "details": str(e)}), 500

    @app.get("/health")
    def health():
        """Service health: GPU, loaded models, index size, memory.
        ---
        tags: [System]
        responses:
          200: {description: Health status}
        """
        info = gpu_info()
        try:
            import psutil
            mem = {"process_rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / 1024**2, 1),
                   "system_used_pct": psutil.virtual_memory().percent}
        except Exception:
            mem = {}
        loaded = state["engine"] is not None
        body: dict[str, Any] = {"status": "ok", "gpu": info, "memory": mem, "engine_loaded": loaded,
                                "models_expected": ["lgbm", "xgb", "dcn_v2", "ensemble"]}
        if loaded:
            e = state["engine"]
            body.update(models_loaded=e.loaded_models, index_size=int(len(e.items)), n_users=int(len(e.users)),
                        lightgbm_device=e.lgbm.device, xgboost_device=e.xgb.device, dcn_device=str(e.dcn.device),
                        embedding_model=e.encoder.name)
        else:
            body.update(models_loaded=[], index_size=0, note="engine loads on first request")
        return jsonify(_clean(body))

    @app.post("/api/v1/retrieve")
    def retrieve():
        """Stage 1 only: hybrid BM25 + dense + RRF candidates.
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
                query: {type: string, example: "lightweight sneakers"}
                user_id: {type: integer, example: 12}
                top_k: {type: integer, example: 500}
                session_clicked_item_ids: {type: array, items: {type: integer}}
        responses:
          200: {description: Candidate pool with BM25, dense and RRF scores}
          400: {description: Validation error}
        """
        e = eng()
        r = parse_retrieve(request.get_json(silent=True), len(e.users), len(e.items))
        c = e.retriever.retrieve(r.query, r.session_clicked_item_ids, r.top_k)
        cands = []
        for j, i in enumerate(c["item_idx"]):
            card = e.item_card(i)
            card.update(bm25=float(c["bm25"][j]), dense=float(c["dense"][j]), rrf=float(c["rrf"][j]),
                        bm25_rank=int(c["bm25_rank"][j]), dense_rank=int(c["dense_rank"][j]), from_session_quota=bool(c["from_session"][j]))
            cands.append(card)
        return jsonify(_clean({"query": r.query, "count": len(cands), "latency_ms": round(c["latency_ms"], 2),
                               "from_session_quota": int(c["from_session"].sum()), "candidates": cands}))

    @app.post("/api/v1/rank")
    def rank():
        """Full 4-stage funnel.
        ---
        tags: [Search]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [query, user_id]
              properties:
                query: {type: string, example: "running shoes"}
                user_id: {type: integer, example: 7}
                session_clicked_item_ids: {type: array, items: {type: integer}}
                model_type: {type: string, enum: [lgbm, xgb, dcn_v2, ensemble], example: dcn_v2}
                diversity_lambda: {type: number, example: 0.3}
                top_k: {type: integer, example: 20}
        responses:
          200: {description: Ranked items, stage latencies, feature explanations, popularity-baseline comparison}
          400: {description: Validation error}
        """
        e = eng()
        r = parse_rank(request.get_json(silent=True), len(e.users), len(e.items))
        out = e.rank(r.query, r.user_id, r.session_clicked_item_ids, r.model_type, r.diversity_lambda, r.top_k)
        out.pop("_internal")
        return jsonify(_clean(out))

    @app.post("/api/v1/compare")
    def compare():
        """Side-by-side rankings: Popularity Baseline, LightGBM, XGBoost, DCN-v2.
        ---
        tags: [Search]
        parameters:
          - in: body
            name: body
            required: true
            schema:
              type: object
              required: [query, user_id]
              properties:
                query: {type: string, example: "wireless headphones"}
                user_id: {type: integer, example: 3}
                session_clicked_item_ids: {type: array, items: {type: integer}}
                diversity_lambda: {type: number, example: 0.3}
                top_k: {type: integer, example: 10}
        responses:
          200: {description: Per-model ranked lists}
          400: {description: Validation error}
        """
        e = eng()
        r = parse_rank(request.get_json(silent=True), len(e.users), len(e.items))
        return jsonify(_clean(e.compare(r.query, r.user_id, r.session_clicked_item_ids, r.top_k, r.diversity_lambda)))

    @app.get("/api/v1/metrics")
    def metrics():
        """Latest offline evaluation metrics and plot paths.
        ---
        tags: [System]
        responses:
          200: {description: Contents of outputs/metrics plus plot file paths}
          404: {description: Pipeline has not been run}
        """
        mdir = path(cfg, "metrics")
        if not (mdir / "model_comparison.json").exists():
            return jsonify({"error": "metrics_not_found", "details": "run scripts/run_e2e_pipeline.py first"}), 404
        out: dict[str, Any] = {}
        for name in ("model_comparison", "latency_benchmarks", "position_ablation", "feature_importance", "dcn_history"):
            p = mdir / f"{name}.json"
            if p.exists():
                out[name] = json.loads(p.read_text())
        pdir = path(cfg, "plots")
        out["plots"] = {p.name: str(p) for p in sorted(pdir.glob("*.png"))}
        return jsonify(out)

    @app.get("/api/v1/users")
    def users():
        """List sample users, optionally filtered by segment (helper for UIs).
        ---
        tags: [System]
        parameters:
          - {in: query, name: segment, type: string}
          - {in: query, name: limit, type: integer}
        responses:
          200: {description: Users}
        """
        e = eng()
        df = e.users
        seg = request.args.get("segment")
        if seg:
            df = df[df["segment"] == seg]
        limit = min(int(request.args.get("limit", 20)), 200)
        return jsonify(_clean([e.user_profile(u) for u in df["user_id"].head(limit)]))

    @app.get("/api/v1/items")
    def items():
        """Search catalog items by title substring (helper for session click building).
        ---
        tags: [System]
        parameters:
          - {in: query, name: q, type: string}
          - {in: query, name: limit, type: integer}
        responses:
          200: {description: Items}
        """
        e = eng()
        q = (request.args.get("q") or "").lower()
        df = e.items[e.items["title"].str.contains(q, case=False, regex=False)] if q else e.items
        limit = min(int(request.args.get("limit", 20)), 200)
        return jsonify(_clean([e.item_card(i) for i in df["item_idx"].head(limit)]))

    return app


def main() -> None:
    cfg = load_config()
    app = create_app(cfg=cfg)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)


if __name__ == "__main__":
    main()
