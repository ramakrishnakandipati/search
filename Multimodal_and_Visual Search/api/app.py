"""Flask REST API + Flasgger Swagger UI (/apidocs)."""
from __future__ import annotations
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from flasgger import Swagger
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from pydantic import ValidationError

from api.schemas import (ApiError, ComposedSearchRequest, ImageSearchRequest, TextSearchRequest, UpsertMetadata,
                         extract_payload)
from config.settings import get_settings
from src.utils.logger import get_logger


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def create_app(engine=None) -> Flask:
    s = get_settings()
    log = get_logger("api", "api.log")
    app = Flask(__name__)
    CORS(app)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
    app.config["SWAGGER"] = {"title": "Multimodal & Visual Search API", "uiversion": 3}
    Swagger(app, template={"info": {"title": "Multimodal & Visual Search API", "version": "1.0",
                                    "description": "Image / text / composed (image+text) product retrieval on GPU."}})
    state = {"engine": engine, "vlm_cache": (0.0, None)}

    def eng():
        if state["engine"] is None:
            from src.engine import SearchEngine
            state["engine"] = SearchEngine.load(with_openclip=False)
        return state["engine"]

    @app.errorhandler(ApiError)
    def _api_err(e): return jsonify(error=str(e)), e.status

    @app.errorhandler(ValidationError)
    def _val_err(e): return jsonify(error="validation failed", details=json.loads(e.json())), 422

    @app.errorhandler(413)
    def _big(e): return jsonify(error="payload too large (16MB max)"), 413

    @app.errorhandler(Exception)
    def _err(e):
        if hasattr(e, "code") and isinstance(e.code, int) and e.code < 500:
            return jsonify(error=getattr(e, "description", str(e))), e.code
        log.exception("unhandled error")
        return jsonify(error=f"{type(e).__name__}: {e}"), 500

    @app.before_request
    def _t(): request._t0 = time.perf_counter()

    @app.after_request
    def _log(resp):
        if request.path.startswith("/api") or request.path == "/health":
            log.info("%s %s -> %s %.0fms", request.method, request.path, resp.status_code,
                     (time.perf_counter() - getattr(request, "_t0", time.perf_counter())) * 1000)
        return resp

    def respond(res: dict, **extra):
        r = _clean(res)
        if str(request.args.get("include_vectors", "")).lower() in ("1", "true", "yes") and res.get("_vectors"):
            r["vectors"] = {k: np.asarray(v).tolist() for k, v in res["_vectors"].items() if v is not None}
        return jsonify(**r, **extra)

    # ------------------------------------------------------------------ routes
    @app.get("/health")
    def health():
        """Service health: CUDA/GPU, loaded encoders, FAISS index size, local VLM reachability.
        ---
        tags: [System]
        responses:
          200: {description: Health report}
        """
        e = state["engine"]
        cuda = torch.cuda.is_available()
        gpu = None
        if cuda:
            free, total = torch.cuda.mem_get_info()
            gpu = dict(name=torch.cuda.get_device_name(0), vram_total_gb=round(total / 2**30, 2),
                       vram_used_gb=round((total - free) / 2**30, 2),
                       torch_allocated_gb=round(torch.cuda.memory_allocated() / 2**30, 3))
        t, cached = state["vlm_cache"]
        if cached is None or time.time() - t > 15:
            from src.models.qwen_vl_reasoner import QwenVLReasoner
            r = e.reasoner if e else QwenVLReasoner()
            cached = r.probe(force=True); state["vlm_cache"] = (time.time(), cached)
        return jsonify(status="ok", cuda_available=cuda, gpu=gpu, amp_dtype=str(s.amp_dtype),
                       engine_loaded=e is not None,
                       encoders=[x for x in ([e.siglip.name] if e else []) + ([e.bench.enc.name] if e and e.bench else [])],
                       combiner_loaded=bool(e and e.combiner is not None),
                       faiss=dict(backend=e.store.backend if e else None, index_count=e.store.ntotal if e else 0),
                       local_vlm=cached)

    @app.post("/api/v1/search/image")
    def search_image():
        """Image-to-image visual search.
        ---
        tags: [Search]
        consumes: [multipart/form-data, application/json]
        parameters:
          - {name: image, in: formData, type: file, description: Query image (or send image_base64)}
          - {name: image_base64, in: formData, type: string}
          - {name: category, in: formData, type: string}
          - {name: color, in: formData, type: string}
          - {name: max_price, in: formData, type: number}
          - {name: in_stock_only, in: formData, type: boolean}
          - {name: top_k, in: formData, type: integer, default: 10}
        responses:
          200: {description: Ranked SKUs with similarity and latency}
          400: {description: Bad request}
        """
        p, img = extract_payload(request)
        r = ImageSearchRequest(**p)
        return respond(eng().search_image(img, r.engine_filters(), r.top_k, r.model))

    @app.post("/api/v1/search/text")
    def search_text():
        """Cross-modal text-to-image search.
        ---
        tags: [Search]
        consumes: [application/json]
        parameters:
          - in: body
            name: body
            schema:
              type: object
              required: [query]
              properties:
                query: {type: string, example: "a navy blue velvet three-seater sofa"}
                category: {type: string}
                color: {type: string}
                max_price: {type: number}
                in_stock_only: {type: boolean}
                top_k: {type: integer, default: 10}
        responses:
          200: {description: Ranked SKUs}
        """
        p, _ = extract_payload(request, image_required=False)
        r = TextSearchRequest(**p)
        return respond(eng().search_text(r.query, r.engine_filters(), r.top_k, r.model))

    @app.post("/api/v1/search/composed")
    def search_composed():
        """Composed image retrieval: reference image + text modifier.
        ---
        tags: [Search]
        consumes: [multipart/form-data, application/json]
        parameters:
          - {name: image, in: formData, type: file}
          - {name: image_base64, in: formData, type: string}
          - {name: modifier_text, in: formData, type: string, required: true, default: "in navy blue"}
          - {name: fusion_mode, in: formData, type: string, enum: [vlm_guided, combiner_mlp, vector_arithmetic], default: vlm_guided}
          - {name: category, in: formData, type: string}
          - {name: color, in: formData, type: string}
          - {name: max_price, in: formData, type: number}
          - {name: in_stock_only, in: formData, type: boolean}
          - {name: top_k, in: formData, type: integer, default: 10}
        responses:
          200: {description: Ranked products + VLM analysis + applied filters + stage latencies}
        """
        p, img = extract_payload(request)
        r = ComposedSearchRequest(**p)
        try:
            res = eng().search_composed(img, r.modifier_text, r.fusion_mode, r.engine_filters(), r.top_k)
        except RuntimeError as e:
            raise ApiError(str(e), 409)
        return respond(res)

    @app.post("/api/v1/index/upsert")
    def upsert():
        """Cold-start ingestion: embed a new product image on GPU and append to the live FAISS index.
        ---
        tags: [Index]
        consumes: [multipart/form-data, application/json]
        parameters:
          - {name: image, in: formData, type: file}
          - {name: image_base64, in: formData, type: string}
          - name: metadata
            in: formData
            type: string
            description: JSON string with category,color,material,price,title,in_stock,...
            default: '{"category":"sofas","color":"navy blue","material":"fabric","price":499,"title":"New Navy Sofa"}'
        responses:
          200: {description: New SKU id and index size}
        """
        p, img = extract_payload(request)
        md = UpsertMetadata(**p)
        return respond(eng().upsert(img, md.model_dump(exclude_none=True)))

    @app.get("/api/v1/metrics")
    def metrics():
        """Evaluation metrics and plot paths from outputs/.
        ---
        tags: [System]
        responses:
          200: {description: evaluation_summary.json + plots list}
        """
        mp = s.metrics_dir / "evaluation_summary.json"
        if not mp.exists():
            raise ApiError("no metrics yet – run `python run_pipeline.py`", 404)
        plots = sorted(x.name for x in s.plots_dir.glob("*.png"))
        return jsonify(summary=json.loads(mp.read_text()), plots=[dict(name=n, path=f"outputs/plots/{n}", url=f"/api/v1/plots/{n}") for n in plots],
                       comparison_csv="outputs/metrics/model_comparison.csv")

    @app.get("/api/v1/flows")
    def flows():
        """End-to-end flows report: per-stage metrics, worked examples and overall scorecard (outputs/metrics/flows_report.json).
        ---
        tags: [System]
        responses:
          200: {description: flows report}
          404: {description: not generated yet (python -m src.flows)}
        """
        fp = s.metrics_dir / "flows_report.json"
        if not fp.exists():
            raise ApiError("no flows report yet - run `python -m src.flows`", 404)
        return jsonify(json.loads(fp.read_text(encoding="utf-8")))

    @app.get("/api/v1/plots/<path:name>")
    def plot(name):
        """Serve a plot PNG.
        ---
        tags: [System]
        parameters: [{name: name, in: path, type: string, required: true}]
        responses: {200: {description: PNG}}
        """
        return send_from_directory(s.plots_dir, name)

    @app.get("/api/v1/images/<path:name>")
    def image(name):
        """Serve a catalog product image.
        ---
        tags: [System]
        parameters: [{name: name, in: path, type: string, required: true}]
        responses: {200: {description: PNG}}
        """
        return send_from_directory(s.images_dir, name)

    return app


if __name__ == "__main__":
    st = get_settings()
    create_app().run(host="127.0.0.1", port=st.api_port, debug=False, threaded=False)
