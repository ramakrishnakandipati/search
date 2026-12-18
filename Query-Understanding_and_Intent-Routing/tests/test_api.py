"""Flask endpoint and schema contract tests (heuristic backend; no GPU or checkpoint required)."""
from __future__ import annotations

import pytest

from api.app import create_app, set_router
from api.schemas import ParseResponse
from src.pipeline.backends import HeuristicBackend
from src.pipeline.qu_router import QURouter
from tests.conftest import offline_teacher


@pytest.fixture()
def client(router):
    app = create_app(router)
    app.testing = True
    yield app.test_client()
    set_router(None)


def test_health(client):
    r = client.get("/health")
    j = r.get_json()
    assert r.status_code == 200 and j["status"] == "ok"
    assert j["active_backend"] == "heuristic" and j["teacher"]["reachable"] is False
    assert "gpu" in j and j["teacher"]["model"] == "qwen3-vl-30b-a3b-instruct"


def test_parse_contract(client):
    r = client.post("/api/v1/parse", json={"query": "under $50 red dress for summer wedding", "use_llm_fallback": True})
    assert r.status_code == 200
    j = r.get_json()
    ParseResponse.model_validate(j)  # response schema contract
    assert j["hard_filters"]["category"] == "Dresses" and j["residual_semantic_query"] == "summer wedding dress"
    assert j["execution_path"] == "student_heuristic" and j["inference_time_ms"] >= 0


@pytest.mark.parametrize("payload", [{}, {"query": ""}, {"query": "   "}, {"query": "x", "bogus": 1}, {"query": "x", "confidence_threshold": 3}])
def test_parse_validation_errors(client, payload):
    r = client.post("/api/v1/parse", json=payload)
    assert r.status_code == 422
    assert r.get_json()["error"]["code"] == "validation_error"


def test_non_json_body(client):
    r = client.post("/api/v1/parse", data="nope", content_type="text/plain")
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "bad_request"


def test_batch_parse(client):
    qs = ["red dress under $50", "wireless headphones not sony", "trail running shoes", "gift for mom"]
    r = client.post("/api/v1/batch_parse", json={"queries": qs, "batch_size": 2, "use_llm_fallback": False})
    j = r.get_json()
    assert r.status_code == 200 and len(j["results"]) == 4 and j["summary"]["n"] == 4
    assert sum(j["summary"]["intent_distribution"].values()) == 4 and j["throughput_qps"] > 0
    assert all(x["matched_catalog_preview"] == [] for x in j["results"])  # preview omitted by default


def test_batch_validation(client):
    assert client.post("/api/v1/batch_parse", json={"queries": []}).status_code == 422
    assert client.post("/api/v1/batch_parse", json={"queries": ["  "]}).status_code == 422


def test_distill_offline_is_503(client):
    r = client.post("/api/v1/distill", json={"queries": ["red dress"]})
    assert r.status_code == 503 and r.get_json()["error"]["code"] == "teacher_unavailable"


def test_distill_online(online_teacher):
    app = create_app(QURouter(backend=HeuristicBackend(), teacher=online_teacher))
    r = app.test_client().post("/api/v1/distill", json={"queries": ["red dress"], "append_to_train": False})
    j = r.get_json()
    assert r.status_code == 200 and j["annotated"] == 1 and j["rows"][0]["tags"] == ["B-COLOR", "B-CATEGORY"]
    set_router(None)


def test_config_roundtrip(client):
    assert client.get("/api/v1/config").get_json()["confidence_threshold"] == 0.7
    assert client.post("/api/v1/config", json={"confidence_threshold": 0.85}).status_code == 200
    assert client.get("/api/v1/config").get_json()["confidence_threshold"] == 0.85
    assert client.post("/api/v1/config", json={"confidence_threshold": 0.1}).status_code == 422


def test_unknown_route_json_error(client):
    r = client.get("/nope")
    assert r.status_code == 404 and "error" in r.get_json()


def test_swagger_ui_and_spec(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec_1.json").get_json()
    assert "/api/v1/parse" in spec["paths"]
