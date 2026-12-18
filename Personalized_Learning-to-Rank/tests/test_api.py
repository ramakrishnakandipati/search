import pytest

from src.utils.config import ROOT

pytestmark = pytest.mark.skipif(not (ROOT / "outputs" / "models" / "dcn_v2.pt").exists(),
                                reason="run scripts/run_e2e_pipeline.py first")


@pytest.fixture(scope="module")
def client():
    from src.api.app import create_app
    app = create_app()
    app.testing = True
    return app.test_client()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and "X-Inference-Time-Ms" in r.headers
    assert r.json["status"] == "ok" and "gpu" in r.json


def test_rank_ok_and_schema(client):
    r = client.post("/api/v1/rank", json={"query": "running shoes", "user_id": 3, "model_type": "xgb", "top_k": 7})
    assert r.status_code == 200
    j = r.json
    assert len(j["results"]) == 7 and "stage_latency_ms" in j and "popularity_baseline" in j
    assert {"price_to_user_aov", "session_similarity", "debiased_popularity"} <= set(j["results"][0]["explanations"])
    assert float(r.headers["X-Inference-Time-Ms"]) > 0
    assert j["funnel"]["retrieved"] >= j["funnel"]["ranked"] >= j["funnel"]["final"]


@pytest.mark.parametrize("mt", ["lgbm", "xgb", "dcn_v2", "ensemble"])
def test_all_models(client, mt):
    r = client.post("/api/v1/rank", json={"query": "wireless headphones", "user_id": 5, "model_type": mt,
                                          "session_clicked_item_ids": [10, 11], "diversity_lambda": 0.5, "top_k": 5})
    assert r.status_code == 200 and r.json["model_type"] == mt


def test_validation_errors(client):
    for bad in ({}, {"query": "", "user_id": 1}, {"query": "x", "user_id": -1}, {"query": "x", "user_id": 1, "model_type": "nope"},
                {"query": "x", "user_id": 1, "diversity_lambda": 3}, {"query": "x", "user_id": 1, "top_k": 0}):
        r = client.post("/api/v1/rank", json=bad)
        assert r.status_code == 400 and r.json["error"] == "validation_error"


def test_retrieve_and_compare(client):
    r = client.post("/api/v1/retrieve", json={"query": "sofa", "top_k": 50})
    assert r.status_code == 200 and r.json["count"] == 50 and {"bm25", "dense", "rrf"} <= set(r.json["candidates"][0])
    r = client.post("/api/v1/compare", json={"query": "sofa", "user_id": 2, "top_k": 5})
    assert r.status_code == 200 and set(r.json["models"]) == {"popularity", "lgbm", "xgb", "dcn_v2"}


def test_metrics_and_docs(client):
    r = client.get("/api/v1/metrics")
    assert r.status_code == 200 and "model_comparison" in r.json and "plots" in r.json
    assert client.get("/apidocs/").status_code == 200
