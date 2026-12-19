import pytest
from api.app import create_app


@pytest.fixture()
def client(engine):
    return create_app(engine=engine, llm=engine.llm).test_client()


def test_health(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok" and j["documents"] == 150 and "cuda" in j["gpu"] and j["llm"]["reachable"] is False


def test_search(client):
    r = client.post("/api/v1/search", json={"query": "quiet mechanical keyboard for macbook pro under 180", "final_top_k": 3, "filters": {"in_stock": True, "max_price": 180.0, "category": None}})
    j = r.get_json(); assert r.status_code == 200 and len(j["results"]) <= 3 and "total_ms" in j["latency_ms"]


@pytest.mark.parametrize("payload", [{}, {"query": ""}, {"query": "x", "final_top_k": 0}, {"query": "x", "use_onnx": "yes"}, {"query": "x", "filters": []}])
def test_search_validation(client, payload):
    assert client.post("/api/v1/search", json=payload).status_code == 400


def test_compare(client):
    j = client.post("/api/v1/compare", json={"query": "wireless gaming mouse", "final_top_k": 5}).get_json()
    assert len(j["strategies"]) == 4 and "overlap" in j and "rank_shifts" in j


def test_evaluate(client):
    r = client.post("/api/v1/evaluate", json={"num_queries": 8})
    j = r.get_json(); assert r.status_code == 200 and "hybrid_ce" in j["overall"]
    assert "stage_recall_ndcg_comparison.png" in j["plots"]


def test_judge_offline(client):
    j = client.post("/api/v1/llm/judge", json={"query": "wireless gaming mouse", "top_k": 3}).get_json()
    assert len(j["grades"]) == 3 and j["source"] == "mock_heuristic"


def test_swagger_and_404(client):
    assert client.get("/apidocs/").status_code == 200
    assert client.get("/nope").status_code == 404
