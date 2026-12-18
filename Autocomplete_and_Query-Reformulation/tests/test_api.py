import pytest

from src.api.app import create_app


@pytest.fixture(scope="module")
def client(tiny):
    return create_app(tiny["svc"]).test_client()


def test_health(client):
    r = client.get("/health")
    j = r.get_json()
    assert r.status_code == 200 and j["status"] == "ok" and "cuda_available" in j["gpu"]
    assert j["artifacts"]["faiss_vectors"] > 0 and j["local_llm"]["online"] is False
    assert "X-Latency-Ms" in r.headers and r.headers["X-Request-ID"]


def test_request_id_echo(client):
    assert client.get("/health", headers={"X-Request-ID": "abc123"}).headers["X-Request-ID"] == "abc123"


def test_autocomplete(client):
    r = client.get("/api/v1/autocomplete?q=wirel&k=5&fuzzy=true")
    j = r.get_json()
    assert r.status_code == 200 and 0 < len(j["suggestions"]) <= 5
    s = j["suggestions"][0]
    assert {"suggestion", "score", "ctr", "cvr", "catalog_hit_count"} <= set(s)
    assert float(r.headers["X-Latency-Ms"]) < 20


def test_autocomplete_validation(client):
    assert client.get("/api/v1/autocomplete?q=a&k=0").status_code == 400
    assert client.get("/api/v1/autocomplete?q=a&k=999").status_code == 400


def test_search_zero_result_rescue(client):
    r = client.post("/api/v1/search", json={"query": "size 11.5 neon yellow waterproof running shoes under $40"})
    j = r.get_json()
    assert r.status_code == 200 and j["zero_result_triggered"] and j["winning_stage"] in ("trie", "t5", "faiss", "llm")
    assert j["results"] and j["rewritten_query"] and j["semantic_similarity"] >= 0.7 and j["trace"]
    assert {"original_query", "zero_result_triggered", "winning_stage", "rewritten_query", "confidence", "semantic_similarity", "results", "trace"} <= set(j)


def test_search_no_rewrite_when_hits(client):
    j = client.post("/api/v1/search", json={"query": "running shoes"}).get_json()
    assert not j["zero_result_triggered"] and j["winning_stage"] == "none" and j["results"]


def test_search_validation(client):
    assert client.post("/api/v1/search", json={}).status_code == 400
    assert client.post("/api/v1/search", json={"query": ""}).status_code == 400


@pytest.mark.parametrize("mode", ["cascade", "trie", "t5", "faiss", "llm"])
def test_reformulate_modes(client, mode):
    r = client.post("/api/v1/reformulate", json={"query": "runnign shos", "mode": mode, "force_llm": True})
    j = r.get_json()
    assert r.status_code == 200 and j["trace"]
    if mode != "cascade":
        assert [t["stage"] for t in j["trace"]] == [mode]


def test_reformulate_bad_mode(client):
    assert client.post("/api/v1/reformulate", json={"query": "x", "mode": "bogus"}).status_code == 400


def test_metrics_and_counters(client):
    client.get("/health")
    j = client.get("/api/v1/metrics").get_json()
    assert j["live"]["counters"]["total"] >= 1 and "offline_evaluation" in j


def test_swagger_docs(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec_1.json").get_json()
    assert "/api/v1/search" in spec["paths"] and "/api/v1/autocomplete" in spec["paths"]
    assert client.get("/nope").status_code == 404
