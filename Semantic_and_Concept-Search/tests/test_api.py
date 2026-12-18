import pytest

from api.app import create_app


@pytest.fixture(scope="module")
def client(pipe):
    return create_app().test_client()


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    j = r.get_json()
    assert {"gpu", "faiss_index", "bge_model_path", "llm"} <= set(j)
    assert "online" in j["llm"]


def test_search_ok_all_modes(client):
    for mode in ("dense", "lexical", "hybrid"):
        r = client.post("/api/v1/search", json={"query": "footwear for muddy trails", "top_k": 3, "mode": mode})
        assert r.status_code == 200
        j = r.get_json()
        assert j["mode"] == mode and {"parse_ms", "encode_ms", "ann_search_ms", "total_ms"} <= set(j["latency"])


def test_search_with_parser_and_filters(client):
    r = client.post("/api/v1/search", json={"query": "rain shell under $200", "use_llm_parser": True,
                                            "filters": {"in_stock_only": True}, "ef_search": 128})
    j = r.get_json()
    assert r.status_code == 200 and j["parsed_filters"]["max_price"] == 200.0
    assert all(h["price"] <= 200 for h in j["hits"])


@pytest.mark.parametrize("body", [{}, {"query": ""}, {"query": "x", "top_k": 0}, {"query": "x", "mode": "bogus"}])
def test_search_validation(client, body):
    r = client.post("/api/v1/search", json=body)
    assert r.status_code == 400 and r.get_json()["error"] == "validation_error"


def test_enrich(client):
    r = client.post("/api/v1/enrich", json={"title": "Acme Mudgrip 3 Trail Running Shoes", "category": "Trail Running",
                                            "description": "Deep lugs and rock plate", "terrain": "soft ground", "use_llm": False})
    j = r.get_json()
    assert r.status_code == 200 and j["after"] != j["before"] and j["source"] == "fallback"
    assert client.post("/api/v1/enrich", json={}).status_code == 400


def test_evaluate_cached(client):
    r = client.get("/api/v1/evaluate")
    assert r.status_code == 200 and "BGE-large Dense" in r.get_json()["models"]


def test_artifacts(client):
    j = client.get("/api/v1/artifacts").get_json()
    assert set(j) == {"models", "plots", "feature_visualizations", "metrics", "logs"}
    assert j["models"] and j["plots"]


def test_logs_and_index_build_validation(client):
    assert client.get("/api/v1/logs?name=pipeline_execution.log&n=5").status_code == 200
    assert client.get("/api/v1/logs?name=../../etc/passwd").status_code == 400
    assert client.post("/api/v1/index/build", json={"use_llm": "nope"}).status_code == 400


def test_swagger(client):
    assert client.get("/apispec_1.json").status_code == 200
    assert client.get("/apidocs/").status_code == 200


def test_flow_report(client):
    j = client.get("/api/v1/flow").get_json()
    assert len(j["stages"]) == 7
    for k in ("1_data", "2_enrichment", "4_parse", "5_retrieval"):
        assert len(j["stages"][k]["examples"]) >= 2, k
    assert "BGE-large Dense" in j["stages"]["7_evaluation"]["metrics"]["current"]
