import pytest

from api.app import create_app
from tests.conftest import SubPipeline, FakeDense, FakeSplade, FakeReranker


@pytest.fixture()
def client(pipeline, settings):
    app = create_app(pipeline=pipeline, settings=settings, log_dir=settings.paths.log_dir)
    app.testing = True
    return app.test_client()


def post(client, url, **payload):
    return client.post(url, json=payload)


def test_health(client):
    r = client.get("/api/v1/health")
    j = r.get_json()
    assert r.status_code == 200 and j["index_ready"] and j["catalog_size"] == 6
    assert "cuda_available" in j["gpu"]


def test_health_gpu(client):
    j = client.get("/health/gpu").get_json()
    assert {"cuda_available", "device_name", "precision", "vram_allocated_mb", "vram_reserved_mb"} <= set(j)


def test_search_sku_routes_to_sparse(client):
    j = post(client, "/api/v1/search", query="PRT-4092-B", top_k=3).get_json()
    assert j["routing"]["route"] == "sku" and j["routing"]["sparse_weight"] == 2.0
    assert j["hits"][0]["sku"] == "PRT-4092-B"
    h = j["hits"][0]
    for key in ("rrf_score", "sparse_score", "sparse_rank", "dense_score", "dense_rank", "matched_tokens", "badge"):
        assert key in h
    assert {"sparse_ms", "dense_ms", "rrf_ms", "rerank_ms", "total_ms"} <= set(j["timings"])


def test_search_modes_and_rerank(client):
    for mode in ("bm25", "splade", "both"):
        assert post(client, "/api/v1/search", query="Krova servo", sparse_mode=mode).status_code == 200
    j = post(client, "/api/v1/search", query="Krova servo motor", use_reranker=True).get_json()
    assert j["reranked"] and j["hits"][0]["rerank_score"] is not None


def test_manual_weights_override(client):
    j = post(client, "/api/v1/search", query="PRT-4092-B", sparse_weight=0.1, dense_weight=3).get_json()
    assert j["routing"]["route"] == "manual"


def test_validation_errors(client):
    assert post(client, "/api/v1/search", query="   ").status_code == 400
    assert post(client, "/api/v1/search").status_code == 400
    r = post(client, "/api/v1/search", query="x", top_k=0)
    assert r.status_code == 400 and r.get_json()["error"]["code"] == "validation_error"
    assert post(client, "/api/v1/search", query="x", sparse_mode="nope").status_code == 400
    assert client.post("/api/v1/search", data="not json").status_code == 400


def test_error_handlers_are_json(client):
    r = client.get("/nope")
    assert r.status_code == 404 and r.get_json()["error"]["code"] == "not_found"
    assert client.get("/api/v1/search").status_code == 405


def test_zero_sparse_match_falls_back_to_dense(client):
    j = post(client, "/api/v1/search", query="qqqzzz", top_k=3).get_json()
    assert j["hits"] and all(h["sparse_rank"] is None for h in j["hits"])


def test_compare(client):
    j = post(client, "/api/v1/search/compare", query="muddy trails", top_k=3).get_json()
    assert set(j) >= {"sparse_only", "dense_only", "hybrid", "timings"}
    assert all("rescued" in h for h in j["hybrid"])


def test_upsert_then_search_immediately(client):
    r = post(client, "/api/v1/index/upsert", documents=[
        {"sku": "ZZ-7777-Q", "title": "Tavrix Widget ZZ-7777-Q", "brand": "Tavrix", "description": "brand new item"}])
    assert r.status_code == 200 and r.get_json()["catalog_size"] == 7
    j = post(client, "/api/v1/search", query="ZZ-7777-Q", top_k=1).get_json()
    assert j["hits"][0]["sku"] == "ZZ-7777-Q"
    # replacing a doc id tombstones the old version
    post(client, "/api/v1/index/upsert", documents=[{"doc_id": "a", "sku": "PRT-4092-B2", "title": "changed"}])
    j = post(client, "/api/v1/search", query="PRT-4092-B", top_k=10).get_json()
    assert all(h["title"] != "Vexilon Hydraulic Seal Kit PRT-4092-B" for h in j["hits"])
    assert client.get("/api/v1/health").get_json()["catalog_size"] == 7


def test_upsert_validation(client):
    assert post(client, "/api/v1/index/upsert", documents=[]).status_code == 400
    assert post(client, "/api/v1/index/upsert", documents=[{}]).status_code == 400


def test_build_from_payload_and_single_doc_catalog(client):
    r = post(client, "/api/v1/index/build", documents=[{"doc_id": "only", "sku": "ONE-1", "title": "Only item"}])
    assert r.status_code == 200
    j = post(client, "/api/v1/search", query="item", top_k=5).get_json()
    assert len(j["hits"]) == 1


def test_build_rejects_path_outside_project(client):
    assert post(client, "/api/v1/index/build", dataset_path="C:/Windows/win.ini").status_code == 400


def test_search_before_build_is_503(settings):
    p = SubPipeline(settings, dense=FakeDense(), splade=FakeSplade(), reranker=FakeReranker())
    app = create_app(pipeline=p, settings=settings, log_dir=settings.paths.log_dir)
    r = app.test_client().post("/api/v1/search", json={"query": "x"})
    assert r.status_code == 503


def test_evaluate(client, tmp_path):
    import json
    from api import app as appmod  # noqa: F401
    qpath = tmp_path / "q.jsonl"
    qpath.write_text(json.dumps({"qid": "1", "query": "PRT-4092-B", "slice": "exact_sku", "relevant": {"a": 2}}) + "\n")
    # path must live in project; copy under project data dir
    from src.config import ROOT
    dst = ROOT / "tests" / "_tmp_queries.jsonl"
    dst.write_text(qpath.read_text())
    try:
        j = post(client, "/api/v1/evaluate", queries_path="tests/_tmp_queries.jsonl", use_reranker=False,
                 save=False).get_json()
    finally:
        dst.unlink()
    assert j["metrics"]["hybrid_bm25"]["exact_sku"]["recall@5"] == 1.0
