import pytest

from api.app import create_app
from src.flows import FLOW_ORDER, run_all_flows, run_flow

QUERIES = [
    {"qid": "1", "query": "PRT-4092-B", "slice": "exact_sku", "relevant": {"a": 2}},
    {"qid": "2", "query": "XJ900REV2", "slice": "exact_sku", "relevant": {"c": 2}},
    {"qid": "3", "query": "Krova servo", "slice": "rare_brand", "relevant": {"c": 2}},
    {"qid": "4", "query": "Vexilon hydraulic seal kit", "slice": "rare_brand", "relevant": {"a": 2, "b": 2}},
    {"qid": "5", "query": "muddy trails shoes", "slice": "semantic_intent", "relevant": {"d": 2}},
    {"qid": "6", "query": "cook meals on hikes", "slice": "semantic_intent", "relevant": {"e": 2}},
]


def test_each_flow_has_stages_and_two_examples(pipeline):
    for name in ("data_generation", "index_build", "hybrid_search", "live_ingestion"):
        kw = {"queries": QUERIES} if name in ("data_generation", "hybrid_search") else {}
        f = run_flow(pipeline, name, **kw)
        assert f["stages"] and len(f["examples"]) >= 2, name
        assert all("metrics" in s for s in f["stages"])


def test_hybrid_search_trace_and_latency(pipeline):
    f = run_flow(pipeline, "hybrid_search", queries=QUERIES)
    ex = next(e for e in f["examples"] if e["query"] == "PRT-4092-B")
    assert "RRF #1" in ex["trace"] and [s["stage"] for s in ex["stages"]][0] == "route"
    assert ex["stages"][0]["metrics"]["route"] == "sku"
    assert {"sparse_ms", "dense_ms", "rrf_ms", "rerank_ms", "total_ms"} <= set(f["latency"])


def test_live_ingestion_is_rolled_back(pipeline):
    before = (pipeline.active_count(), len(pipeline.deleted), len(pipeline.bm25), len(pipeline.dense))
    meta = dict(pipeline.meta)
    f = run_flow(pipeline, "live_ingestion")
    assert f["summary"]["all_passed"], f["examples"]
    assert before == (pipeline.active_count(), len(pipeline.deleted), len(pipeline.bm25), len(pipeline.dense))
    assert pipeline.meta == meta
    assert all(e["rank_before"] == [None, None] for e in f["examples"][:2])
    assert f["examples"][2]["stale_hits"] == 0


def test_evaluation_flow_without_saved_report(pipeline):
    f = run_flow(pipeline, "evaluation", queries=QUERIES)
    assert f["ladder"] and "ndcg@10" in f["ladder"][0]
    assert f["summary"]["queries_mined"] == len(QUERIES)


def test_run_all_and_overall(pipeline):
    r = run_all_flows(pipeline, queries=QUERIES)
    assert list(r["flows"]) == FLOW_ORDER
    o = r["overall"]
    assert o["checks"] and "latency_ms" in o and "quality" in o and "ingest_ms" in o


def test_flow_api(pipeline, settings):
    app = create_app(pipeline=pipeline, settings=settings, log_dir=settings.paths.log_dir)
    c = app.test_client()
    assert len(c.get("/api/v1/flows").get_json()["flows"]) == 6
    j = c.get("/api/v1/flows/index_build").get_json()
    assert j["name"] == "index_build" and len(j["examples"]) >= 2
    assert c.get("/api/v1/flows/live_ingestion").status_code == 400      # mutating flow needs POST
    assert c.post("/api/v1/flows/live_ingestion").get_json()["summary"]["all_passed"]
    assert c.get("/api/v1/flows/nope").status_code == 400
    assert pipeline.active_count() == 6
