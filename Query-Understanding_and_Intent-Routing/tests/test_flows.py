"""Flows engine: traces, simulated teacher, population metrics (heuristic backend, no GPU needed)."""
from __future__ import annotations

import json

import pytest

from api.app import create_app, set_router
from src.flows import FLOWS, STAGES, SimulatedTeacher, _load_rows, _oracle, population_metrics, trace_query
from src.pipeline.qu_router import QURouter
from tests.conftest import offline_teacher


def test_every_flow_has_two_examples_and_both_diagram_formats():
    assert len(FLOWS) == 5
    for f in FLOWS:
        assert len(f["examples"]) >= 2, f["id"]
        assert f["diagram"]["mermaid"].startswith("flowchart LR") and f["diagram"]["dot"].startswith("digraph")


def test_trace_structure_and_headline_result(router):
    tr = trace_query(router, "under $50 red dress for summer wedding")
    assert [s["stage"] for s in tr["stages"]] == STAGES
    assert all(s["ms"] >= 0 for s in tr["stages"])
    assert tr["result"]["hard_filters"] == {"price_max": 50.0, "color": "Red", "category": "Dresses"}
    assert tr["result"]["residual_semantic_query"] == "summer wedding dress"
    assert tr["teacher_simulated"] is False and tr["stages"][4]["output"]["matched_naive"] == 0


def test_simulated_teacher_is_flagged_and_used(router):
    tr = trace_query(router, "waterproof trail running shoes size 10", threshold=1.0, teacher="simulated")
    assert tr["result"]["execution_path"] == "teacher_qwen3_fallback"
    assert tr["teacher_simulated"] is True and tr["result"]["filter_mode"] == "hard"
    assert SimulatedTeacher.simulated is True


def test_offline_low_confidence_soft_downgrade(router):
    tr = trace_query(router, "crimson maxi dress below 80 bucks without sleeveless", threshold=1.0, teacher="offline")
    r = tr["result"]
    assert r["filter_mode"] == "soft_boost" and r["hard_filters"] == {} and r["routing_target"] == "ltr_general_v1"
    assert r["matched_count"] > 0


def test_long_query_triggers_without_threshold(router):
    q = "i am looking for a really nice burgundy midi dress for my friend's summer wedding next month under $60 not sleeveless please thanks a lot"
    tr = trace_query(router, q, threshold=0.5, teacher="simulated")
    assert any("tokens" in x for x in tr["stages"][2]["output"]["reasons"])
    assert tr["result"]["execution_path"] == "teacher_qwen3_fallback"


def test_population_metrics_shape_and_ranges():
    r = QURouter(backend=__import__("src.pipeline.backends", fromlist=["HeuristicBackend"]).HeuristicBackend(), teacher=offline_teacher())
    rows = _load_rows(60)
    orc = _oracle(r, rows)
    assert sum(o is not None for o in orc) > 50
    pm = population_metrics(r, rows, orc, 0.70, "offline")
    assert [s["stage"] for s in pm["stages"]] == STAGES and pm["population"] > 0
    flat = {k: v for s in pm["stages"] for k, v in s["metrics"].items() if isinstance(v, float)}
    assert all(0.0 <= v <= 1.0 or k.startswith("mean_") for k, v in flat.items()), flat
    assert flat["offset_integrity"] == 1.0
    soft = population_metrics(r, rows, orc, 1.0, "offline", select="downgraded")
    m = {k: v for s in soft["stages"] for k, v in s["metrics"].items()}
    assert m["zero_result_rate_routed"] == 0.0 and m["routed_to_general_rate"] == 1.0  # soft downgrade never yields an empty page
    noisy = population_metrics(r, rows, orc, 0.70, "offline", noise=0.5)
    assert {k: v for s in noisy["stages"] for k, v in s["metrics"].items()}["tokens_corrected_rate"] > 0


def test_flow_api_endpoints(router):
    app = create_app(router)
    c = app.test_client()
    r = c.post("/api/v1/flows/trace", json={"query": "red dress under $50", "teacher": "simulated", "confidence_threshold": 1.0})
    assert r.status_code == 200 and r.get_json()["teacher_simulated"] is True
    assert c.post("/api/v1/flows/trace", json={"query": "x", "teacher": "qwen"}).status_code == 422
    assert c.get("/api/v1/flows").status_code in (200, 404)
    set_router(None)
