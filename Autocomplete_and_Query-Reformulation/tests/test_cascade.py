import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest



def test_clean_query_not_rewritten(tiny):
    e = tiny["svc"].engine
    q = tiny["data"]["qlog"]["query"][tiny["data"]["qlog"].catalog_hit_count > 3].iloc[0]
    r = e.reformulate(q)
    assert r["winning_stage"] == "none" and not r["zero_result_triggered"] and r["rewritten_query"] == q


def test_cascade_routing_and_validation(tiny):
    e = tiny["svc"].engine
    te = tiny["data"]["test"].head(60)
    stages = set()
    for s in te.source:
        r = e.reformulate(s)
        stages.add(r["winning_stage"])
        if r["rewritten_query"] and r["winning_stage"] in ("trie", "t5", "faiss", "llm"):
            assert r["rewritten_hit_count"] >= 1
            assert r["semantic_similarity"] >= 0.70     # drift guardrail enforced
        order = [t["stage"] for t in r["trace"]]
        assert order == [x for x in ("trie", "t5", "faiss", "llm") if x in order]   # fixed stage ordering
    assert {"trie", "t5"} & stages


def test_cascade_stops_at_first_winner(tiny):
    e = tiny["svc"].engine
    r = e.reformulate("noice canceling head phones")
    if r["winning_stage"] == "trie":
        assert [t["stage"] for t in r["trace"]] == ["trie"]


def test_single_stage_modes(tiny):
    e = tiny["svc"].engine
    for m in ("t5", "faiss", "llm", "trie"):
        r = e.reformulate("waterprof jaket mens", mode=m, force_llm=True)
        assert [t["stage"] for t in r["trace"]] == [m]


def test_faiss_drift_guardrail(tiny):
    m = tiny["svc"].matcher
    nn = m.nearest("quantum flux capacitor", 8)
    assert all(n["passes_guardrail"] == (n["similarity"] >= 0.70) for n in nn)
    nn2 = m.nearest("running shoes", 5)
    assert nn2[0]["passes_guardrail"] and nn2[0]["similarity"] > 0.8
    assert 0.99 < m.similarity("running shoes", "running shoes") <= 1.0001


def test_unresolvable_query_is_not_forced_into_catalog(tiny):
    e = tiny["svc"].engine
    r = e.reformulate("zzqx vvkk plomb")
    assert r["winning_stage"] == "unresolved" and r["rewritten_query"] is None


def test_overconstrained_gets_relaxed(tiny):
    e = tiny["svc"].engine
    r = e.reformulate("size 11.5 neon yellow waterproof running shoes under $40")
    assert r["winning_stage"] in ("t5", "faiss", "llm", "trie")
    assert r["rewritten_hit_count"] >= 1


def test_llm_offline_fallback_and_mock_server(tiny, tmp_path):
    svc = tiny["svc"]
    assert svc.llm.health()["online"] is False
    out = svc.llm.rewrite("mens size 9 neon green waterproof hiking boots under $50")
    assert out["source"] == "rules" and out["relaxed_queries"]

    class H(BaseHTTPRequestHandler):
        calls = 0
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"data": [{"id": "qwen3-vl-30b-a3b-instruct"}]}).encode())
        def do_POST(self):
            H.calls += 1
            self.rfile.read(int(self.headers["Content-Length"]))
            body = {"choices": [{"message": {"content": json.dumps({"typo_fix": "hiking boots", "relaxed_queries": ["waterproof hiking boots"], "synonyms": ["trail boots"]})}}]}
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(json.dumps(body).encode())

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    from src.utils.llm_client import LLMClient
    cfg = json.loads(json.dumps(tiny["cfg"]))
    cfg["llm"]["base_url"] = f"http://127.0.0.1:{srv.server_port}/v1"
    c = LLMClient(cfg, fallback=svc.llm.fallback)
    c.cache.clear()
    r1 = c.rewrite("hiking bots mock-test-query")
    r2 = c.rewrite("hiking bots mock-test-query")
    srv.shutdown()
    assert c.health()["online"] and r1["source"] == "qwen3" and r1["relaxed_queries"] == ["waterproof hiking boots"]
    assert r2["source"] == "cache" and H.calls == 1 and r2["latency_ms"] < 5
