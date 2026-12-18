import json

import numpy as np
import pytest

from config.settings import get_settings
from src import data_generator as dg
from src.hybrid_retriever import dense_text, passes, rrf_fuse, tokenize
from src.llm_enricher import extract_json, rule_enrich, rule_parse_query, rule_pairs
from src.vector_index import VectorIndex


def test_rrf_math():
    fused = dict(rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60))
    assert fused[1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[3] == pytest.approx(1 / 63 + 1 / 61)
    assert list(fused)[0] in (1, 3)
    assert set(fused) == {1, 2, 3, 4}


def test_filters():
    item = {"in_stock": True, "waterproof": False, "price": 120.0, "category": "Hiking Boots"}
    assert passes(item, {})
    assert not passes(item, {"waterproof": True})
    assert not passes(item, {"max_price": 100})
    assert passes(item, {"max_price": 150, "in_stock_only": True})
    assert not passes({**item, "in_stock": False}, {"in_stock_only": True})


def test_extract_json_robust():
    assert extract_json('```json\n{"a": 1,}\n```')["a"] == 1
    assert extract_json('Sure! Here: {"a": {"b": [1,2]}} done')["a"]["b"] == [1, 2]
    with pytest.raises(ValueError):
        extract_json("no json here")


def test_rule_parse_query():
    r = rule_parse_query("waterproof jacket under $200 in stock")
    assert r["filters"] == {"waterproof": True, "max_price": 200.0, "in_stock_only": True}
    assert rule_parse_query("shoes for hot pavement")["filters"]["max_price"] is None


def test_rule_enrichment_fields():
    it = dg.load_catalog()[0]
    e = rule_enrich(it)
    assert e["buyer_synonyms"] and e["terrain_contexts"]
    assert 3 <= len(rule_pairs(it, 3)) <= 3


def test_benchmark_has_zero_title_overlap():
    cat = {c["sku"]: c for c in dg.load_catalog()}
    qs = dg.load_eval_queries()
    assert len(qs) == 60 and len(cat) == 500
    for q in qs:
        assert not dg.lexical_overlap(q["query"], cat[q["target_sku"]]["title"]), q


def test_hnsw_self_recall_and_persistence(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 64)).astype("float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    idx = VectorIndex(M=16, ef_construction=100, ef_search=64, use_gpu=False)
    idx.build(X, [{"i": i} for i in range(300)])
    _, ids = idx.search(X[:50], 1)
    assert (ids[:, 0] == np.arange(50)).mean() > 0.98
    idx.save(tmp_path)
    again = VectorIndex.load(tmp_path, use_gpu=False)
    assert again.index.ntotal == 300 and len(again.meta) == 300
    import faiss
    assert again.index.metric_type == faiss.METRIC_INNER_PRODUCT


def test_encoder_prefix_and_normalization(pipe):
    enc = pipe.encoder
    seen = []
    orig = enc._encode
    enc._encode = lambda texts, bs=None, progress=False: (seen.append(list(texts)), orig(texts, bs))[1]
    try:
        q = enc.encode_queries("muddy trails")
        d = enc.encode_documents(["Trail shoes"])
    finally:
        enc._encode = orig
    assert seen[0][0].startswith(enc.prefix) and not seen[1][0].startswith(enc.prefix)
    assert np.linalg.norm(q[0]) == pytest.approx(1.0, abs=1e-3)
    assert np.linalg.norm(d[0]) == pytest.approx(1.0, abs=1e-3)


def test_search_modes_and_filters(pipe):
    for mode in ("dense", "lexical", "hybrid"):
        r = pipe.search("footwear for muddy trails", mode, 5)
        assert len(r["hits"]) <= 5 and r["latency"]["total_ms"] >= 0
    r = pipe.search("jacket", "dense", 10, {"max_price": 150, "waterproof": True, "in_stock_only": True})
    assert r["hits"] and all(h["price"] <= 150 and h["waterproof"] and h["in_stock"] for h in r["hits"])


def test_dense_beats_bm25_on_vocab_gap(pipe):
    res = pipe.evaluate(refresh=True)
    m = res["models"]
    assert m["BGE-large Dense"]["Recall@10"] > m["BM25 Lexical"]["Recall@10"]


def test_output_artifacts_present(pipe):
    pipe.visualize()
    s = get_settings()
    for rel in ["models/faiss_hnsw/catalog.index", "models/faiss_hnsw/embeddings.npy", "models/faiss_hnsw/catalog_meta.json",
                "plots/retrieval_metrics_comparison.png", "plots/latency_breakdown_p50_p95.png",
                "plots/hnsw_efsearch_tradeoff.png", "feature_visualizations/embedding_space_projection.png",
                "feature_visualizations/query_sku_cosine_heatmap.png", "feature_visualizations/catalog_enrichment_impact.png",
                "metrics/eval_metrics.json", "metrics/eval_metrics_summary.csv", "metrics/latency_benchmark.csv",
                "logs/pipeline_execution.log", "logs/pipeline_events.jsonl"]:
        p = s.outputs / rel
        assert p.exists() and p.stat().st_size > 0, rel
    json.loads((s.metrics_dir / "eval_metrics.json").read_text())
