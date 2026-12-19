def test_index_and_search(engine):
    r = engine.search("quiet wireless keyboard for mac", final_top_k=5)
    assert 0 < len(r["results"]) <= 5
    for k in ("stage1_bm25_ms", "stage1_dense_ms", "stage2_rrf_ms", "stage3_ce_ms", "stage3_ltr_ms", "total_ms"): assert k in r["latency_ms"]
    top = r["results"][0]
    assert 0 <= top["ce_prob"] <= 1 and top["rank_delta"] == top["rrf_rank"] - top["final_rank"]
    scores = [x["final_score"] for x in r["results"]]; assert scores == sorted(scores, reverse=True)


def test_exact_sku_bypass(engine):
    sku = engine.df.sku[5]
    r = engine.search(sku, enable_dynamic_bypass=True)
    assert r["stage3_bypassed"] and r["bypass_reason"] == "exact_sku" and r["results"][0]["sku"] == sku
    assert r["latency_ms"]["stage3_ce_ms"] == 0
    r2 = engine.search(sku, enable_dynamic_bypass=False)
    assert not r2["stage3_bypassed"] and r2["results"][0]["ce_score"] is not None and r2["results"][0]["sku"] == sku


def test_metadata_prefilter(engine):
    f = {"in_stock": True, "max_price": 150.0, "category": "keyboard"}
    r = engine.search("keyboard", filters=f, final_top_k=10, enable_dynamic_bypass=False)
    assert r["results"]
    for x in r["results"]: assert x["in_stock"] and x["price"] <= 150.0 and x["category"] == "keyboard"
    assert engine.retriever.allow_mask({"category": "keyboard"}).sum() < len(engine.docs)


def test_compare_and_ltr_toggle(engine):
    c = engine.compare("gaming mouse wireless", top_k=5)
    assert set(c["strategies"]) == {"bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce_rerank"}
    assert all(0 <= v <= 1 for v in c["overlap"].values())
    from src.evaluation.benchmark import train_meta_ranker
    train_meta_ranker(engine, 30, 1, engine.queries)
    r = engine.search("4k ultrawide monitor", use_ltr_meta_ranker=True, enable_dynamic_bypass=False)
    assert r["ltr_applied"] and r["results"][0]["ltr_score"] is not None


def test_query_expansion_offline(engine):
    r = engine.search("quiet keyboard", enable_llm_query_expansion=True)
    assert "silent" in r["retrieval_query"]
