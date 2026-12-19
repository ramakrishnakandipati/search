from src.flows import FLOWS, run_flows


def test_flows_report(engine):
    from src.evaluation.benchmark import train_meta_ranker
    if engine.ltr is None: train_meta_ranker(engine, 30, 1, engine.queries)
    rep = run_flows(engine, engine.queries, engine.paths, judge_n=3, expand_n=4, onnx_n=3)
    assert set(rep["flows"]) == {f["id"] for f in FLOWS} and len(FLOWS) == 8
    for fid in "ABCDEFG":
        f = rep["flows"][fid]
        assert len(f["examples"]) >= 2 and f["stage_metrics"] and f["overall"]
        assert all(any(s.get("top") for s in ex["steps"]) for ex in f["examples"])
    a = rep["flows"]["A"]; assert a["overall"]["bypass rate"] > 0.9 and a["overall"]["mrr@10"] > 0.9  # exact SKUs bypass and rank first
    assert "hybrid_ce" in rep["overall_system"]["overall"]
    assert (engine.paths.metrics / "flows_report.json").exists()
