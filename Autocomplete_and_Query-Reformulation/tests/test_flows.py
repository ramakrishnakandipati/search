from src.flows import FLOWS, STAGES, _trace_stats


def test_every_flow_has_two_examples():
    assert [f["id"] for f in FLOWS] == list("ABCDEFGH")
    assert all(len(f["examples"]) >= 2 for f in FLOWS)


def test_stage_stats_from_traces(tiny):
    eng = tiny["svc"].engine
    rs = [eng.reformulate(q) for q in tiny["data"]["test"].source.head(25)]
    st = _trace_stats(rs, 0.7)
    assert set(st) == set(STAGES)
    assert st["trie"]["reached"] == 25
    assert sum(st[s]["won"] for s in STAGES) + sum(r["winning_stage"] == "unresolved" for r in rs) == 25
    assert all(st[s]["reached"] <= st[p]["reached"] for p, s in zip(STAGES, STAGES[1:]))   # funnel narrows
