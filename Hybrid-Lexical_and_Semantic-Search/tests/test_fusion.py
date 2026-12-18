import pytest

from src.config import RRFConfig
from src.fusion import QueryRouter, rrf_fuse


def test_rrf_formula():
    out = rrf_fuse([(1, 5.0), (2, 4.0)], [(2, 0.9), (3, 0.8)], k=60, sparse_weight=2.0, dense_weight=0.5)
    by = {h["index"]: h for h in out}
    assert by[2]["rrf_score"] == pytest.approx(2.0 / 62 + 0.5 / 61)
    assert by[1]["rrf_score"] == pytest.approx(2.0 / 61)
    assert by[3]["rrf_score"] == pytest.approx(0.5 / 62)
    assert [h["index"] for h in out] == [2, 1, 3]


def test_zero_hit_guard():
    out = rrf_fuse([(1, 0.0), (2, 3.0), (3, -1.0)], [(1, 0.9)], k=60)
    by = {h["index"]: h for h in out}
    assert by[1]["sparse_rank"] is None and by[1]["rrf_score"] == pytest.approx(1 / 61)
    assert 3 not in by
    assert by[2]["sparse_rank"] == 1  # zero-score docs do not consume ranks


def test_empty_branches():
    assert rrf_fuse([], []) == []
    only_dense = rrf_fuse([], [(7, 0.5)])
    assert only_dense[0]["index"] == 7 and only_dense[0]["rrf_rank"] == 1


def test_top_n_and_ranks():
    out = rrf_fuse([(i, 1.0) for i in range(10)], [], top_n=3)
    assert len(out) == 3 and [h["rrf_rank"] for h in out] == [1, 2, 3]


def test_router():
    r = QueryRouter(RRFConfig())
    sku = r.route("PRT-4092-B")
    assert (sku.sparse_weight, sku.dense_weight, sku.route) == (2.0, 0.5, "sku")
    nl = r.route("footwear for muddy trails")
    assert (nl.sparse_weight, nl.dense_weight, nl.route) == (1.0, 1.2, "natural")
    assert r.route("PRT-4092-B", auto_route=False).route == "default"
    man = r.route("PRT-4092-B", sparse_weight=0.3)
    assert man.route == "manual" and man.sparse_weight == 0.3 and man.dense_weight == 1.2
