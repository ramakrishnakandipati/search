import math
import pytest
from src.retrieval.fusion import decide_bypass, rrf_fuse
from src.evaluation.metrics import mrr_at_k, ndcg_at_k, percentiles, recall_at_k
from src.indexing.bm25_index import tokenize


def test_rrf_hand_computed():
    out = dict(rrf_fuse([[1, 2, 3], [3, 1, 4]], k=60))
    assert out[1] == pytest.approx(1 / 61 + 1 / 62)
    assert out[3] == pytest.approx(1 / 63 + 1 / 61)
    assert out[2] == pytest.approx(1 / 62) and out[4] == pytest.approx(1 / 63)


def test_rrf_order_and_invariance():
    a, b = [5, 6, 7], [7, 5, 8]
    assert rrf_fuse([a, b]) == rrf_fuse([b, a])  # list-order invariant
    assert [d for d, _ in rrf_fuse([a, b])][0] == 5
    s = [s for _, s in rrf_fuse([a, b])]; assert s == sorted(s, reverse=True)
    assert rrf_fuse([[], []]) == []
    with pytest.raises(ValueError): rrf_fuse([a], k=-1)


def test_rrf_monotone_in_k_gap():
    gap = lambda k: (lambda f: f[0][1] - f[1][1])(rrf_fuse([[1, 2], [1, 2]], k))
    assert gap(1) > gap(60) > 0


def test_bypass_rules():
    f = [(1, .03), (2, .01)]
    assert decide_bypass(f, True, .5).reason == "exact_sku"
    assert decide_bypass(f, False, .005).reason == "rrf_margin"
    assert not decide_bypass(f, False, .05).bypass
    assert not decide_bypass(f, True, .0, enabled=False).bypass
    assert not decide_bypass([], True, .0).bypass


def test_metrics():
    rels = {1: 3, 2: 1, 3: 3}
    assert recall_at_k([1, 9, 3], rels, 3) == 1.0 and recall_at_k([1, 9, 3], rels, 1) == 0.5
    assert mrr_at_k([9, 2, 3], rels, 10) == pytest.approx(1 / 3)
    assert ndcg_at_k([1, 3, 2], rels, 3) == pytest.approx(1.0)
    assert 0 < ndcg_at_k([2, 9, 1], rels, 3) < 1
    assert ndcg_at_k([1], {}, 10) == 0.0
    assert ndcg_at_k([1, 3], rels, 2, weight={1: 2.0, 3: 2.0}) == pytest.approx(1.0)
    assert percentiles(range(1, 101))["p95"] == pytest.approx(95.05)


def test_sku_preserving_tokenizer():
    t = tokenize("RTX-5090-OC graphics card")
    assert "rtx-5090-oc" in t and "5090" in t and "graphics" in t
    assert "sku-99412a" in tokenize("find SKU-99412A now")
