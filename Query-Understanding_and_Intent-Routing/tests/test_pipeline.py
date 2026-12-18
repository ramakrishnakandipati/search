"""Unit tests: price parser, negation, CRF decoding, taxonomy grounding, routing and fallbacks."""
from __future__ import annotations

import itertools

import pytest
import torch

from src.data_gen.llm_distiller import bio_from_entities
from src.models.multitask_deberta import CRF
from src.pipeline.normalizer import Normalizer, negation_target, parse_price
from src.pipeline.qu_router import QURouter, tags_to_spans
from src.pipeline.taxonomy_grounder import TaxonomyGrounder
from tests.conftest import LowConfidenceBackend, NoTagBackend, offline_teacher


@pytest.mark.parametrize("text,expected", [
    ("under $50", {"price_max": 50.0}),
    ("less than 50 bucks", {"price_max": 50.0}),
    ("below 80 dollars", {"price_max": 80.0}),
    ("up to $2k", {"price_max": 2000.0}),
    ("over $100", {"price_min": 100.0}),
    ("above 100", {"price_min": 100.0}),
    ("at least $75", {"price_min": 75.0}),
    ("between $20 and $40", {"price_min": 20.0, "price_max": 40.0}),
    ("$20-$40", {"price_min": 20.0, "price_max": 40.0}),
    ("between 40 and 20", {"price_min": 20.0, "price_max": 40.0}),
    ("from 30 to 60", {"price_min": 30.0, "price_max": 60.0}),
    ("red dress under $19.99 please", {"price_max": 19.99}),
])
def test_price_parser(text, expected):
    m = parse_price(text)
    assert m is not None and m.constraint == expected


def test_price_parser_no_price():
    assert parse_price("red dress for summer wedding") is None
    assert parse_price("size 10 running shoes") is None


def test_negation_target():
    assert negation_target("not sleeveless") == "sleeveless"
    assert negation_target("no leather") == "leather"
    assert negation_target("without wool") == "wool"


def test_normalizer_offsets_and_spelling():
    n = Normalizer().normalize("Under $50 RED dress for sumer wedding,")
    assert n.text == "under $50 red dress for summer wedding"
    assert all(n.text[w.start:w.end] == w.text for w in n.words)


def _brute(crf: CRF, em: torch.Tensor):
    t, s, e = crf._params()
    best, logs = None, []
    for seq in itertools.product(range(crf.n), repeat=em.size(0)):
        sc = s[seq[0]] + em[0, seq[0]]
        for i in range(1, len(seq)):
            sc = sc + t[seq[i - 1], seq[i]] + em[i, seq[i]]
        sc = sc + e[seq[-1]]
        logs.append(sc)
        if best is None or sc > best[0]:
            best = (sc, seq)
    return list(best[1]), torch.logsumexp(torch.stack(logs), 0), best[0]


def test_crf_viterbi_and_nll_match_bruteforce():
    torch.manual_seed(1)
    tags = ["O", "B-A", "I-A", "B-B", "I-B"]
    crf = CRF(tags)
    for p in (crf.transitions, crf.start, crf.end):
        p.data.normal_()
    em = torch.randn(1, 4, 5)
    mask = torch.ones(1, 4, dtype=torch.bool)
    with torch.no_grad():
        path, logz, best_score = _brute(crf, em[0])
        assert crf.decode(em, mask)[0] == path
        nll = crf.nll(em, torch.tensor([path]), mask)
    assert float(nll) == pytest.approx(float(logz - best_score), abs=1e-5)  # NLL = logZ - gold score
    assert float(nll) >= 0


def test_crf_never_decodes_illegal_bio():
    torch.manual_seed(0)
    tags = ["O", "B-A", "I-A", "B-B", "I-B"]
    crf = CRF(tags)
    em = torch.randn(64, 6, 5) * 5
    mask = torch.ones(64, 6, dtype=torch.bool)
    for seq in crf.decode(em, mask):
        prev = "O"
        for i in seq:
            t = tags[i]
            if t.startswith("I-"):
                assert prev != "O" and prev[2:] == t[2:], f"illegal {prev}->{t}"
            prev = t


def test_crf_padding_is_respected():
    crf = CRF(["O", "B-A", "I-A"])
    em = torch.randn(2, 5, 3)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]).bool()
    out = crf.decode(em, mask)
    assert [len(x) for x in out] == [5, 2]


def test_grounding_synonyms_and_fuzzy():
    g = TaxonomyGrounder()
    assert g.ground("crimson", "color").canonical == "Red"
    assert g.ground("burgundy", "color").canonical == "Red"
    assert g.ground("maxi", "category").canonical == "Dresses"
    assert g.ground("trail running shoes", "category").canonical == "Running Shoes"
    assert g.ground("lether", "material").canonical == "Leather"
    assert g.ground("zzzzqq", "color") is None
    assert g.ground_any("sleeveless").etype == "attribute"


def test_tags_to_spans():
    spans = tags_to_spans(["B-PRICE_EXPR", "I-PRICE_EXPR", "O", "B-COLOR", "I-COLOR", "B-CATEGORY"])
    assert [(s.label, s.start_word, s.end_word) for s in spans] == [("PRICE_EXPR", 0, 2), ("COLOR", 3, 5), ("CATEGORY", 5, 6)]


def test_bio_from_entities():
    toks = "red maxi dress under $50".split()
    tags = bio_from_entities(toks, [{"text": "red", "label": "COLOR"}, {"text": "maxi dress", "label": "CATEGORY"},
                                    {"text": "under $50", "label": "PRICE_EXPR"}, {"text": "bogus", "label": "COLOR"}])
    assert tags == ["B-COLOR", "B-CATEGORY", "I-CATEGORY", "B-PRICE_EXPR", "I-PRICE_EXPR"]


def test_headline_example(router):
    r = router.parse("under $50 red dress for summer wedding", use_llm_fallback=False)
    assert r["hard_filters"] == {"price_max": 50.0, "color": "Red", "category": "Dresses"}
    assert r["residual_semantic_query"] == "summer wedding dress"
    assert r["routing_target"] == "ltr_apparel_v2"
    assert r["intent_vertical"] == "apparel_dresses"
    assert r["matched_count"] > 0 and all(i["color"] == "Red" and i["price"] <= 50 for i in r["matched_catalog_preview"])
    assert r["token_spans"][0] == {"word": "under", "tag": "B-PRICE_EXPR", "start": 0, "end": 5}


def test_negation_becomes_exclude_filter(router):
    r = router.parse("wireless noise canceling headphones under 150 not sony")
    assert r["exclude_filters"] == {"brand": ["Sony"]}
    assert r["hard_filters"]["price_max"] == 150.0
    assert all(i["brand"] != "Sony" for i in r["matched_catalog_preview"])
    assert r["routing_target"] == "ltr_electronics_v3"


def test_attribute_negation(router):
    r = router.parse("crimson maxi dress without sleeveless")
    assert r["exclude_filters"] == {"attribute": ["sleeveless"]}
    assert all("sleeveless" not in i["attributes"] for i in r["matched_catalog_preview"])


def test_full_query_price_fallback_when_ner_misses():
    r = QURouter(backend=NoTagBackend(), teacher=offline_teacher()).parse("red dress between $20 and $40", use_llm_fallback=False)
    assert r["hard_filters"] == {"price_min": 20.0, "price_max": 40.0}


def test_low_confidence_offline_downgrades_to_soft_boosts():
    router = QURouter(backend=LowConfidenceBackend(), teacher=offline_teacher())
    r = router.parse("under $50 red dress for summer wedding", use_llm_fallback=True)
    assert r["execution_path"] != "teacher_qwen3_fallback"
    assert r["filter_mode"] == "soft_boost" and r["hard_filters"] == {}
    assert r["soft_boosts"]["color"] == "Red" and r["soft_boosts"]["price_max"] == 50.0
    assert r["routing_target"] == "ltr_general_v1"
    assert r["matched_count"] == len(router.catalog.items)  # never a zero-result page
    assert any("confidence" in x for x in r["fallback_reasons"])


def test_low_confidence_uses_teacher_when_online(online_teacher):
    router = QURouter(backend=LowConfidenceBackend(), teacher=online_teacher)
    r = router.parse("red dress", use_llm_fallback=True)
    assert r["execution_path"] == "teacher_qwen3_fallback"
    assert r["hard_filters"] == {"color": "Red", "category": "Dresses"} and r["filter_mode"] == "hard"
    assert r["llm_attempted"] is True


def test_use_llm_fallback_false_never_calls_teacher(online_teacher):
    router = QURouter(backend=LowConfidenceBackend(), teacher=online_teacher)
    r = router.parse("red dress", use_llm_fallback=False)
    assert r["execution_path"] != "teacher_qwen3_fallback" and r["llm_attempted"] is False


def test_long_query_triggers_fallback_reason(router):
    q = "i am looking for a really nice red dress for a summer wedding under $50 not sleeveless please thanks a lot"
    r = router.parse(q, use_llm_fallback=False)
    assert any("tokens" in x for x in r["fallback_reasons"])


def test_batch_matches_single(router):
    qs = ["red dress under $50", "waterproof trail running shoes size 10", "gift for mom"]
    batch = router.parse_batch(qs, use_llm_fallback=False)
    for q, b in zip(qs, batch):
        s = router.parse(q, use_llm_fallback=False)
        assert b["hard_filters"] == s["hard_filters"] and b["intent_vertical"] == s["intent_vertical"]


def test_teacher_offline_distill_returns_none():
    assert offline_teacher().annotate("red dress") is None
