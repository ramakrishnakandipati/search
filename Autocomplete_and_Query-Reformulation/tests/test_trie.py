import time

import pandas as pd
import pytest

from src.models.prefix_trie import PrefixTrie


def log(rows):
    return pd.DataFrame([dict(query=q, impressions=i, clicks=c, conversions=v, ctr=c / i, cvr=v / max(c, 1), catalog_hit_count=h, in_stock_ratio=s)
                         for q, i, c, v, h, s in rows])


ROWS = [("wireless headphones", 5000, 800, 80, 40, 1.0), ("wireless headset", 3000, 100, 5, 12, 1.0),
        ("wireless earbuds", 4000, 900, 200, 30, 0.9), ("wireless widget", 900000, 90000, 9000, 0, 0.0),
        ("running shoes", 8000, 1000, 100, 50, 1.0), ("runner socks", 100, 5, 0, 4, 0.05)]


def test_ctr_cvr_ranking_beats_raw_popularity():
    t = PrefixTrie().build(log(ROWS))
    names = [s["suggestion"] for s in t.suggest("wireless ", 5)]
    assert names[0] == "wireless earbuds"   # high CTR/CVR outranks higher-impression headphones
    assert names.index("wireless headphones") < names.index("wireless headset")


def test_zero_hit_and_out_of_stock_suppressed():
    t = PrefixTrie().build(log(ROWS))
    names = [s["suggestion"] for s in t.suggest("wireless ", 10)]
    assert "wireless widget" not in names          # zero hits, despite 900k impressions
    assert "runner socks" not in [s["suggestion"] for s in t.suggest("runner", 5)]  # in_stock 0.05 < 0.1
    assert len(t.suppressed) == 2


def test_downrank_mode_keeps_but_demotes():
    t = PrefixTrie(suppress_mode="downrank").build(log(ROWS))
    names = [s["suggestion"] for s in t.suggest("wireless ", 10)]
    assert names[-1] == "wireless widget"


def test_fuzzy_prefix_recovery():
    t = PrefixTrie().build(log(ROWS))
    assert t.suggest("wirles headp", 3, fuzzy=False) == []
    got = t.suggest("wirles headp", 3, fuzzy=True)
    assert got and got[0]["suggestion"] == "wireless headphones" and got[0]["fuzzy"]


def test_compound_correction_handles_splits():
    t = PrefixTrie().build(log(ROWS))
    assert t.correct_query("wire less head phones") == "wireless headphones"


def test_live_add_and_persistence(tmp_path):
    t = PrefixTrie().build(log(ROWS))
    t.add_query("wireless charger", impressions=900000, clicks=200000, conversions=40000, catalog_hit_count=9)
    assert t.suggest("wireless ch", 3)[0]["suggestion"] == "wireless charger"
    t.add_query("wireless junk", impressions=10 ** 7, clicks=1, conversions=0, catalog_hit_count=0)
    assert all(s["suggestion"] != "wireless junk" for s in t.suggest("wireless", 10))
    p = tmp_path / "t.pkl"; t.save(p)
    t2 = PrefixTrie.load(p)
    assert t2.suggest("wireless ch", 1)[0]["suggestion"] == "wireless charger"


def test_latency_under_5ms(tiny):
    t = tiny["svc"].trie
    qs = tiny["data"]["qlog"]["query"].head(300)
    worst = 0
    for q in qs:
        t0 = time.perf_counter(); t.suggest(q[:5], 8, True); worst = max(worst, (time.perf_counter() - t0) * 1000)
    assert worst < 5.0
