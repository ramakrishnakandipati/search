"""Catalog inverted index used as the 'real' search backend (hit counts, stock ratios, results)."""
from __future__ import annotations

import re
from collections import defaultdict

import pandas as pd

STOP = {"for", "the", "a", "an", "with", "and", "in", "of", "to"}
_KEEP = {"mens", "womens", "kids", "jeans", "glass", "bass", "plus", "wireless", "gps", "xs", "us", "ps5", "ps4"}
_PRICE = re.compile(r"(?:under|below|less than|max|<)\s*\$?\s*(\d+(?:\.\d+)?)|\$\s*(\d+(?:\.\d+)?)", re.I)
_NORM = {"men": "mens", "man": "mens", "women": "womens", "woman": "womens", "kid": "kids", "boy": "boys", "girl": "girls"}


def norm_token(t: str) -> str:
    t = t.replace("'", "")
    t = _NORM.get(t, t)
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss") and t not in _KEEP and not t.endswith("us"):
        t = t[:-1]
    return t


def tokenize(q: str) -> tuple[list[str], float | None]:
    """Lower-case, strip price clause (returned as max_price), normalise plurals."""
    q = q.lower()
    max_price = None
    m = _PRICE.search(q)
    if m:
        max_price = float(m.group(1) or m.group(2))
        q = _PRICE.sub(" ", q)
    toks = re.findall(r"[a-z0-9][a-z0-9.\-]*", q.replace("'", ""))
    return [norm_token(t.strip(".-")) for t in toks if t not in STOP and t.strip(".-")], max_price


class CatalogIndex:
    def __init__(self, catalog: pd.DataFrame):
        self.items = catalog.reset_index(drop=True)
        self.postings: dict[str, set[int]] = defaultdict(set)
        self.price = self.items["price"].to_numpy()
        self.in_stock = self.items["in_stock"].astype(bool).to_numpy()
        for i, title in enumerate(self.items["title"]):
            for t in set(tokenize(title)[0]):
                self.postings[t].add(i)
        self.vocab = set(self.postings)

    def match_ids(self, query: str) -> set[int]:
        toks, max_price = tokenize(query)
        if not toks:
            return set()
        lists = []
        for t in set(toks):
            p = self.postings.get(t)
            if not p:
                return set()
            lists.append(p)
        lists.sort(key=len)
        ids = set(lists[0])
        for p in lists[1:]:
            ids &= p
            if not ids:
                return set()
        if max_price is not None:
            ids = {i for i in ids if self.price[i] <= max_price}
        return ids

    def count_hits(self, query: str) -> int:
        return len(self.match_ids(query))

    def stats(self, query: str) -> tuple[int, float]:
        ids = self.match_ids(query)
        if not ids:
            return 0, 0.0
        return len(ids), float(sum(self.in_stock[i] for i in ids)) / len(ids)

    def search(self, query: str, limit: int = 10) -> list[dict]:
        ids = sorted(self.match_ids(query), key=lambda i: (-int(self.in_stock[i]), -float(self.items.at[i, "popularity"])))[:limit]
        cols = ["item_id", "title", "category", "brand", "price", "in_stock"]
        return [{c: (self.items.at[i, c].item() if hasattr(self.items.at[i, c], "item") else self.items.at[i, c]) for c in cols} for i in ids]
