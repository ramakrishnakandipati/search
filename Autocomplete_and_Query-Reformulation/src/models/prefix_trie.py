"""CTR/CVR-weighted radix trie with precomputed top-k per node + SymSpell fuzzy-prefix fallback."""
from __future__ import annotations

import heapq
import math
import pickle
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
from symspellpy import SymSpell, Verbosity


class _Node:
    __slots__ = ("edge", "children", "topk", "rid")

    def __init__(self, edge: str = ""):
        self.edge, self.children, self.topk, self.rid = edge, {}, [], -1


def norm_prefix(s: str) -> str:
    s = re.sub(r"\s+", " ", s.lower().lstrip())
    return s


class PrefixTrie:
    def __init__(self, weights: dict | None = None, top_k: int = 10, min_in_stock: float = 0.1,
                 suppress_mode: str = "drop", downrank_factor: float = 0.01, max_edit: int = 2):
        self.w = weights or {"w1": 1.0, "w2": 6.0, "w3": 10.0, "w4": 1.5}
        self.top_k, self.min_in_stock = top_k, min_in_stock
        self.suppress_mode, self.downrank_factor, self.max_edit = suppress_mode, downrank_factor, max_edit
        self.root = _Node()
        self.records: list[dict] = []
        self.index: dict[str, int] = {}
        self.suppressed: list[int] = []
        self._sym: SymSpell | None = None
        self._psym: SymSpell | None = None
        self._vocab_freq: dict[str, int] = {}

    # ---------------- scoring ----------------
    def score(self, r: dict) -> float:
        w = self.w
        s = (w["w1"] * math.log(r["impressions"] + 1) + w["w2"] * r["ctr"] + w["w3"] * r["cvr"] + w["w4"] * r["in_stock_ratio"])
        if self.is_suppressed(r):
            s = s * self.downrank_factor if self.suppress_mode == "downrank" else s
        return s

    def is_suppressed(self, r: dict) -> bool:
        return r["catalog_hit_count"] == 0 or r["in_stock_ratio"] < self.min_in_stock

    # ---------------- build ----------------
    @classmethod
    def from_config(cls, cfg: dict) -> "PrefixTrie":
        t = cfg["trie"]
        return cls(t["weights"], t["top_k"], t["min_in_stock"], t["suppress_mode"], t["downrank_factor"], t["max_edit_distance"])

    def build(self, df: pd.DataFrame) -> "PrefixTrie":
        self.root, self.records, self.index, self.suppressed = _Node(), [], {}, []
        for r in df.to_dict("records"):
            r["query"] = norm_prefix(r["query"]).strip()
            r["score"] = self.score(r)
            rid = len(self.records)
            self.records.append(r)
            self.index[r["query"]] = rid
            if self.is_suppressed(r):
                self.suppressed.append(rid)
                if self.suppress_mode == "drop":
                    continue
            self._insert(r["query"], rid)
        self._finalize(self.root)
        self._build_symspell()
        return self

    def _insert(self, s: str, rid: int, path: list | None = None) -> None:
        node, i = self.root, 0
        if path is not None:
            path.append(node)
        while i < len(s):
            c = s[i]
            child = node.children.get(c)
            if child is None:
                leaf = _Node(s[i:])
                node.children[c] = leaf
                node = leaf
                if path is not None:
                    path.append(node)
                break
            lab = child.edge
            j = 0
            while j < len(lab) and i + j < len(s) and lab[j] == s[i + j]:
                j += 1
            if j < len(lab):  # split edge
                mid = _Node(lab[:j])
                child.edge = lab[j:]
                mid.children[child.edge[0]] = child
                mid.topk = list(child.topk)
                node.children[c] = mid
                child = mid
            node = child
            if path is not None:
                path.append(node)
            i += j
        node.rid = rid

    def _finalize(self, node: _Node) -> list:
        cand = [(self.records[node.rid]["score"], node.rid)] if node.rid >= 0 else []
        for ch in node.children.values():
            cand.extend(self._finalize(ch))
        node.topk = heapq.nlargest(self.top_k, cand)
        return node.topk

    def add_query(self, query: str, impressions: int = 100, clicks: int = 10, conversions: int = 1,
                  catalog_hit_count: int = 1, in_stock_ratio: float = 1.0) -> dict:
        """Live insertion; refreshes top-k only on the nodes along the inserted path."""
        q = norm_prefix(query).strip()
        r = dict(query=q, impressions=impressions, clicks=clicks, conversions=conversions,
                 ctr=clicks / max(impressions, 1), cvr=conversions / max(clicks, 1),
                 catalog_hit_count=catalog_hit_count, in_stock_ratio=in_stock_ratio)
        r["score"] = self.score(r)
        if q in self.index:
            rid = self.index[q]
            self.records[rid] = r
            self.build(pd.DataFrame(self.records).drop(columns="score"))  # rare: update of existing entry
            return r
        rid = len(self.records)
        self.records.append(r)
        self.index[q] = rid
        if self.is_suppressed(r):
            self.suppressed.append(rid)
            if self.suppress_mode == "drop":
                return r
        path: list[_Node] = []
        self._insert(q, rid, path)
        for n in path:
            n.topk = heapq.nlargest(self.top_k, n.topk + [(r["score"], rid)])
        self._build_symspell()
        return r

    # ---------------- SymSpell ----------------
    def _build_symspell(self) -> None:
        freq: dict[str, int] = defaultdict(int)
        for rid, r in enumerate(self.records):
            if self.is_suppressed(r):
                continue
            for t in r["query"].split():
                freq[t] += max(int(r["impressions"]), 1)
        self._vocab_freq = dict(freq)
        self._sym = SymSpell(max_dictionary_edit_distance=self.max_edit, prefix_length=7)
        pfreq: dict[str, int] = defaultdict(int)
        for w, f in freq.items():
            self._sym.create_dictionary_entry(w, f)
            for k in range(2, len(w) + 1):
                pfreq[w[:k]] += f
        self._psym = SymSpell(max_dictionary_edit_distance=self.max_edit, prefix_length=7)
        for p, f in pfreq.items():
            self._psym.create_dictionary_entry(p, f)

    @property
    def vocab(self) -> set[str]:
        return set(self._vocab_freq)

    def correct_query(self, q: str) -> str:
        """Full-query typo/phonetic-split correction (compound-aware: fixes splits and merges)."""
        q = norm_prefix(q).strip()
        if not q or self._sym is None:
            return q
        res = self._sym.lookup_compound(q, self.max_edit)
        return res[0].term if res else q

    def _fuzzy_prefix(self, prefix: str) -> str | None:
        toks = prefix.split(" ")
        trailing = prefix.endswith(" ")
        out = []
        for n, t in enumerate(toks):
            if not t:
                continue
            last = n == len(toks) - 1 and not trailing
            if len(t) <= 2 and not last:
                out.append(t); continue
            sym = self._psym if last else self._sym
            sug = sym.lookup(t, Verbosity.TOP, 1 if len(t) <= 4 else self.max_edit)
            out.append(sug[0].term if sug else t)
        fixed = " ".join(out) + (" " if trailing else "")
        return fixed if fixed != prefix else None

    # ---------------- query ----------------
    def _walk(self, prefix: str) -> _Node | None:
        node, i = self.root, 0
        while i < len(prefix):
            child = node.children.get(prefix[i])
            if child is None:
                return None
            seg = prefix[i:i + len(child.edge)]
            if child.edge[:len(seg)] != seg:
                return None
            i += len(child.edge)
            node = child
        return node

    def _fmt(self, rid: int, score: float, matched: str, fuzzy: bool) -> dict:
        r = self.records[rid]
        return {"suggestion": r["query"], "score": round(score, 4), "ctr": round(r["ctr"], 4), "cvr": round(r["cvr"], 4),
                "impressions": int(r["impressions"]), "catalog_hit_count": int(r["catalog_hit_count"]),
                "in_stock_ratio": round(r["in_stock_ratio"], 3), "matched_prefix": matched, "fuzzy": fuzzy}

    def suggest(self, prefix: str, k: int = 8, fuzzy: bool = True) -> list[dict]:
        p = norm_prefix(prefix)
        if not p.strip():
            return []
        node = self._walk(p)
        out = [self._fmt(rid, s, p, False) for s, rid in node.topk[:k]] if node else []
        if fuzzy and len(out) < k:
            fixed = self._fuzzy_prefix(p)
            if fixed:
                n2 = self._walk(fixed)
                have = {o["suggestion"] for o in out}
                if n2:
                    for s, rid in n2.topk:
                        if self.records[rid]["query"] not in have and len(out) < k:
                            out.append(self._fmt(rid, s * 0.999, fixed, True))
        return out[:k]

    def explain_suppressed(self, limit: int = 20) -> list[dict]:
        return [self._fmt(rid, self.records[rid]["score"], "", False) for rid in self.suppressed[:limit]]

    # ---------------- persistence ----------------
    def save(self, path: str | Path) -> None:
        state = {k: v for k, v in self.__dict__.items() if k not in ("_sym", "_psym")}
        import sys
        old = sys.getrecursionlimit(); sys.setrecursionlimit(10000)
        try:
            with open(path, "wb") as f:
                pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        finally:
            sys.setrecursionlimit(old)

    @classmethod
    def load(cls, path: str | Path) -> "PrefixTrie":
        import sys
        sys.setrecursionlimit(10000)
        with open(path, "rb") as f:
            state = pickle.load(f)
        t = cls()
        t.__dict__.update(state)
        t._build_symspell()
        return t
