"""Maps raw entity strings ("crimson", "maxi") to canonical catalog values.

Cascade: exact alias -> longest-alias containment -> fuzzy (rapidfuzz) -> char-n-gram TF-IDF cosine.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rapidfuzz import fuzz, process
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import load_config, path

ENTITY_TYPES = ("category", "color", "material", "occasion", "brand", "attribute")


@dataclass(frozen=True)
class GroundMatch:
    etype: str
    canonical: str
    score: float          # 0..1
    method: str           # exact | contains | fuzzy | cosine
    vertical: str | None = None


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9$ ]+", " ", s.lower().replace("-", " ")).strip()


class TaxonomyGrounder:
    def __init__(self, taxonomy_path: str | None = None, fuzzy_threshold: float | None = None,
                 cosine_threshold: float = 0.80) -> None:
        self.tax = json.loads(open(taxonomy_path or path("data", "taxonomy.json"), encoding="utf-8").read())
        self.fuzzy_threshold = fuzzy_threshold if fuzzy_threshold is not None else load_config()["router"]["ground_fuzzy_threshold"]
        self.cosine_threshold = cosine_threshold
        # etype -> alias -> (canonical, vertical)
        self.index: dict[str, dict[str, tuple[str, str | None]]] = {t: {} for t in ENTITY_TYPES}
        self._build()
        self._vec: dict[str, tuple[TfidfVectorizer, np.ndarray, list[str]]] = {}
        for t, idx in self.index.items():
            aliases = list(idx)
            if not aliases:
                continue
            v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit(aliases)
            self._vec[t] = (v, v.transform(aliases), aliases)

    def _add(self, etype: str, canonical: str, aliases: Iterable[str], vertical: str | None = None) -> None:
        for a in {canonical, *aliases}:
            self.index[etype].setdefault(_norm(a), (canonical, vertical))

    def _build(self) -> None:
        for c, al in self.tax["colors"].items():
            self._add("color", c, al)
        for c, al in self.tax["materials"].items():
            self._add("material", c, al)
        for c, al in self.tax["occasions"].items():
            self._add("occasion", c, al)
        for a in self.tax["attributes"]:
            self._add("attribute", a, [])
        for vname, v in self.tax["verticals"].items():
            for c, al in v["categories"].items():
                self._add("category", c, al, vname)
            for b, al in v["brands"].items():
                self._add("brand", b, al, vname)

    # ------------------------------------------------------------------ grounding
    def ground(self, text: str, etype: str) -> GroundMatch | None:
        q = _norm(text)
        idx = self.index[etype]
        if not q:
            return None
        if q in idx:
            c, v = idx[q]
            return GroundMatch(etype, c, 1.0, "exact", v)
        # longest alias contained as whole-word sequence ("trail running shoes" -> "running shoes")
        padded = f" {q} "
        best = max((a for a in idx if f" {a} " in padded), key=len, default=None)
        if best:
            c, v = idx[best]
            return GroundMatch(etype, c, 0.95, "contains", v)
        hit = process.extractOne(q, list(idx), scorer=fuzz.ratio, score_cutoff=self.fuzzy_threshold)
        if hit:
            c, v = idx[hit[0]]
            return GroundMatch(etype, c, hit[1] / 100.0, "fuzzy", v)
        if len(q) >= 7:  # long words tolerate more edits ("headfones" -> "headphones"), anchored on the first letter
            hit = process.extractOne(q, [a for a in idx if a[:1] == q[:1]], scorer=fuzz.ratio, score_cutoff=80)
            if hit:
                c, v = idx[hit[0]]
                return GroundMatch(etype, c, hit[1] / 100.0, "fuzzy", v)
        if etype in self._vec:
            vec, mat, aliases = self._vec[etype]
            sims = (vec.transform([q]) @ mat.T).toarray()[0]
            i = int(sims.argmax())
            if sims[i] >= self.cosine_threshold:
                c, v = idx[aliases[i]]
                return GroundMatch(etype, c, float(sims[i]), "cosine", v)
        return None

    def ground_any(self, text: str, order: tuple[str, ...] = ("attribute", "color", "material", "brand", "category", "occasion")) -> GroundMatch | None:
        """Type-agnostic grounding (used for negation targets). Prefers exact matches, then best score."""
        matches = [m for t in order if (m := self.ground(text, t))]
        if not matches:
            return None
        return max(matches, key=lambda m: (m.method == "exact", m.score))

    def vertical_of(self, category: str) -> str | None:
        for vname, v in self.tax["verticals"].items():
            if category in v["categories"]:
                return vname
        return None

    def ranker_for(self, vertical: str) -> str:
        return self.tax["verticals"].get(vertical, self.tax["verticals"]["general_fallback"])["ranker"]
