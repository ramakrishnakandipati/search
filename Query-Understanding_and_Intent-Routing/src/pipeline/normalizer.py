"""Query normalization, offset-preserving tokenization, deterministic price & negation parsing."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from src.config import path

_NUM = r"(\d+(?:[.,]\d+)?)\s*(k\b)?"
_CUR = r"(?:\$|usd\s*|us\$)?\s*"
_UNIT = r"(?:\s*(?:bucks?|dollars?|usd|\$))?"
_AMT = rf"{_CUR}{_NUM}{_UNIT}"

_BETWEEN = re.compile(rf"\b(?:between|from)\s+{_AMT}\s+(?:and|to|-|–)\s+{_AMT}", re.I)
_RANGE_DASH = re.compile(rf"(?<![\w.]){_CUR}{_NUM}\s*(?:-|–|to)\s*{_CUR}{_NUM}{_UNIT}(?!\w)", re.I)
_MAX = re.compile(
    rf"\b(?:under|below|less\s+than|lower\s+than|cheaper\s+than|up\s+to|upto|max(?:imum)?(?:\s+of)?|"
    rf"no\s+more\s+than|at\s+most|within|not\s+more\s+than|not\s+over|budget(?:\s+of)?)\s+{_AMT}", re.I)
_MIN = re.compile(
    rf"\b(?:over|above|more\s+than|greater\s+than|at\s+least|min(?:imum)?(?:\s+of)?|starting\s+(?:at|from)|"
    rf"higher\s+than|from|premium\s+over)\s+{_AMT}", re.I)
_BARE = re.compile(rf"(?<![\w.]){_CUR}{_NUM}\s*(?:bucks?|dollars?|usd)\b|(?<![\w.])\$\s*{_NUM}", re.I)

NEGATION_CUES = ("not", "no", "without", "except", "excluding", "exclude", "non", "never", "avoid", "-")
STOPWORDS = {"for", "a", "an", "the", "in", "on", "with", "and", "or", "of", "to", "at", "that", "is", "me", "my", "some",
             "i", "want", "need", "looking", "find", "show", "please", "something", "good", "best", "cheap", "under",
             "over", "below", "above", "than", "less", "more", "between", "from", "up"}


def _amount(num: str, k: str | None) -> float:
    val = float(num.replace(",", "."))
    return val * 1000 if k else val


@dataclass(frozen=True)
class PriceMatch:
    start: int
    end: int
    constraint: dict[str, float]


def parse_price(text: str) -> PriceMatch | None:
    """Deterministic price parser. Works on a PRICE_EXPR span or the whole query (fallback)."""
    t = text.lower()
    m = _BETWEEN.search(t) or _RANGE_DASH.search(t)
    if m:
        g = [x for x in m.groups()]
        a, b = _amount(g[0], g[1]), _amount(g[2], g[3])
        lo, hi = sorted((a, b))
        return PriceMatch(m.start(), m.end(), {"price_min": lo, "price_max": hi})
    m = _MAX.search(t)
    if m:
        return PriceMatch(m.start(), m.end(), {"price_max": _amount(*m.groups()[:2])})
    m = _MIN.search(t)
    if m:
        return PriceMatch(m.start(), m.end(), {"price_min": _amount(*m.groups()[:2])})
    m = _BARE.search(t)
    if m:
        g = [x for x in m.groups() if x is not None or True]
        nums = [(m.group(1), m.group(2))] if m.group(1) else [(m.group(3), m.group(4))]
        return PriceMatch(m.start(), m.end(), {"price_max": _amount(*nums[0])})
    return None


def negation_target(span_text: str) -> str:
    """'not sleeveless' -> 'sleeveless'; 'no leather' -> 'leather'."""
    toks = span_text.lower().split()
    while toks and toks[0] in NEGATION_CUES:
        toks.pop(0)
    if toks and toks[0] in ("having", "with", "any"):
        toks.pop(0)
    return " ".join(toks).lstrip("-").strip()


def is_negation_cue(word: str) -> bool:
    return word.lower() in NEGATION_CUES


@dataclass
class Word:
    text: str
    start: int
    end: int


@dataclass
class NormalizedQuery:
    original: str
    text: str
    words: list[Word] = field(default_factory=list)

    @property
    def tokens(self) -> list[str]:
        return [w.text for w in self.words]


_PUNCT_TRAIL = ".,;:!?)"
_WORD_RE = re.compile(r"\S+")


class Normalizer:
    def __init__(self, taxonomy_path: str | None = None, spell: bool = True) -> None:
        tax = json.loads(open(taxonomy_path or path("data", "taxonomy.json"), encoding="utf-8").read())
        vocab: set[str] = set()

        def add(s: str) -> None:
            vocab.update(s.lower().split())

        for c, al in tax["colors"].items():
            add(c); [add(a) for a in al]
        for c, al in tax["materials"].items():
            add(c); [add(a) for a in al]
        for c, al in tax["occasions"].items():
            add(c); [add(a) for a in al]
        for a in tax["attributes"]:
            add(a)
        for v in tax["verticals"].values():
            for c, al in v["categories"].items():
                add(c); [add(a) for a in al]
            for b, al in v["brands"].items():
                add(b); [add(a) for a in al]
        vocab |= STOPWORDS | set(NEGATION_CUES) | {"size", "women", "womens", "men", "mens", "kids", "price", "bucks", "dollars"}
        self.vocab = vocab
        self._long_vocab = sorted(w for w in vocab if len(w) >= 5 and w.isalpha())
        self.spell = spell

    def correct(self, word: str) -> str:
        w = word.lower()
        if not self.spell or len(w) < 5 or not w.isalpha() or w in self.vocab:
            return w
        hit = process.extractOne(w, self._long_vocab, scorer=fuzz.ratio, score_cutoff=86)
        if hit and hit[0][0] == w[0] and abs(len(hit[0]) - len(w)) <= 1:
            return hit[0]
        return w

    def normalize(self, query: str) -> NormalizedQuery:
        q = re.sub(r"\s+", " ", query.strip().replace("“", '"').replace("”", '"').replace("’", "'"))
        pieces: list[str] = []
        words: list[Word] = []
        pos = 0
        for m in _WORD_RE.finditer(q):
            tok = m.group(0)
            core = tok.rstrip(_PUNCT_TRAIL) or tok
            core = core.lstrip("(")
            if not core:
                continue
            if "$" in core or any(ch.isdigit() for ch in core):
                fixed = core.lower()
            else:
                fixed = self.correct(core)
            start = pos + (len(pieces) > 0)
            pos = start + len(fixed)
            pieces.append(fixed)
            words.append(Word(fixed, start, pos))
        return NormalizedQuery(original=query, text=" ".join(pieces), words=words)
