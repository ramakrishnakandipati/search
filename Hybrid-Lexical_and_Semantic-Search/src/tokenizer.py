"""Part-number / SKU aware lexical tokenizer.

``PRT-4092-B`` is indexed as ``prt-4092-b`` (hyphenated), ``prt4092b`` (stripped)
and its alphanumeric parts, so both spellings of a code match each other.
"""
from __future__ import annotations

import re
from typing import Iterable

_RUN = re.compile(r"[a-z0-9]+(?:[-_/.][a-z0-9]+)*")
_SEP = re.compile(r"[-_/.]")
_STOP = frozenset(
    "a an and are as at be but by for from in into is it of on or that the this to with".split()
)


def _is_code(tok: str) -> bool:
    """True if tok mixes letters and digits and is at least 4 chars (sans separators)."""
    bare = _SEP.sub("", tok)
    return len(bare) >= 4 and any(c.isdigit() for c in bare) and any(c.isalpha() for c in bare)


def tokenize(text: str) -> list[str]:
    """Lexical tokens for BM25 (duplicates kept for term-frequency)."""
    out: list[str] = []
    for run in _RUN.findall((text or "").lower()):
        if _SEP.search(run):
            hyph = _SEP.sub("-", run)
            bare = _SEP.sub("", run)
            out.append(hyph)
            if bare != hyph:
                out.append(bare)
            out.extend(p for p in hyph.split("-") if (len(p) >= 2 or p.isdigit()) and p not in _STOP)
        elif run not in _STOP:
            out.append(run)
    return out


def tokenize_unique(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for t in tokenize(text):
        seen.setdefault(t, None)
    return list(seen)


def extract_codes(text: str) -> list[str]:
    """Distinct SKU/part-number-like runs found in text (normalised, lowercase)."""
    codes: dict[str, None] = {}
    for run in _RUN.findall((text or "").lower()):
        if _is_code(run):
            codes.setdefault(_SEP.sub("-", run), None)
    return list(codes)


def is_sku_like(text: str) -> bool:
    return bool(extract_codes(text))


def matched_tokens(query: str, doc_text: str) -> list[str]:
    """Query tokens that also occur in the document (excluding trivially short parts)."""
    doc = set(tokenize(doc_text))
    return [t for t in tokenize_unique(query) if t in doc and (len(t) > 2 or t.isdigit())]


def explain_tokens(text: str) -> list[dict[str, str]]:
    """Per-run breakdown used by the UI token inspector."""
    rows = []
    for run in _RUN.findall((text or "").lower()):
        rows.append({
            "input": run,
            "is_code": str(_is_code(run)),
            "tokens": ", ".join(tokenize(run)) or "(stop word)",
        })
    return rows


def join_fields(parts: Iterable[str]) -> str:
    return " ".join(p for p in parts if p)
