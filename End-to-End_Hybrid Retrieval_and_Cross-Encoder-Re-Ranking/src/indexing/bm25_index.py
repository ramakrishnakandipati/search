"""SKU-preserving tokenizer + persisted BM25Okapi."""
from __future__ import annotations
import pickle, re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

SKU_RE = re.compile(r"[A-Za-z]{1,6}(?:-?[A-Za-z0-9]+)*-?\d{2,}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)*")
WORD_RE = re.compile(r"[a-z0-9]+")
STOP = {"the", "a", "an", "for", "and", "of", "with", "to", "in", "under"}


def find_skus(text: str) -> list[str]:
    return [m.group(0).lower() for m in SKU_RE.finditer(text) if "-" in m.group(0)]


def tokenize(text: str) -> list[str]:
    """Lowercased word tokens, plus each full SKU kept intact (e.g. 'rtx-5090-oc') alongside its parts."""
    toks = [w for w in WORD_RE.findall(text.lower()) if w not in STOP]
    for sku in find_skus(text):
        toks.append(sku)
        for part in sku.split("-"):
            toks.extend(p for p in re.findall(r"[a-z]+|\d+", part) if p)
    return toks


class BM25Index:
    def __init__(self):
        self.bm25: BM25Okapi | None = None
        self.n = 0

    def build(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        self.n = len(texts)
        return self

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)

    def search(self, query: str, k: int, allow: np.ndarray | None = None) -> list[tuple[int, float]]:
        s = self.scores(query)
        if allow is not None:
            s = np.where(allow, s, -np.inf)
        idx = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in idx if np.isfinite(s[i]) and s[i] > 0]

    def save(self, path: Path):
        with open(path, "wb") as f: pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "BM25Index":
        with open(path, "rb") as f: return pickle.load(f)
