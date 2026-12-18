"""Test fixtures: tiny deterministic stand-ins for the GPU models so tests need no downloads."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_settings  # noqa: E402
from src.pipeline import HybridSearchPipeline  # noqa: E402
from src.tokenizer import tokenize  # noqa: E402

DIM = 128


def _vec(text: str) -> np.ndarray:
    v = np.zeros(DIM, dtype=np.float32)
    for t in tokenize(text):
        h = int(hashlib.md5(t.encode()).hexdigest(), 16)
        v[h % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class _Enc:
    def _ensure_model(self) -> None:
        pass


class FakeDense:
    name = "dense"

    def __init__(self) -> None:
        self.encoder = _Enc()
        self.faiss_index = None
        self.vecs = np.zeros((0, DIM), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.vecs)

    def build(self, texts):
        self.vecs = np.zeros((0, DIM), dtype=np.float32)
        self.add(texts)

    def add(self, texts):
        self.vecs = np.vstack([self.vecs, *[_vec(t)[None] for t in texts]]) if len(texts) else self.vecs

    def search(self, q, k):
        if not q.strip() or not len(self.vecs):
            return []
        s = self.vecs @ _vec(q)
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order]

    def save(self, d):
        np.save(Path(d) / "fake_dense.npy", self.vecs)

    def load(self, d):
        self.vecs = np.load(Path(d) / "fake_dense.npy")


class FakeSplade:
    name = "splade"

    def __init__(self) -> None:
        self.rows: list[dict[str, float]] = []

    def __len__(self) -> int:
        return len(self.rows)

    def _enc(self, t):
        out: dict[str, float] = {}
        for tok in tokenize(t):
            out[tok] = out.get(tok, 0) + 1.0
        return out

    def build(self, texts):
        self.rows = [self._enc(t) for t in texts]

    def add(self, texts):
        self.rows.extend(self._enc(t) for t in texts)

    def search(self, q, k):
        qe = self._enc(q)
        sc = [(i, sum(w * r.get(t, 0) for t, w in qe.items())) for i, r in enumerate(self.rows)]
        sc = sorted([x for x in sc if x[1] > 0], key=lambda x: -x[1])
        return sc[:k]

    def explain_query(self, text, top_n=25):
        return [{"token": t, "weight": w} for t, w in list(self._enc(text).items())[:top_n]]

    def save(self, d):
        (Path(d) / "fake_splade.json").write_text(json.dumps(self.rows))

    def _ensure_model(self):
        pass


class FakeReranker:
    available = True

    def score(self, query, docs):
        q = set(tokenize(query))
        return [float(len(q & set(tokenize(d)))) for d in docs]


DOCS = [
    {"doc_id": "a", "sku": "PRT-4092-B", "brand": "Vexilon", "category": "hydraulics",
     "title": "Vexilon Hydraulic Seal Kit PRT-4092-B", "description": "Repair kit that stops oil leaks."},
    {"doc_id": "b", "sku": "PRT-4092-A", "brand": "Vexilon", "category": "hydraulics",
     "title": "Vexilon Hydraulic Seal Kit PRT-4092-A", "description": "Repair kit that stops oil leaks."},
    {"doc_id": "c", "sku": "XJ900-REV2", "brand": "Krova", "category": "motion",
     "title": "Krova Servo Motor XJ900-REV2", "description": "Brushless motor with encoder feedback."},
    {"doc_id": "d", "sku": "KRV-TR1001", "brand": "Krova", "category": "outdoor",
     "title": "Krova Trail Running Shoes", "description": "Lugged outsole grips wet dirt and muddy paths."},
    {"doc_id": "e", "sku": "NOR-ST2002", "brand": "Norrlandia", "category": "outdoor",
     "title": "Norrlandia Ultralight Backpacking Stove", "description": "Tiny burner to cook meals on hikes."},
    {"doc_id": "f", "sku": "APX-YM3003", "brand": "Apex", "category": "fitness",
     "title": "Apex Yoga Mat", "description": "Non-slip cushioned surface for floor exercises."},
]


class SubPipeline(HybridSearchPipeline):
    """Pipeline whose save/load also round-trip the fake splade rows."""

    def save(self, directory=None):
        d = super().save(directory)
        self.splade.save(d)
        self.dense.save(d)
        return d

    def load(self, directory=None, warmup=False):
        d = Path(directory) if directory else self.index_dir
        info = super().load(d, warmup)
        if (d / "fake_dense.npy").exists():
            self.dense.load(d)
        p = d / "fake_splade.json"
        if p.exists():
            self.splade.rows = json.loads(p.read_text())
        return info


@pytest.fixture()
def settings(tmp_path):
    s = load_settings()
    s.paths.index_dir = str(tmp_path / "idx")
    s.paths.metrics_dir = str(tmp_path / "metrics")
    s.paths.plots_dir = str(tmp_path / "plots")
    s.paths.log_dir = str(tmp_path / "logs")
    return s


@pytest.fixture()
def pipeline(settings):
    p = SubPipeline(settings, dense=FakeDense(), splade=FakeSplade(), reranker=FakeReranker())
    p.build(DOCS)
    return p
