"""Sparse lexical retrievers: BM25 (SKU-aware tokens) and GPU SPLADE (learned sparse)."""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Sequence

import numpy as np
import scipy.sparse as sp
import torch
from rank_bm25 import BM25Okapi

from .config import ModelConfig
from .gpu_utils import get_device, run_with_oom_retry, use_fp16
from .tokenizer import tokenize

log = logging.getLogger(__name__)

Hit = tuple[int, float]  # (positional doc index, score)


class BM25Retriever:
    """rank_bm25 scoring over SKU-aware tokens; only docs sharing a token are returned."""

    name = "bm25"

    def __init__(self) -> None:
        self.corpus_tokens: list[list[str]] = []
        self.postings: dict[str, set[int]] = {}
        self._bm25: BM25Okapi | None = None

    def __len__(self) -> int:
        return len(self.corpus_tokens)

    def _refit(self) -> None:
        self._bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None

    def _index_postings(self, start: int) -> None:
        for i in range(start, len(self.corpus_tokens)):
            for t in set(self.corpus_tokens[i]):
                self.postings.setdefault(t, set()).add(i)

    def build(self, texts: Sequence[str]) -> None:
        self.corpus_tokens = [tokenize(t) for t in texts]
        self.postings = {}
        self._index_postings(0)
        self._refit()

    def add(self, texts: Sequence[str]) -> None:
        start = len(self.corpus_tokens)
        self.corpus_tokens.extend(tokenize(t) for t in texts)
        self._index_postings(start)
        self._refit()

    def search(self, query: str, k: int) -> list[Hit]:
        toks = tokenize(query)
        if not toks or self._bm25 is None:
            return []
        cands = sorted(set().union(*(self.postings.get(t, set()) for t in set(toks))))
        if not cands:
            return []
        scores = self._bm25.get_scores(toks)[cands]
        # Okapi idf can go <=0 on tiny corpora; a lexical hit must still count as a hit.
        scores = np.maximum(scores, 1e-6)
        order = np.argsort(-scores)[:k]
        return [(int(cands[i]), float(scores[i])) for i in order]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "bm25_tokens.json").write_text(json.dumps(self.corpus_tokens), encoding="utf-8")

    def load(self, directory: Path) -> None:
        self.corpus_tokens = json.loads((directory / "bm25_tokens.json").read_text(encoding="utf-8"))
        self.postings = {}
        self._index_postings(0)
        self._refit()


class SPLADERetriever:
    """naver/splade-cocondenser-ensembledistil on CUDA FP16 with a vocabulary-space CSR index."""

    name = "splade"

    def __init__(self, cfg: ModelConfig, prefer_gpu: bool = True) -> None:
        self.cfg = cfg
        self.device = get_device(prefer_gpu)
        self.fp16 = use_fp16(self.device, cfg.fp16)
        self._tok = None
        self._model = None
        self._lock = threading.Lock()
        self.matrix: sp.csr_matrix = sp.csr_matrix((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return self.matrix.shape[0]

    # -- model -------------------------------------------------------------------------
    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            from transformers import AutoModelForMaskedLM, AutoTokenizer
            log.info("loading SPLADE %s on %s", self.cfg.splade, self.device)
            self._tok = AutoTokenizer.from_pretrained(self.cfg.splade)
            model = AutoModelForMaskedLM.from_pretrained(self.cfg.splade).to(self.device).eval()
            self._model = model.half() if self.fp16 else model

    @property
    def vocab_size(self) -> int:
        self._ensure_model()
        return int(self._model.config.vocab_size)

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str]) -> torch.Tensor:
        enc = self._tok(texts, padding=True, truncation=True, max_length=self.cfg.max_doc_len,
                        return_tensors="pt").to(self.device)
        logits = self._model(**enc).logits.float()
        act = torch.log1p(torch.relu(logits)) * enc["attention_mask"].unsqueeze(-1)
        vec = act.max(dim=1).values
        # never expand onto special tokens
        for sid in self._tok.all_special_ids:
            vec[:, sid] = 0.0
        return vec

    def encode_dense(self, texts: Sequence[str], batch_size: int | None = None) -> sp.csr_matrix:
        """Encode texts to a (n, vocab) CSR matrix of SPLADE weights."""
        self._ensure_model()
        texts = list(texts)
        if not texts:
            return sp.csr_matrix((0, self.vocab_size), dtype=np.float32)

        def run(bs: int) -> sp.csr_matrix:
            chunks = []
            for i in range(0, len(texts), bs):
                vec = self._encode_batch(texts[i:i + bs]).cpu().numpy()
                vec[vec < 1e-3] = 0.0
                chunks.append(sp.csr_matrix(vec))
            return sp.vstack(chunks, format="csr", dtype=np.float32)

        return run_with_oom_retry(run, batch_size or self.cfg.splade_batch_size)

    # -- index -------------------------------------------------------------------------
    def build(self, texts: Sequence[str]) -> None:
        self.matrix = self.encode_dense(texts)

    def add(self, texts: Sequence[str]) -> None:
        new = self.encode_dense(texts)
        self.matrix = new if self.matrix.shape[0] == 0 else sp.vstack([self.matrix, new], format="csr")

    def search(self, query: str, k: int) -> list[Hit]:
        if not query.strip() or self.matrix.shape[0] == 0:
            return []
        q = self.encode_dense([query])
        scores = np.asarray((self.matrix @ q.T).todense()).ravel()
        pos = np.flatnonzero(scores > 0)
        if pos.size == 0:
            return []
        order = pos[np.argsort(-scores[pos])[:k]]
        return [(int(i), float(scores[i])) for i in order]

    def explain_query(self, text: str, top_n: int = 25) -> list[dict[str, float | str]]:
        """Top expanded vocabulary terms and weights for a query/document string."""
        if not text.strip():
            return []
        self._ensure_model()
        with torch.inference_mode():
            vec = self._encode_batch([text])[0].cpu().numpy()
        idx = np.argsort(-vec)[:top_n]
        toks = self._tok.convert_ids_to_tokens([int(i) for i in idx])
        return [{"token": t, "weight": round(float(vec[i]), 4)} for t, i in zip(toks, idx) if vec[i] > 0]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / "splade_csr.npz", self.matrix)

    def load(self, directory: Path) -> None:
        self.matrix = sp.load_npz(directory / "splade_csr.npz").tocsr()
