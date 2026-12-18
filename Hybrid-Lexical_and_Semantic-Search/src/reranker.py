"""Optional stage-2 cross-encoder reranker (BAAI/bge-reranker-large, CUDA FP16)."""
from __future__ import annotations

import logging
import threading
from typing import Sequence

import torch

from .config import ModelConfig
from .gpu_utils import get_device, run_with_oom_retry, use_fp16

log = logging.getLogger(__name__)


class CrossEncoderReranker:
    def __init__(self, cfg: ModelConfig, prefer_gpu: bool = True) -> None:
        self.cfg = cfg
        self.device = get_device(prefer_gpu)
        self.fp16 = use_fp16(self.device, cfg.fp16)
        self._tok = None
        self._model = None
        self._failed = False
        self._lock = threading.Lock()

    @property
    def available(self) -> bool:
        return not self._failed

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if self._failed:
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                from transformers import AutoModelForSequenceClassification, AutoTokenizer
                log.info("loading reranker %s on %s", self.cfg.reranker, self.device)
                self._tok = AutoTokenizer.from_pretrained(self.cfg.reranker)
                model = AutoModelForSequenceClassification.from_pretrained(self.cfg.reranker).to(self.device).eval()
                self._model = model.half() if self.fp16 else model
            except Exception as exc:
                log.warning("reranker unavailable, skipping stage 2: %s", exc)
                self._failed = True
                return False
        return True

    @torch.inference_mode()
    def _score(self, query: str, docs: list[str], batch_size: int) -> list[float]:
        out: list[float] = []
        for i in range(0, len(docs), batch_size):
            enc = self._tok([query] * len(docs[i:i + batch_size]), docs[i:i + batch_size], padding=True,
                            truncation=True, max_length=512, return_tensors="pt").to(self.device)
            out.extend(self._model(**enc).logits.float().view(-1).cpu().tolist())
        return out

    def score(self, query: str, docs: Sequence[str]) -> list[float] | None:
        """Relevance logits per doc, or None when the reranker cannot run."""
        docs = list(docs)
        if not docs or not query.strip() or not self._ensure_model():
            return None
        return run_with_oom_retry(lambda bs: self._score(query, docs, bs), self.cfg.rerank_batch_size)
