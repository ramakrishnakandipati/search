"""Dense text encoder: sentence-transformers on CUDA (FP16) with an offline TF-IDF+SVD fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ..utils.gpu_utils import cuda_available
from ..utils.logger import get_logger

log = get_logger("encoder")


class Encoder:
    """Encode text to L2-normalised float32 vectors.

    Tries ``embedding.model`` then ``embedding.fallback_model`` via sentence-transformers
    (GPU + FP16 when available). If neither can be loaded (offline), falls back to a
    deterministic TF-IDF + TruncatedSVD encoder that must be ``fit`` on the catalog.
    """

    def __init__(self, cfg: dict[str, Any], use_cuda: bool = True):
        self.cfg = cfg["embedding"]
        self.fp16 = bool(cfg["gpu"].get("fp16_encoding", True))
        self.device = "cuda" if use_cuda and cuda_available() else "cpu"
        self.st_model = None
        self.name = ""
        self.tfidf = None
        self.svd = None
        self._load_st()

    def _load_st(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover
            log.warning(f"sentence-transformers unavailable: {exc}")
            return
        for name in (self.cfg["model"], self.cfg["fallback_model"]):
            try:
                m = SentenceTransformer(name, device=self.device)
                if self.fp16 and self.device == "cuda":
                    m = m.half()
                self.st_model, self.name = m, name
                log.info(f"Encoder: {name} on {self.device} fp16={self.fp16 and self.device == 'cuda'}")
                return
            except Exception as exc:
                log.warning(f"could not load {name}: {str(exc).splitlines()[0][:100]}")

    @property
    def dim(self) -> int:
        if self.st_model is not None:
            fn = getattr(self.st_model, "get_embedding_dimension", None) or self.st_model.get_sentence_embedding_dimension
            return int(fn())
        return int(self.cfg["dim_fallback"])

    def fit_fallback(self, texts: list[str]) -> None:
        """Fit the TF-IDF+SVD fallback (no-op when a transformer is loaded)."""
        if self.st_model is not None:
            return
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        mat = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(self.dim, random_state=0).fit(mat)
        self.name = "tfidf-svd"
        log.warning("Encoder: using offline TF-IDF+SVD fallback")

    def encode(self, texts: list[str], batch_size: int = 512) -> np.ndarray:
        """Encode texts to normalised float32 [N, dim]."""
        if self.st_model is not None:
            emb = self.st_model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                       convert_to_numpy=True, show_progress_bar=False)
            return emb.astype(np.float32)
        if self.tfidf is None:
            raise RuntimeError("fallback encoder must be fit() first")
        emb = self.svd.transform(self.tfidf.transform(texts)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        return emb

    def save_fallback(self, path: Path) -> None:
        """Persist the fallback encoder state (and model name) next to the index."""
        joblib.dump({"name": self.name, "tfidf": self.tfidf, "svd": self.svd}, path)

    def load_fallback(self, path: Path) -> None:
        if self.st_model is None and path.exists():
            d = joblib.load(path)
            self.tfidf, self.svd, self.name = d["tfidf"], d["svd"], d["name"]
