"""Stage-2 re-ranker: SigLIP cross-modal sigmoid matching + margin/stock business score."""
from __future__ import annotations
import numpy as np
from config.settings import get_settings


class Reranker:
    def __init__(self, siglip=None):
        self.siglip, self.s = siglip, get_settings()

    def rerank(self, meta_rows, cand_vecs: np.ndarray, ann_scores: np.ndarray,
               text_emb: np.ndarray | None = None, w_cross: float | None = None):
        w_cross = self.s.cross_weight_text if w_cross is None else w_cross
        """final = (1-w)*cosine + w*sigmoid_match(text, image) + margin_weight*margin - stock_penalty*oos."""
        n = len(ann_scores)
        if n == 0:
            return np.array([], int), np.array([]), []
        cos = np.asarray(ann_scores, np.float32)
        cross = np.zeros(n, np.float32)
        if text_emb is not None and self.siglip is not None:
            cross = self.siglip.sigmoid_scores(text_emb, cand_vecs).astype(np.float32)
            base = (1 - w_cross) * cos + w_cross * cross
        else:
            base = cos
        margin = meta_rows["margin"].to_numpy(np.float32)
        oos = (~meta_rows["in_stock"].to_numpy(bool)).astype(np.float32)
        final = base + self.s.margin_weight * margin - self.s.stock_penalty * oos
        order = np.argsort(-final)
        parts = [dict(sim=float(cos[i]), cross=float(cross[i]), business=float(self.s.margin_weight * margin[i])) for i in range(n)]
        return order, final[order], [parts[i] for i in order]
