"""Stage 3a: XGBoost LTR on CUDA (rank:ndcg / rank:pairwise, tree_method=hist)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from ..evaluation.metrics import group_bounds
from ..utils.gpu_utils import cuda_available
from ..utils.logger import get_logger

log = get_logger("xgb")


def _qid(qids: np.ndarray) -> np.ndarray:
    return qids


class XGBRankerModel:
    """Thin wrapper around ``xgboost.XGBRanker`` with ``device='cuda'`` and CPU fallback."""

    def __init__(self, cfg: dict[str, Any]):
        self.p = cfg["models"]["xgb"]
        self.device = "cuda" if cuda_available() and cfg["gpu"]["use_cuda"] else "cpu"
        self.model: xgb.XGBRanker | None = None
        self.feature_names: list[str] = []

    def fit(self, X, y, qid, Xv, yv, qidv, feature_names: list[str]) -> "XGBRankerModel":
        """Train with early stopping on validation NDCG@10."""
        self.feature_names = feature_names
        self.model = xgb.XGBRanker(
            objective=self.p["objective"], tree_method="hist", device=self.device,
            n_estimators=self.p["n_estimators"], learning_rate=self.p["learning_rate"],
            max_depth=self.p["max_depth"], subsample=self.p["subsample"], colsample_bytree=self.p["colsample_bytree"],
            eval_metric="ndcg@10", early_stopping_rounds=self.p["early_stopping_rounds"], random_state=42,
            lambdarank_pair_method="topk" if self.p["objective"] == "rank:ndcg" else "mean",
            lambdarank_num_pair_per_sample=8 if self.p["objective"] == "rank:ndcg" else 1,
        )
        self.model.fit(X, y, qid=qid, eval_set=[(Xv, yv)], eval_qid=[qidv], verbose=False)
        log.info(f"XGBoost trained on device={self.device}, best_iteration={self.model.best_iteration}, "
                 f"val ndcg@10={self.model.best_score:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def importances(self) -> dict[str, float]:
        """Gain importances keyed by feature name."""
        gain = self.model.get_booster().get_score(importance_type="gain")
        return {self.feature_names[int(k[1:])] if k.startswith("f") and k[1:].isdigit() else k: float(v) for k, v in gain.items()}

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """TreeSHAP values [N, F] from the booster (last column = bias dropped)."""
        c = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return c[:, :-1]

    def save(self, path: Path) -> None:
        self.model.save_model(str(path))

    def load(self, path: Path, feature_names: list[str]) -> "XGBRankerModel":
        self.model = xgb.XGBRanker()
        self.model.load_model(str(path))
        self.feature_names = feature_names
        return self
