"""Stage 3b: LightGBM LambdaMART with GPU (OpenCL) attempt and automatic multi-core CPU fallback."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from ..evaluation.metrics import group_bounds
from ..utils.gpu_utils import lightgbm_device
from ..utils.logger import get_logger

log = get_logger("lgbm")


class LGBMRankerModel:
    """LightGBM ``lambdarank`` wrapper."""

    def __init__(self, cfg: dict[str, Any]):
        self.p = cfg["models"]["lgbm"]
        self.device = lightgbm_device(cfg["gpu"]["lightgbm_try_gpu"])
        self.model: lgb.Booster | None = None
        self.feature_names: list[str] = []
        self.best_iteration = 0

    @staticmethod
    def _groups(qid: np.ndarray) -> np.ndarray:
        return np.diff(group_bounds(qid))

    def fit(self, X, y, qid, Xv, yv, qidv, feature_names: list[str]) -> "LGBMRankerModel":
        """Train with early stopping on validation NDCG@10."""
        self.feature_names = feature_names
        params = dict(objective="lambdarank", metric="ndcg", eval_at=[10], learning_rate=self.p["learning_rate"],
                      num_leaves=self.p["num_leaves"], bagging_fraction=self.p["subsample"], bagging_freq=1,
                      feature_fraction=self.p["colsample_bytree"], device_type=self.device, verbose=-1,
                      num_threads=os.cpu_count() or 4, seed=42, lambdarank_truncation_level=30)
        dtr = lgb.Dataset(X, y, group=self._groups(qid), feature_name=feature_names)
        dva = lgb.Dataset(Xv, yv, group=self._groups(qidv), reference=dtr)
        self.model = lgb.train(params, dtr, num_boost_round=self.p["n_estimators"], valid_sets=[dva],
                               callbacks=[lgb.early_stopping(self.p["early_stopping_rounds"], verbose=False)])
        self.best_iteration = self.model.best_iteration
        score = self.model.best_score["valid_0"]["ndcg@10"]
        log.info(f"LightGBM trained on device={self.device}, best_iteration={self.best_iteration}, val ndcg@10={score:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, num_iteration=self.best_iteration or None)

    def importances(self) -> dict[str, float]:
        """Gain importances keyed by feature name."""
        g = self.model.feature_importance(importance_type="gain")
        return {n: float(v) for n, v in zip(self.feature_names, g)}

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """TreeSHAP values [N, F] (bias column dropped)."""
        return self.model.predict(X, pred_contrib=True, num_iteration=self.best_iteration or None)[:, :-1]

    def save(self, path: Path) -> None:
        self.model.save_model(str(path))

    def load(self, path: Path, feature_names: list[str]) -> "LGBMRankerModel":
        self.model = lgb.Booster(model_file=str(path))
        self.feature_names = feature_names
        self.best_iteration = 0
        return self
