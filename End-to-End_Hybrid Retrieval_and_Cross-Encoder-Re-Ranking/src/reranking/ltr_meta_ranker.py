"""Stage 3b: LightGBM LambdaMART meta-ranker over CE logit + RRF + business signals."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import lightgbm as lgb
from ..config import get_settings
from ..indexing.bm25_index import find_skus

FEATURES = ["ce_logit", "ce_prob", "rrf_score", "bm25_rank_inv", "dense_rank_inv", "exact_sku_match",
            "ctr_30d", "cvr_30d", "profit_margin", "price_ratio_to_query_avg"]


def build_features(query: str, cands: list[dict], docs) -> np.ndarray:
    """cands: dicts with doc_id, rrf_score, bm25_rank, dense_rank, ce_logit, ce_prob. docs: docstore DataFrame."""
    skus = set(find_skus(query)) | {query.strip().lower()}
    rows = docs.loc[[c["doc_id"] for c in cands]]
    avg_price = max(float(rows.price.mean()), 1e-6)
    X = np.zeros((len(cands), len(FEATURES)), dtype=np.float32)
    for i, (c, (_, r)) in enumerate(zip(cands, rows.iterrows())):
        X[i] = [c["ce_logit"], c["ce_prob"], c["rrf_score"],
                1.0 / c["bm25_rank"] if c.get("bm25_rank") else 0.0, 1.0 / c["dense_rank"] if c.get("dense_rank") else 0.0,
                float(str(r.sku).lower() in skus), r.ctr_30d, r.cvr_30d, r.profit_margin, r.price / avg_price]
    return X


class LTRMetaRanker:
    def __init__(self):
        self.model: lgb.Booster | None = None

    def train(self, X_list: list[np.ndarray], y_list: list[np.ndarray], valid=None) -> dict:
        cfg = get_settings().ltr
        X, y = np.vstack(X_list), np.concatenate(y_list).astype(int)
        grp = [len(a) for a in X_list]
        params = dict(objective="lambdarank", n_estimators=cfg["n_estimators"], learning_rate=cfg["learning_rate"],
                      num_leaves=cfg["num_leaves"], min_child_samples=5, subsample=0.9, colsample_bytree=0.9,
                      label_gain=list(range(0, 32)), verbose=-1, n_jobs=-1, random_state=42)
        if cfg.get("device_type", "cpu") == "gpu": params["device_type"] = "gpu"
        try:
            m = lgb.LGBMRanker(**params).fit(X, y, group=grp)
        except Exception:  # GPU build missing -> CPU
            params.pop("device_type", None); m = lgb.LGBMRanker(**params).fit(X, y, group=grp)
        self.model = m.booster_
        imp = dict(zip(FEATURES, self.model.feature_importance("gain").round(2).tolist()))
        return {"n_queries": len(grp), "n_rows": int(len(y)), "feature_gain": imp}

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def save(self, path: Path): self.model.save_model(str(path))

    @staticmethod
    def load(path: Path) -> "LTRMetaRanker":
        r = LTRMetaRanker(); r.model = lgb.Booster(model_file=str(path)); return r
