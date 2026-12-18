"""Shared fixtures: a tiny deterministic dataset with a hashing encoder (no model downloads)."""
from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import synthetic_generator as sg  # noqa: E402
from src.data.feature_pipeline import FeatureBuilder, build_offline_rows  # noqa: E402
from src.retrieval.hybrid_retriever import HybridRetriever, tokenize  # noqa: E402
from src.utils.config import load_config  # noqa: E402


class HashEncoder:
    """Deterministic bag-of-words hashing encoder with the Encoder interface."""
    name = "hash-test"
    dim = 64

    def fit_fallback(self, texts): ...
    def save_fallback(self, p): ...

    def encode(self, texts, batch_size=0):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


@pytest.fixture(scope="session")
def cfg():
    c = load_config(small=True)
    c["data"].update(n_items=600, n_users=150, n_queries=700)
    c["models"]["xgb"].update(n_estimators=40)
    c["models"]["lgbm"].update(n_estimators=40)
    c["models"]["dcn"].update(epochs=3)
    c["funnel"].update(retrieve_k=100, rank_k=30, session_quota=10)
    return c


@pytest.fixture(scope="session")
def world(cfg):
    """items/users/emb/queries/impressions + retriever + feature builder + split rows."""
    rng = np.random.default_rng(0)
    enc = HashEncoder()
    items, users = sg.generate_items(cfg, rng), sg.generate_users(cfg, rng)
    emb = enc.encode((items["title"] + ". " + items["description"]).tolist())
    q, imps = sg._simulate_logs(cfg, items, users, emb, rng)
    q = sg.assign_splits(q, cfg)
    sg.check_no_leakage(q)
    retr = HybridRetriever(cfg, items, emb, enc)
    fb = FeatureBuilder(cfg, items, users, emb)
    trq = q[q.split == "train"]
    tri = imps[imps.query_id.isin(trq.query_id)]
    fb.fit_item_stats(tri)
    fb.fit_user_cat_history(trq, tri)
    S = {}
    for n in ("train", "val", "test"):
        qs = q[q.split == n].reset_index(drop=True)
        rows = build_offline_rows(qs, imps, retr, fb, q, imps)
        S[n] = {"q": qs, "rows": rows, "X": fb.transform(rows, loo=(n == "train"))}
    fb.fit_scaler(S["train"]["X"])
    return dict(cfg=cfg, items=items, users=users, emb=emb, queries=q, imps=imps, retr=retr, fb=fb, S=S)
