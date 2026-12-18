"""Stage 2: point-in-time feature builder shared by offline training and online serving.

``FeatureBuilder.transform`` takes row-aligned arrays (one row per query-item candidate) and returns
a float32 feature matrix. Item statistics are fitted on the TRAIN split only (leave-one-out for train
rows); user/category history is cumulative over strictly earlier queries.
"""
from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from ..retrieval.hybrid_retriever import HybridRetriever
from ..utils.gpu_utils import get_device
from .synthetic_generator import CAT_NAMES, SEGMENTS, exam_prob

PRIOR_CTR = 0.04
PRIOR_N = 20.0

FEATURE_NAMES = [
    # query-item / retrieval
    "bm25", "dense", "rrf", "bm25_rank_log", "dense_rank_log", "cat_match", "brand_match", "attr_match",
    "price_under_cap", "from_session_quota",
    # price / user
    "price", "log_price_to_aov", "abs_log_price_to_aov", "price_to_aov", "discount_pct", "discount_x_affinity",
    "user_aov_log", "price_sensitivity", "price_sens_x_gap", "discount_affinity", "brand_loyalty",
    "user_cat_affinity", "user_fav_brand", "user_cat_hist_ctr", "user_cat_hist_clicks",
    # session
    "session_sim", "session_len", "session_cat_frac", "session_price_ratio", "session_brand_frac",
    # item-level
    "pop_score", "log_pop", "raw_ctr", "debiased_ctr", "item_impr_log", "margin", "in_stock",
] + [f"seg_{s}" for s in SEGMENTS]
POSITION_FEATURE = "display_position"


def _chunked_rowdot(table_a: torch.Tensor, ia: np.ndarray, table_b: torch.Tensor, ib: np.ndarray,
                    chunk: int = 250_000) -> np.ndarray:
    """Row-wise dot of ``table_a[ia]`` and ``table_b[ib]`` on the table device, chunked."""
    out = np.empty(len(ia), dtype=np.float32)
    dev = table_a.device
    for s in range(0, len(ia), chunk):
        a = table_a[torch.from_numpy(ia[s:s + chunk]).to(dev)].float()
        b = table_b[torch.from_numpy(ib[s:s + chunk]).to(dev)].float()
        out[s:s + chunk] = (a * b).sum(1).cpu().numpy()
    return out


def session_vectors(sc: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """L2-normalised mean embedding of the last-5 clicked items per session ([Q,5] idx, -1 = empty -> zeros)."""
    valid = sc >= 0
    vec = np.zeros((len(sc), emb.shape[1]), np.float32)
    for k in range(sc.shape[1]):
        vec += np.where(valid[:, k:k + 1], emb[np.clip(sc[:, k], 0, None)], 0.0)
    vec /= np.maximum(valid.sum(1), 1)[:, None]
    vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
    return vec


class FeatureBuilder:
    """Fits item statistics on train impressions and builds model-ready feature matrices."""

    def __init__(self, cfg: dict[str, Any], items: pd.DataFrame, users: pd.DataFrame, emb: np.ndarray):
        self.cfg = cfg
        self.items, self.users, self.emb = items, users, emb.astype(np.float32)
        self.device = get_device(cfg["gpu"]["use_cuda"])
        self.emb_t = torch.from_numpy(self.emb).to(self.device)
        n = len(items)
        self.item_cat = items["category_id"].to_numpy()
        self.item_brand = items["brand_id"].to_numpy()
        self.item_attr = np.array([a for a in items["attr"]])
        self.price = items["price"].to_numpy(np.float32)
        self.disc = items["discount_pct"].to_numpy(np.float32)
        self.margin = items["margin"].to_numpy(np.float32)
        self.stock = items["stock_qty"].to_numpy()
        self.pop = items["historical_popularity_score"].to_numpy(np.float32)
        self.u_aov = users["aov"].to_numpy(np.float32)
        self.u_ps = users["price_sensitivity"].to_numpy(np.float32)
        self.u_da = users["discount_affinity"].to_numpy(np.float32)
        self.u_bl = users["brand_loyalty"].to_numpy(np.float32)
        rng = np.random.default_rng(7)
        aff = np.stack(users["cat_affinity"].to_numpy()).astype(np.float32)
        # profile affinities are *estimates* - add noise so models cannot read ground truth exactly
        self.u_aff = np.clip(aff + rng.normal(0, 0.03, aff.shape), 0, None).astype(np.float32)
        self.u_fav = np.stack(users["fav_brands"].to_numpy())
        self.u_seg = np.array([SEGMENTS.index(s) for s in users["segment"]])
        self.item_clicks = np.zeros(n); self.item_impr = np.zeros(n); self.item_exam = np.zeros(n)
        self.hist_totals: dict[tuple[int, int], tuple[float, float]] = {}
        self.scaler: StandardScaler | None = None
        self.names = list(FEATURE_NAMES)
        self.attr_names = list(items["attr"].unique())

    # ---- fitting -------------------------------------------------------------------------
    def fit_item_stats(self, imps_train: pd.DataFrame) -> None:
        """Aggregate click / impression / examination-propensity counts per item (train split only)."""
        it = imps_train["item_idx"].to_numpy()
        clk = (imps_train["label"].to_numpy() >= 1).astype(np.float64)
        ex = exam_prob(imps_train["position"].to_numpy())
        n = len(self.items)
        self.item_clicks = np.bincount(it, clk, n)
        self.item_impr = np.bincount(it, minlength=n).astype(np.float64)
        self.item_exam = np.bincount(it, ex, n)

    def fit_user_cat_history(self, queries: pd.DataFrame, imps: pd.DataFrame) -> None:
        """Totals of (user, category) clicks/impressions over the full train log - used at serving time."""
        df = self._user_cat_agg(queries, imps)
        tot = df.groupby(["user_id", "cat"])[["clicks", "impr"]].sum()
        self.hist_totals = {k: (v.clicks, v.impr) for k, v in tot.iterrows()}

    def _user_cat_agg(self, queries: pd.DataFrame, imps: pd.DataFrame) -> pd.DataFrame:
        d = imps[["query_id", "item_idx", "label"]].copy()
        d["cat"] = self.item_cat[d["item_idx"].to_numpy()]
        d["clk"] = (d["label"] >= 1).astype(np.float32)
        g = d.groupby(["query_id", "cat"]).agg(clicks=("clk", "sum"), impr=("clk", "size")).reset_index()
        return g.merge(queries[["query_id", "user_id", "timestamp"]], on="query_id")

    def offline_user_cat_hist(self, queries: pd.DataFrame, imps: pd.DataFrame, rows_q: np.ndarray,
                              rows_item: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Point-in-time user/category history for each row: sums over strictly earlier queries."""
        agg = self._user_cat_agg(queries, imps).sort_values(["user_id", "cat", "timestamp"])
        grp = agg.groupby(["user_id", "cat"])
        agg["pc"] = grp["clicks"].cumsum() - agg["clicks"]
        agg["pi"] = grp["impr"].cumsum() - agg["impr"]
        lookup = agg.set_index(["query_id", "cat"])[["pc", "pi"]]
        key = pd.MultiIndex.from_arrays([rows_q, self.item_cat[rows_item]])
        got = lookup.reindex(key)
        return got["pc"].fillna(0).to_numpy(np.float32), got["pi"].fillna(0).to_numpy(np.float32)

    def online_user_cat_hist(self, user_id: int, rows_item: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cats = self.item_cat[rows_item]
        c = np.array([self.hist_totals.get((user_id, int(k)), (0.0, 0.0))[0] for k in cats], dtype=np.float32)
        i = np.array([self.hist_totals.get((user_id, int(k)), (0.0, 0.0))[1] for k in cats], dtype=np.float32)
        return c, i

    # ---- transform -----------------------------------------------------------------------
    def transform(self, r: dict[str, np.ndarray], loo: bool = False) -> np.ndarray:
        """Build the raw (unscaled) feature matrix.

        ``r`` keys (all length-N, row-aligned): item_idx, user_id, q_row (index into ``q`` arrays),
        bm25, dense, rrf, bm25_rank, dense_rank, from_session, hist_clicks, hist_impr, and for the query
        table (length Q): q_cat, q_brand, q_attr, q_cap, sess_clicks [Q,5]; plus (for loo) label, position.
        """
        it, u, qr = r["item_idx"], r["user_id"], r["q_row"]
        n = len(it)
        f: dict[str, np.ndarray] = {}
        f["bm25"], f["dense"], f["rrf"] = r["bm25"], r["dense"], r["rrf"]
        f["bm25_rank_log"], f["dense_rank_log"] = np.log1p(r["bm25_rank"]), np.log1p(r["dense_rank"])
        icat = self.item_cat[it]
        qcat, qbrand, qattr, qcap = r["q_cat"][qr], r["q_brand"][qr], r["q_attr"][qr], r["q_cap"][qr]
        f["cat_match"] = (icat == qcat).astype(np.float32)
        f["brand_match"] = ((qbrand >= 0) & (self.item_brand[it] == qbrand)).astype(np.float32)
        f["attr_match"] = ((qattr >= 0) & (self.item_attr[it] == np.array(self.attr_names_list())[np.clip(qattr, 0, None)])).astype(np.float32)
        price = self.price[it]
        f["price_under_cap"] = ((qcap > 0) & (price <= qcap)).astype(np.float32)
        f["from_session_quota"] = r["from_session"].astype(np.float32)
        aov = self.u_aov[u]
        gap = np.log(price / aov)
        f["price"], f["log_price_to_aov"], f["abs_log_price_to_aov"] = price, gap, np.abs(gap)
        f["price_to_aov"] = price / aov
        f["discount_pct"] = self.disc[it]
        f["discount_x_affinity"] = self.disc[it] * self.u_da[u]
        f["user_aov_log"] = np.log(aov)
        f["price_sensitivity"] = self.u_ps[u]
        f["price_sens_x_gap"] = self.u_ps[u] * np.abs(gap)
        f["discount_affinity"], f["brand_loyalty"] = self.u_da[u], self.u_bl[u]
        f["user_cat_affinity"] = self.u_aff[u, icat]
        f["user_fav_brand"] = (self.u_fav[u] == self.item_brand[it][:, None]).any(1).astype(np.float32)
        f["user_cat_hist_ctr"] = (r["hist_clicks"] + PRIOR_CTR * PRIOR_N) / (r["hist_impr"] + PRIOR_N)
        f["user_cat_hist_clicks"] = np.log1p(r["hist_clicks"])
        # session
        sc = r["sess_clicks"]                                   # [Q,5] item idx or -1
        valid = sc >= 0
        slen = valid.sum(1)
        mean_vec = session_vectors(sc, self.emb)
        mv_t = torch.from_numpy(mean_vec).to(self.device)
        sim = _chunked_rowdot(self.emb_t, it.astype(np.int64), mv_t, qr.astype(np.int64))
        f["session_sim"] = np.where(slen[qr] > 0, sim, 0.0).astype(np.float32)
        f["session_len"] = slen[qr].astype(np.float32)
        sc_cat = np.where(valid, self.item_cat[np.clip(sc, 0, None)], -1)
        sc_brand = np.where(valid, self.item_brand[np.clip(sc, 0, None)], -1)
        f["session_cat_frac"] = ((sc_cat[qr] == icat[:, None]).sum(1) / np.maximum(slen[qr], 1)).astype(np.float32)
        f["session_brand_frac"] = ((sc_brand[qr] == self.item_brand[it][:, None]).sum(1) / np.maximum(slen[qr], 1)).astype(np.float32)
        sp = np.where(valid, self.price[np.clip(sc, 0, None)], 0).sum(1) / np.maximum(slen, 1)
        f["session_price_ratio"] = np.where(slen[qr] > 0, price / np.maximum(sp[qr], 1), 1.0).astype(np.float32)
        # item-level, debiased popularity
        clicks, impr, exam = self.item_clicks[it].copy(), self.item_impr[it].copy(), self.item_exam[it].copy()
        if loo:  # remove the row's own contribution so train rows do not see their own label
            clicks -= (r["label"] >= 1)
            impr -= 1
            exam -= exam_prob(r["position"])
        f["pop_score"] = self.pop[it]
        f["log_pop"] = np.log(self.pop[it] + 1e-4)
        f["raw_ctr"] = ((clicks + PRIOR_CTR * PRIOR_N) / (impr + PRIOR_N)).astype(np.float32)
        f["debiased_ctr"] = ((clicks + PRIOR_CTR * PRIOR_N * 0.6) / (np.maximum(exam, 0) + PRIOR_N * 0.6)).astype(np.float32)
        f["item_impr_log"] = np.log1p(np.maximum(impr, 0)).astype(np.float32)
        f["margin"] = self.margin[it]
        f["in_stock"] = (self.stock[it] > 0).astype(np.float32)
        for si, s in enumerate(SEGMENTS):
            f[f"seg_{s}"] = (self.u_seg[u] == si).astype(np.float32)
        X = np.empty((n, len(self.names)), dtype=np.float32)
        for j, name in enumerate(self.names):
            X[:, j] = f[name]
        return X

    def attr_names_list(self) -> list[str]:
        from .synthetic_generator import ATTRS
        return ATTRS

    # ---- scaling ----------------------------------------------------------------------------
    def fit_scaler(self, X: np.ndarray) -> None:
        self.scaler = StandardScaler().fit(X)

    def scale(self, X: np.ndarray) -> np.ndarray:
        return self.scaler.transform(X).astype(np.float32)

    def save(self, path) -> None:
        joblib.dump({"scaler": self.scaler, "names": self.names, "item_clicks": self.item_clicks,
                     "item_impr": self.item_impr, "item_exam": self.item_exam, "hist_totals": self.hist_totals}, path)

    def load(self, path) -> None:
        d = joblib.load(path)
        self.scaler, self.names = d["scaler"], d["names"]
        self.item_clicks, self.item_impr, self.item_exam, self.hist_totals = (
            d["item_clicks"], d["item_impr"], d["item_exam"], d["hist_totals"])


def build_query_table(queries: pd.DataFrame, retr: HybridRetriever) -> dict[str, np.ndarray]:
    """Per-query arrays (category/brand/attr/cap, session clicks) via the shared QueryAnalyzer."""
    cats, brands, attrs, caps = [], [], [], []
    for qt in queries["query_text"]:
        s = retr.score_query(qt)
        a = retr.analyzer.analyze(qt, s["q_emb"])
        cats.append(a["category_id"]); brands.append(a["brand_id"]); attrs.append(a["attr_id"]); caps.append(a["price_cap"])
    return {"q_cat": np.array(cats), "q_brand": np.array(brands), "q_attr": np.array(attrs), "q_cap": np.array(caps, np.float32),
            "sess_clicks": np.stack(queries["session_clicks"].to_numpy()).astype(np.int64)}


def build_offline_rows(queries: pd.DataFrame, imps: pd.DataFrame, retr: HybridRetriever,
                       fb: FeatureBuilder, all_queries: pd.DataFrame, all_imps: pd.DataFrame) -> dict[str, np.ndarray]:
    """Assemble row-aligned arrays for the impressions of ``queries`` (a split of the full log)."""
    qtab = build_query_table(queries, retr)
    qpos = {q: i for i, q in enumerate(queries["query_id"])}
    imps = imps[imps["query_id"].isin(qpos)].sort_values(["query_id", "position"], kind="stable").reset_index(drop=True)
    qid = imps["query_id"].to_numpy()
    q_row = np.fromiter((qpos[q] for q in qid), dtype=np.int64, count=len(qid))
    it = imps["item_idx"].to_numpy().astype(np.int64)
    uniq, inv = np.unique(queries["query_text"].to_numpy().astype(str), return_inverse=True)
    code = inv[q_row]
    order = np.argsort(code, kind="stable")
    bounds_c = np.r_[0, np.cumsum(np.bincount(code, minlength=len(uniq)))]
    bm, de, rrf = (np.empty(len(it), np.float32) for _ in range(3))
    br, dr = (np.empty(len(it), np.float32) for _ in range(2))
    for ui, text in enumerate(uniq):
        qs = order[bounds_c[ui]:bounds_c[ui + 1]]
        if len(qs) == 0:
            continue
        s = retr.score_query(text)
        bm[qs], de[qs], rrf[qs] = s["bm25"][it[qs]], s["dense"][it[qs]], s["rrf"][it[qs]]
        br[qs], dr[qs] = s["bm25_rank"][it[qs]], s["dense_rank"][it[qs]]
    hc, hi = fb.offline_user_cat_hist(all_queries, all_imps, qid, it)
    users = queries["user_id"].to_numpy()[q_row]
    rows = {"item_idx": it, "user_id": users, "q_row": q_row, "bm25": bm, "dense": de, "rrf": rrf,
            "bm25_rank": br, "dense_rank": dr, "from_session": np.zeros(len(it), bool),
            "hist_clicks": hc, "hist_impr": hi, "label": imps["label"].to_numpy(), "position": imps["position"].to_numpy(),
            "true_grade": imps["true_grade"].to_numpy(), "true_rel": imps["true_rel"].to_numpy(), "query_id": qid, **qtab}
    return rows
