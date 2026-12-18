"""Synthetic e-commerce catalog, user personas and biased search logs.

The generator has a *known hidden relevance function* (price fit, category/brand affinity,
discount affinity, session intent) so personalization is learnable, while the logged
display order is popularity-driven and clicks follow ``P(click)=P(examine|pos)*P(rel)``.
That reproduces popularity bias and position bias in the training labels.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..retrieval.encoder import Encoder
from ..utils.config import path
from ..utils.logger import get_logger
from ..utils.seed import seed_everything

log = get_logger("datagen")

# category -> (nouns, base price, price spread)
CATEGORIES: dict[str, tuple[list[str], float, float]] = {
    "footwear": (["shoes", "sneakers", "boots"], 90, 0.55),
    "laptops": (["laptop", "notebook", "ultrabook"], 650, 0.45),
    "smartphones": (["smartphone", "phone", "mobile"], 420, 0.5),
    "headphones": (["headphones", "earbuds", "headset"], 110, 0.6),
    "watches": (["watch", "smartwatch", "chronograph"], 180, 0.7),
    "backpacks": (["backpack", "rucksack", "daypack"], 60, 0.5),
    "jackets": (["jacket", "coat", "parka"], 120, 0.55),
    "sofas": (["sofa", "couch", "loveseat"], 480, 0.45),
    "cameras": (["camera", "mirrorless", "camcorder"], 520, 0.55),
    "cookware": (["cookware", "skillet", "saucepan"], 55, 0.55),
    "fitness": (["dumbbells", "treadmill", "yoga-mat"], 75, 0.7),
    "sunglasses": (["sunglasses", "shades", "eyewear"], 70, 0.65),
}
CAT_NAMES = list(CATEGORIES)
ATTRS = ["lightweight", "premium", "waterproof", "wireless", "compact", "classic", "ergonomic",
         "durable", "stylish", "sport", "eco", "smart", "vintage", "pro", "essential", "ultra"]
BRAND_STEMS = ["Aero", "Nova", "Vertex", "Zenith", "Orbit", "Pulse", "Atlas", "Helix", "Lumen", "Quanta",
               "Strata", "Ember", "Tidal", "Cobalt", "Summit", "Vireo", "Kairo", "Delta", "Mosaic", "Onyx",
               "Brio", "Cirro", "Dusk", "Echo", "Fable", "Glyph", "Halo", "Ivory", "Jolt", "Kite",
               "Luma", "Mesa", "Nimbus", "Opal", "Prism", "Quill", "Rune", "Sable", "Terra", "Umbra"]
SEGMENTS = ["budget_hunter", "luxury_buyer", "brand_loyalist", "deal_seeker", "category_specialist"]
# segment params: aov range, price_sensitivity range, discount affinity range, brand loyalty range
SEG_PARAMS = {
    "budget_hunter": ((35, 95), (1.0, 1.5), (0.3, 0.7), (0.0, 0.3)),
    "luxury_buyer": ((380, 720), (0.25, 0.5), (0.0, 0.2), (0.1, 0.5)),
    "brand_loyalist": ((100, 320), (0.5, 0.9), (0.1, 0.4), (0.8, 1.0)),
    "deal_seeker": ((80, 260), (0.6, 1.0), (0.8, 1.0), (0.0, 0.3)),
    "category_specialist": ((100, 420), (0.5, 0.9), (0.2, 0.5), (0.1, 0.4)),
}


def exam_prob(position: np.ndarray) -> np.ndarray:
    """Examination propensity P(examine | position) used both to simulate and to debias (1-indexed)."""
    return 1.0 / np.log2(np.asarray(position, dtype=np.float64) + 1.0) ** 1.3


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_items(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Create the SKU catalog with heavy-tailed popularity."""
    n = cfg["data"]["n_items"]
    n_brands = len(BRAND_STEMS)
    cats = rng.choice(len(CAT_NAMES), size=n)
    brands = rng.integers(0, n_brands, size=n)
    # brand tier shifts price (premium brands cost more)
    brand_tier = rng.normal(0, 0.35, n_brands)
    base = np.array([CATEGORIES[c][1] for c in CAT_NAMES])
    spread = np.array([CATEGORIES[c][2] for c in CAT_NAMES])
    price = base[cats] * np.exp(rng.normal(0, 1, n) * spread[cats] + brand_tier[brands])
    price = np.clip(price, 10, 800).round(2)
    attr = rng.integers(0, len(ATTRS), n)
    noun = np.array([CATEGORIES[CAT_NAMES[c]][0][rng.integers(0, 3)] for c in cats])
    quality = rng.normal(0, 1, n)
    pop = (rng.pareto(1.15, n) + 1.0) * np.exp(0.25 * quality)          # heavy tail
    pop = pop / pop.max()
    discount = np.where(rng.random(n) < 0.45, rng.uniform(0.05, 0.5, n), 0.0).round(3)
    margin = np.clip(rng.normal(0.28, 0.1, n) + 0.05 * brand_tier[brands], 0.03, 0.6).round(3)
    stock = np.where(rng.random(n) < 0.04, 0, rng.integers(1, 400, n))
    brand_names = np.array([f"{b}" for b in BRAND_STEMS])
    title = [f"{brand_names[b]} {ATTRS[a]} {nn}" for b, a, nn in zip(brands, attr, noun)]
    desc = [f"{t.title()} - {CAT_NAMES[c]} item by {brand_names[b]}. {ATTRS[a].capitalize()} design, "
            f"priced at ${p:.0f}" + (f", {int(d * 100)}% off." if d > 0 else ".")
            for t, c, b, a, p, d in zip(title, cats, brands, attr, price, discount)]
    return pd.DataFrame({
        "item_idx": np.arange(n), "sku": [f"SKU{i:05d}" for i in range(n)], "title": title, "description": desc,
        "category": [CAT_NAMES[c] for c in cats], "category_id": cats, "brand": brand_names[brands],
        "brand_id": brands, "attr": [ATTRS[a] for a in attr], "noun": noun, "price": price,
        "discount_pct": discount, "margin": margin, "stock_qty": stock,
        "historical_popularity_score": pop.astype(np.float32), "quality": quality.astype(np.float32),
    })


def generate_users(cfg: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    """Create user personas with AOV, category affinities and behavioural parameters."""
    n = cfg["data"]["n_users"]
    n_cat, n_brand = len(CAT_NAMES), len(BRAND_STEMS)
    seg_idx = rng.integers(0, len(SEGMENTS), n)
    rows = []
    for u in range(n):
        seg = SEGMENTS[seg_idx[u]]
        (a0, a1), (p0, p1), (d0, d1), (b0, b1) = SEG_PARAMS[seg]
        aov = float(np.exp(rng.uniform(np.log(a0), np.log(a1))))
        conc = 0.12 if seg == "category_specialist" else 0.8
        aff = rng.dirichlet(np.full(n_cat, conc))
        if seg == "category_specialist":
            aff = 0.85 * np.eye(n_cat)[rng.integers(0, n_cat)] + 0.15 * aff
        fav = rng.choice(n_brand, size=3, replace=False)
        rows.append({
            "user_id": u, "segment": seg, "aov": round(aov, 2),
            "price_sensitivity": rng.uniform(p0, p1), "discount_affinity": rng.uniform(d0, d1),
            "brand_loyalty": rng.uniform(b0, b1), "fav_brands": fav.tolist(), "cat_affinity": aff.astype(np.float32).tolist(),
            "pref_category": CAT_NAMES[int(aff.argmax())],
        })
    return pd.DataFrame(rows)


def hidden_logit(cand: np.ndarray, intent: int, aov: float, ps: float, da: float, bl: float, aff: np.ndarray,
                 fav: np.ndarray, s_sim_c: np.ndarray, cat_id: np.ndarray, brand_id: np.ndarray, price: np.ndarray,
                 disc: np.ndarray, quality: np.ndarray) -> np.ndarray:
    """Noise-free hidden relevance logit used by the simulator (also usable as an oracle judge)."""
    return (-5.2
            + 3.3 * (cat_id[cand] == intent)
            + 1.8 * bl * np.isin(brand_id[cand], fav)
            + 2.0 * aff[cat_id[cand]]
            - 1.7 * ps * np.abs(np.log(price[cand] / aov))
            + 2.6 * da * disc[cand]
            + 1.5 * np.clip(s_sim_c, -2, 3)
            + 0.45 * quality[cand])


def _simulate_logs(cfg: dict[str, Any], items: pd.DataFrame, users: pd.DataFrame, emb: np.ndarray,
                   rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate sessions/queries and biased impression logs. Returns (queries, impressions)."""
    dc = cfg["data"]
    nq = dc["n_queries"]
    n_items = len(items)
    cat_id = items["category_id"].to_numpy()
    brand_id = items["brand_id"].to_numpy()
    price = items["price"].to_numpy()
    disc = items["discount_pct"].to_numpy()
    pop = items["historical_popularity_score"].to_numpy().astype(np.float64)
    quality = items["quality"].to_numpy()
    by_cat = [np.where(cat_id == c)[0] for c in range(len(CAT_NAMES))]
    pop_p = pop ** 0.7
    pop_p /= pop_p.sum()
    cat_pop_p = [pop_p[ix] / pop_p[ix].sum() for ix in by_cat]

    u_aov = users["aov"].to_numpy()
    u_ps = users["price_sensitivity"].to_numpy()
    u_da = users["discount_affinity"].to_numpy()
    u_bl = users["brand_loyalty"].to_numpy()
    u_aff = np.stack(users["cat_affinity"].to_numpy())
    u_fav = np.stack(users["fav_brands"].to_numpy())

    user_ids = rng.integers(0, len(users), nq)
    ts = np.sort(rng.uniform(0, 30 * 24 * 3600, nq))      # 30 days, queries sorted by time
    q_rows, imp_chunks = [], []
    for qid in range(nq):
        u = user_ids[qid]
        intent = rng.choice(len(CAT_NAMES), p=u_aff[u] / u_aff[u].sum())
        drift = rng.random() < dc["drift_prob"]
        prev_cat = rng.choice(len(CAT_NAMES), p=u_aff[u] / u_aff[u].sum()) if drift else intent
        n_hist = int(rng.choice([0, 1, 2, 3, 4, 5], p=[0.2, 0.15, 0.15, 0.15, 0.15, 0.2]))
        hist: list[int] = []
        for k in range(n_hist):
            c = prev_cat if (drift and k < n_hist - 2) else intent
            pool = by_cat[c]
            # session taste: prefer items near user's price/brand taste
            w = np.exp(-u_ps[u] * np.abs(np.log(price[pool] / u_aov[u])))
            hist.append(int(rng.choice(pool, p=w / w.sum())))
        hist5 = hist[-5:]
        sess_vec = emb[hist5].mean(0) if hist5 else None
        # query text
        noun = rng.choice(CATEGORIES[CAT_NAMES[intent]][0])
        style = rng.random()
        if style < 0.35:
            qtext = noun
        elif style < 0.65:
            qtext = f"{rng.choice(ATTRS)} {noun}"
        elif style < 0.85:
            qtext = f"{BRAND_STEMS[rng.choice(u_fav[u])] if rng.random() < 0.6 else rng.choice(BRAND_STEMS)} {noun}"
        else:
            qtext = f"{rng.choice(ATTRS)} {noun} under ${int(u_aov[u] * rng.uniform(0.8, 1.6))}"
        # candidate impressions generated by a popularity-heavy production system
        n_imp = int(rng.integers(dc["impressions_min"], dc["impressions_max"] + 1))
        n_in = min(int(n_imp * 0.65), len(by_cat[intent]))
        in_c = rng.choice(by_cat[intent], size=n_in, replace=False, p=cat_pop_p[intent]) \
            if len(by_cat[intent]) > n_in * 1.5 else rng.choice(by_cat[intent], size=n_in, replace=False)
        out_c = rng.choice(n_items, size=n_imp - n_in + 20, replace=False, p=pop_p)
        cand = pd.unique(np.concatenate([in_c, out_c]))[:n_imp]
        # production ranking: popularity + coarse category match + noise
        prod_score = 1.6 * np.log(pop[cand] + 1e-4) + 3.0 * (cat_id[cand] == intent) + rng.normal(0, 1.0, len(cand))
        cand = cand[np.argsort(-prod_score)]
        position = np.arange(1, len(cand) + 1)
        # hidden relevance
        s_sim = (emb[cand] @ sess_vec) / (np.linalg.norm(sess_vec) + 1e-9) if sess_vec is not None else np.zeros(len(cand))
        s_sim_c = (s_sim - 0.55) * 6.0 if sess_vec is not None else np.zeros(len(cand))
        z = hidden_logit(cand, intent, u_aov[u], u_ps[u], u_da[u], u_bl[u], u_aff[u], u_fav[u], s_sim_c,
                         cat_id, brand_id, price, disc, quality) + rng.normal(0, 0.3, len(cand))
        rel = _sigmoid(z)
        p_click = exam_prob(position) * rel
        click = rng.random(len(cand)) < p_click
        atc = click & (rng.random(len(cand)) < _sigmoid(z - 0.8))
        buy = atc & (rng.random(len(cand)) < _sigmoid(z - 1.0 + 0.5 * (disc[cand] > 0)))
        label = click.astype(np.int8) + atc.astype(np.int8) + buy.astype(np.int8)
        grade = np.digitize(rel, [0.12, 0.3, 0.55]).astype(np.int8)
        q_rows.append({
            "query_id": qid, "user_id": int(u), "timestamp": float(ts[qid]), "query_text": qtext,
            "intent_category": CAT_NAMES[intent], "drifted": bool(drift),
            "session_clicks": hist5 + [-1] * (5 - len(hist5)),
        })
        imp_chunks.append(pd.DataFrame({
            "query_id": qid, "item_idx": cand.astype(np.int32), "position": position.astype(np.int16),
            "label": label, "true_grade": grade, "true_rel": rel.astype(np.float32),
        }))
    queries = pd.DataFrame(q_rows)
    imps = pd.concat(imp_chunks, ignore_index=True)
    return queries, imps


def assign_splits(queries: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Time-based, query-grouped split: oldest 70% train, next 15% val, newest 15% test."""
    sp = cfg["data"]["split"]
    order = queries["timestamp"].rank(method="first").to_numpy() / len(queries)
    queries = queries.copy()
    queries["split"] = np.where(order <= sp["train"], "train", np.where(order <= sp["train"] + sp["val"], "val", "test"))
    return queries


def check_no_leakage(queries: pd.DataFrame) -> None:
    """Assert that splits are disjoint by query_id and strictly ordered in time."""
    g = queries.groupby("split")
    assert queries["query_id"].is_unique
    tmax, tmin = g["timestamp"].max(), g["timestamp"].min()
    assert tmax["train"] <= tmin["val"] and tmax["val"] <= tmin["test"], "time-based split violated"


def generate_all(cfg: dict[str, Any], encoder: Encoder | None = None) -> dict[str, Any]:
    """Generate catalog, users, embeddings and logs; persist to ``outputs/data``."""
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    items = generate_items(cfg, rng)
    users = generate_users(cfg, rng)
    enc = encoder or Encoder(cfg)
    texts = (items["title"] + ". " + items["description"]).tolist()
    enc.fit_fallback(texts)
    emb = enc.encode(texts)
    log.info(f"Encoded {len(items)} items -> {emb.shape} with {enc.name}")
    queries, imps = _simulate_logs(cfg, items, users, emb, rng)
    queries = assign_splits(queries, cfg)
    check_no_leakage(queries)
    d = path(cfg, "data")
    items.to_parquet(d / "items.parquet")
    u2 = users.copy()
    u2["fav_brands"] = u2["fav_brands"].apply(list)
    u2["cat_affinity"] = u2["cat_affinity"].apply(list)
    u2.to_parquet(d / "users.parquet")
    q2 = queries.copy()
    q2["session_clicks"] = q2["session_clicks"].apply(list)
    q2.to_parquet(d / "queries.parquet")
    imps.to_parquet(d / "impressions.parquet")
    np.save(d / "item_emb.npy", emb.astype(np.float16))
    enc.save_fallback(d / "encoder_fallback.joblib")
    stats = {
        "n_items": len(items), "n_users": len(users), "n_queries": len(queries), "n_impressions": len(imps),
        "click_rate": float((imps["label"] >= 1).mean()), "atc_rate": float((imps["label"] >= 2).mean()),
        "purchase_rate": float((imps["label"] >= 3).mean()), "embedding_model": enc.name,
        "drifted_sessions": float(queries["drifted"].mean()),
    }
    log.info(f"Generated data: {stats}")
    return {"items": items, "users": users, "queries": queries, "impressions": imps, "emb": emb, "stats": stats}


def load_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load persisted dataset from ``outputs/data``."""
    d = path(cfg, "data")
    emb = np.load(d / "item_emb.npy").astype(np.float32)
    return {
        "items": pd.read_parquet(d / "items.parquet"), "users": pd.read_parquet(d / "users.parquet"),
        "queries": pd.read_parquet(d / "queries.parquet"), "impressions": pd.read_parquet(d / "impressions.parquet"),
        "emb": emb,
    }
