"""Synthetic retail catalog, CTR/CVR query log and corrupted->clean reformulation pairs."""
from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd

from src.config import load_config, out_path
from src.data.catalog import CatalogIndex, tokenize
from src.utils.logger import get_logger

log = get_logger("datagen")

COLORS = ["black", "white", "red", "blue", "green", "grey", "navy", "yellow", "pink", "brown", "orange", "purple"]
GENDERS = ["mens", "womens", "kids", "unisex"]
CATS = {
    "Apparel": dict(types=["t shirt", "hoodie", "rain jacket", "winter jacket", "jeans", "leggings", "sweater", "shorts", "polo shirt", "fleece vest"],
                    brands=["northpeak", "urbanfit", "levant", "stridewear", "alder", "cottonia", "harbor"],
                    feats=["waterproof", "breathable", "lightweight", "insulated", "slim fit", "organic cotton", "quick dry"], price=(15, 180), gender=True, color=True),
    "Footwear": dict(types=["running shoes", "trail running shoes", "sneakers", "hiking boots", "sandals", "loafers", "basketball shoes", "walking shoes"],
                     brands=["swiftstep", "trailhawk", "nimbus", "kickoff", "terrafoot", "stridewear", "altitude"],
                     feats=["waterproof", "goretex", "lightweight", "breathable", "cushioned", "slip resistant", "wide fit"], price=(30, 220), gender=True, color=True),
    "Electronics": dict(types=["wireless headphones", "noise cancelling headphones", "bluetooth speaker", "smart watch", "laptop", "tablet", "gaming mouse", "mechanical keyboard",
                               "usb c charger", "webcam", "4k monitor", "wireless earbuds", "power bank"],
                        brands=["sonaris", "voltix", "pixelon", "nexora", "zenbyte", "auralux", "kinetica"],
                        feats=["wireless", "bluetooth", "rgb", "fast charging", "portable", "waterproof", "ultra slim"], price=(12, 1400), gender=False, color=True),
    "Home": dict(types=["coffee maker", "air fryer", "vacuum cleaner", "bed sheets", "desk lamp", "bookshelf", "blender", "memory foam pillow", "storage bins", "cookware set"],
                 brands=["homecrest", "luma", "kitchenly", "nestwell", "brightway", "oakline", "casaverde"],
                 feats=["stainless steel", "programmable", "cordless", "non stick", "cotton", "adjustable", "energy efficient"], price=(10, 450), gender=False, color=True),
    "Outdoor": dict(types=["camping tent", "sleeping bag", "hiking backpack", "water bottle", "trekking poles", "headlamp", "adjustable dumbbells", "yoga mat", "kayak paddle", "cooler bag"],
                    brands=["summitco", "trailhawk", "bowflex", "wildroam", "peakgear", "altitude", "campora"],
                    feats=["waterproof", "ultralight", "insulated", "foldable", "rechargeable", "durable", "bpa free"], price=(9, 600), gender=False, color=True),
}

KEYB = {c: n for c, n in zip("qwertyuiopasdfghjklzxcvbnm", [
    "wa", "qes", "wrd", "etf", "rgy", "thu", "yij", "uok", "ilp", "ok", "qwsz", "qweadzx", "wersfxc", "ertdgcv", "rtyfhvb", "tyugjbn", "yuihknm",
    "uiojlm", "iopk", "asxd", "sdcxz", "dfvcx", "fgbvc", "ghnbv", "hjmnb", "jkmn"])}
HOMOPHONES = {"noise": "noice", "cancelling": "canceling", "bluetooth": "blue tooth", "headphones": "head phones", "dumbbells": "dumb bells",
              "bowflex": "bow flex", "goretex": "gore tex", "sneakers": "sneekers", "waterproof": "water proof", "backpack": "back pack",
              "lightweight": "light weight", "keyboard": "key board", "mechanical": "mechanicle", "earbuds": "ear buds", "wireless": "wire less",
              "stainless": "stain less", "leggings": "legings", "jacket": "jaket", "loafers": "lowfers", "trekking": "treking", "charger": "charjer",
              "monitor": "monitor", "fleece": "flees", "hoodie": "hoody", "cushioned": "cushioned", "sleeping": "sleaping", "cordless": "cord less"}
UNUSUAL_COLORS = ["neon yellow", "hot pink", "electric blue", "burnt orange", "neon green", "metallic gold", "lime"]


def build_catalog(n: int, rng: random.Random) -> pd.DataFrame:
    rows = []
    cats = list(CATS)
    for i in range(n):
        cat = cats[i % len(cats)]
        c = CATS[cat]
        typ = rng.choice(c["types"])
        brand = rng.choice(c["brands"])
        feats = rng.sample([f for f in c["feats"] if f not in typ.split()], rng.choice([1, 1, 2]))
        color = rng.choice(COLORS)
        gender = rng.choice(GENDERS) if c["gender"] else ""
        title = " ".join(x for x in [brand, gender, *feats, color, typ] if x)
        lo, hi = c["price"]
        rows.append(dict(item_id=i, title=title, category=cat, brand=brand, product_type=typ, gender=gender, color=color,
                         features="|".join(feats), price=round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), 2),
                         in_stock=rng.random() < 0.85, popularity=round(rng.paretovariate(1.5), 3)))
    return pd.DataFrame(rows)


def build_query_log(cat: pd.DataFrame, idx: CatalogIndex, n: int, junk_frac: float, rng: random.Random, nprng: np.random.Generator) -> pd.DataFrame:
    """Queries are subsets of item attributes (so each has >=1 hit); a few zero-hit junk queries exercise the guardrail."""
    seen, queries = set(), []
    pop = cat["popularity"].to_numpy()
    probs = pop / pop.sum()
    n_real = int(n * (1 - junk_frac))
    attempts = 0
    while len(queries) < n_real and attempts < n_real * 40:
        attempts += 1
        r = cat.iloc[int(nprng.choice(len(cat), p=probs))]
        parts = [r.product_type]
        for field, p in (("brand", .45), ("gender", .3), ("color", .35)):
            if r[field] and rng.random() < p:
                parts.append(r[field])
        if rng.random() < .5:
            parts.append(rng.choice(r.features.split("|")))
        # natural order: brand gender feature color type
        words = []
        for field in ("brand", "gender"):
            if r[field] in parts:
                words.append(r[field])
        words += [f for f in r.features.split("|") if f in parts]
        if r.color in parts:
            words.append(r.color)
        words.append(r.product_type)
        q = " ".join(words)
        if q not in seen:
            seen.add(q)
            queries.append(q)
    # junk: well-formed combos with no catalog hits
    junk = set()
    while len(junk) < n - len(queries):
        cc = CATS[rng.choice(list(CATS))]
        other = CATS[rng.choice(list(CATS))]
        q = f"{rng.choice(cc['brands'])} {rng.choice(other['feats'])} {rng.choice(COLORS)} {rng.choice(other['types'])}"
        if q not in seen and idx.count_hits(q) == 0:
            junk.add(q)
    queries += sorted(junk)
    stats = [idx.stats(q) for q in queries]
    hits = np.array([s[0] for s in stats])
    stock = np.array([s[1] for s in stats])
    # impressions: Zipf over a random permutation
    rank = nprng.permutation(len(queries)) + 1
    imp = np.maximum(5, (400000 / rank ** 0.95 * nprng.lognormal(0, 0.3, len(queries))).astype(int))
    ctr_true = np.where(hits > 0, nprng.beta(2.2, 9, len(queries)), nprng.beta(1, 40, len(queries)))
    cvr_true = nprng.beta(1.6, 14, len(queries))
    clicks = nprng.binomial(imp, ctr_true)
    conv = nprng.binomial(clicks, cvr_true)
    df = pd.DataFrame(dict(query=queries, impressions=imp, clicks=clicks, conversions=conv))
    df["ctr"] = (df.clicks / df.impressions).round(5)
    df["cvr"] = np.where(df.clicks > 0, df.conversions / df.clicks.clip(lower=1), 0).round(5)
    df["catalog_hit_count"] = hits
    df["in_stock_ratio"] = stock.round(4)
    return df.sort_values("impressions", ascending=False).reset_index(drop=True)


# ----------------------------- corruption engine -----------------------------
def typo_word(w: str, rng: random.Random) -> str:
    for _ in range(10):
        op = rng.choice(["sub", "swap", "del", "dup", "ins"])
        i = rng.randrange(1, len(w) - 1) if len(w) > 3 else 1
        if op == "sub" and w[i] in KEYB:
            out = w[:i] + rng.choice(KEYB[w[i]]) + w[i + 1:]
        elif op == "swap":
            out = w[:i] + w[i + 1] + w[i] + w[i + 2:]
        elif op == "del":
            out = w[:i] + w[i + 1:]
        elif op == "dup":
            out = w[:i] + w[i] + w[i:]
        else:
            out = w[:i] + rng.choice(KEYB.get(w[i], "e")) + w[i:]
        if out != w:
            return out
    return w


def corrupt_typo(q: str, rng: random.Random) -> str:
    ws = q.split()
    cand = [i for i, w in enumerate(ws) if len(w) >= 4]
    if not cand:
        return q
    for i in rng.sample(cand, min(len(cand), rng.choice([1, 1, 2]))):
        ws[i] = typo_word(ws[i], rng)
    return " ".join(ws)


def corrupt_phonetic(q: str, rng: random.Random) -> str:
    ws = q.split()
    out = []
    changed = 0
    for w in ws:
        if w in HOMOPHONES and rng.random() < .8:
            out.append(HOMOPHONES[w]); changed += 1
        elif len(w) >= 8 and rng.random() < .45:
            k = rng.randint(3, len(w) - 3)
            out.append(w[:k] + " " + w[k:]); changed += 1
        else:
            out.append(w)
    if not changed:  # merge adjacent words as voice-to-text often does
        if len(ws) >= 2:
            i = rng.randrange(len(ws) - 1)
            out = ws[:i] + [ws[i] + ws[i + 1]] + ws[i + 2:]
    return " ".join(out)


def corrupt_overconstrained(q: str, rng: random.Random) -> str:
    extras_pre, extras_post = [], []
    toks = q.split()
    if not any(g in toks for g in GENDERS) and rng.random() < .6:
        extras_pre.append(rng.choice(["mens", "womens"]))
    if rng.random() < .7:
        extras_pre.append(f"size {rng.choice(['7', '8.5', '10', '11.5', '12', 'xl', '9.5'])}")
    extras_mid = [rng.choice(UNUSUAL_COLORS)] if rng.random() < .8 else []
    if rng.random() < .6:
        extras_post.append(f"under ${rng.choice([10, 15, 20, 25, 30, 40])}")
    ws = toks[:-2] + extras_mid + toks[-2:] if len(toks) > 2 else extras_mid + toks
    return " ".join(extras_pre + ws + extras_post)


def build_pairs(log_df: pd.DataFrame, idx: CatalogIndex, n: int, rng: random.Random, nprng: np.random.Generator) -> pd.DataFrame:
    targets = log_df[(log_df.catalog_hit_count >= 5) & (log_df["query"].str.split().str.len() >= 2)]["query"].tolist()
    kinds = ["typo", "phonetic", "overconstrained", "overconstrained+typo"]
    kp = [.35, .25, .25, .15]
    rows, seen = [], set()  # seen holds source strings (each source maps to one target)
    guard = 0
    while len(rows) < n and guard < n * 60:
        guard += 1
        t = targets[int(nprng.choice(len(targets)))]
        kind = rng.choices(kinds, kp)[0]
        if kind == "typo":
            s = corrupt_typo(t, rng)
        elif kind == "phonetic":
            s = corrupt_phonetic(t, rng)
        elif kind == "overconstrained":
            s = corrupt_overconstrained(t, rng)
        else:
            s = corrupt_typo(corrupt_overconstrained(t, rng), rng)
        if s == t or s in seen or idx.count_hits(s) > 0:
            continue
        seen.add(s)
        rows.append(dict(source=s, target=t, corruption=kind, source_hits=0, target_hits=idx.count_hits(t)))
    return pd.DataFrame(rows)


def split_pairs(pairs: pd.DataFrame, fracs, rng: random.Random):
    """Split by *target* so no clean target query appears in more than one split (no leakage)."""
    targets = sorted(pairs.target.unique())
    rng.shuffle(targets)
    a = int(len(targets) * fracs[0]); b = a + int(len(targets) * fracs[1])
    grp = {t: 0 for t in targets[:a]} | {t: 1 for t in targets[a:b]} | {t: 2 for t in targets[b:]}
    g = pairs.target.map(grp)
    return pairs[g == 0].reset_index(drop=True), pairs[g == 1].reset_index(drop=True), pairs[g == 2].reset_index(drop=True)


def teacher_pairs(llm, log_df: pd.DataFrame, idx: CatalogIndex, n: int, rng: random.Random) -> pd.DataFrame:
    """Optional: ask local qwen3-vl for natural-language -> catalog-query pairs (hard cases)."""
    targets = log_df[log_df.catalog_hit_count >= 5]["query"].sample(n, random_state=1).tolist()
    sys_p = ("Write one realistic messy shopper search (natural language, voice-to-text style, extra constraints like size, "
             "colour, price) whose intent is exactly the given catalog query. Return JSON {\"messy\": string}.")
    rows = []
    for t in targets:
        try:
            m = llm.chat_json(sys_p, t, {"type": "object", "properties": {"messy": {"type": "string"}}, "required": ["messy"]}, 80, 0.8)["messy"].lower().strip()
        except Exception as e:
            log.warning(f"teacher failed: {e}"); break
        if m and m != t and idx.count_hits(m) == 0:
            rows.append(dict(source=m, target=t, corruption="llm_teacher", source_hits=0, target_hits=idx.count_hits(t)))
    return pd.DataFrame(rows)


def generate_all(cfg: dict, use_llm_teacher: bool = False, out_dir=None) -> dict:
    seed = cfg["seed"]
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    d = cfg["data"]
    cat = build_catalog(d["n_catalog"], rng)
    idx = CatalogIndex(cat)
    qlog = build_query_log(cat, idx, d["n_queries"], d["zero_hit_junk_frac"], rng, nprng)
    pairs = build_pairs(qlog, idx, d["n_pairs"], rng, nprng)
    if use_llm_teacher:
        from src.utils.llm_client import LLMClient
        llm = LLMClient(cfg)
        if llm.health()["online"]:
            extra = teacher_pairs(llm, qlog, idx, 500, rng)
            log.info(f"LLM teacher added {len(extra)} pairs")
            pairs = pd.concat([pairs, extra]).drop_duplicates(["source", "target"]).reset_index(drop=True)
        else:
            log.warning("--use-llm-teacher requested but local LLM server is offline; skipping enrichment")
    tr, va, te = split_pairs(pairs, d["split"], rng)
    base = out_dir or out_path("data")
    base.mkdir(parents=True, exist_ok=True)
    cat.to_csv(base / "catalog.csv", index=False)
    qlog.to_csv(base / "query_log.csv", index=False)
    for name, df in (("train", tr), ("val", va), ("test", te)):
        df.to_csv(base / f"pairs_{name}.csv", index=False)
    log.info(f"catalog={len(cat)} queries={len(qlog)} pairs train/val/test={len(tr)}/{len(va)}/{len(te)}")
    return dict(catalog=cat, qlog=qlog, train=tr, val=va, test=te)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-llm-teacher", action="store_true")
    a = ap.parse_args()
    generate_all(load_config(), a.use_llm_teacher)
