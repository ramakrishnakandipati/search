"""Deterministic synthetic catalog + graded qrels (0-3) with hard negatives. Optional Qwen3 paraphrasing when online."""
from __future__ import annotations
import json, random
from pathlib import Path
import numpy as np
import pandas as pd
from .config import Paths
from .logger import get_logger

log = get_logger()

# category -> (sku prefix, doc noun, query nouns, brands, price range, attrs{name: [(value, doc phrase, [query phrases])]})
CATS = {
    "keyboard": ("KB", "mechanical keyboard", ["keyboard", "typing board"], ["KeyForge", "Logix", "Corsa", "Nuphy", "Keychron"], (45, 220), {
        "noise": [("quiet", "silent dampened linear switches", ["quiet", "silent", "low noise"]), ("clicky", "loud tactile blue-style switches", ["clicky", "loud tactile"]), ("tactile", "medium tactile brown-style switches", ["tactile", "bump feel"])],
        "connect": [("wireless", "bluetooth 5.1 and 2.4GHz wireless", ["wireless", "cordless"]), ("wired", "braided USB-C cable wired", ["wired", "usb cable"])],
        "platform": [("mac", "macOS layout with Cmd keys, MacBook compatible", ["mac", "macbook"]), ("windows", "Windows layout with Win keys", ["windows", "pc"])]}),
    "laptop": ("LT", "laptop", ["laptop", "notebook computer"], ["Asuron", "Lenavo", "Dellta", "HPex", "Acerra"], (450, 2800), {
        "use": [("gaming", "high refresh RTX graphics gaming", ["gaming", "for games"]), ("business", "lightweight all-day battery business ultrabook", ["business", "office work", "travel"]), ("creator", "color accurate OLED panel for video editing", ["creator", "video editing", "design work"])],
        "ram": [("16GB", "16GB DDR5 memory", ["16GB", "16 gig"]), ("32GB", "32GB DDR5 memory", ["32GB", "32 gig"]), ("64GB", "64GB DDR5 memory", ["64GB", "64 gig"])],
        "screen": [("14in", "14 inch display", ["14 inch", "compact"]), ("16in", "16 inch display", ["16 inch", "large screen"])]}),
    "monitor": ("MN", "monitor", ["monitor", "display screen"], ["ViewMax", "Samsong", "LGenix", "BenQo", "Dellta"], (120, 1400), {
        "res": [("1440p", "2560x1440 QHD panel", ["1440p", "QHD"]), ("4k", "3840x2160 UHD panel", ["4k", "ultra HD"]), ("1080p", "1920x1080 FHD panel", ["1080p", "full HD"])],
        "hz": [("144hz", "144Hz fast refresh", ["144hz", "high refresh"]), ("60hz", "60Hz standard refresh", ["60hz", "standard refresh"])],
        "shape": [("ultrawide", "34 inch ultrawide curved", ["ultrawide", "super wide"]), ("standard", "27 inch flat 16:9", ["standard size", "27 inch"])]}),
    "gpu": ("GP", "graphics card", ["GPU", "video card"], ["Nvidea", "AMDx", "Gigabyt", "MSIx", "Zotek"], (180, 2200), {
        "tier": [("flagship", "flagship 24GB VRAM enthusiast", ["flagship", "top end", "enthusiast"]), ("midrange", "12GB VRAM midrange 1440p", ["midrange", "mid tier"]), ("entry", "8GB VRAM entry level 1080p", ["entry level", "budget"])],
        "cooling": [("oc", "factory overclocked triple fan", ["overclocked", "OC"]), ("compact", "compact dual fan itx", ["compact", "small form factor"])]}),
    "headphones": ("HP", "headphones", ["headphones", "headset", "cans"], ["Sonara", "Bosely", "Senhaus", "JBLx", "Audiotek"], (25, 450), {
        "anc": [("noise-cancelling", "active noise cancelling", ["noise cancelling", "noise blocking", "ANC"]), ("open", "open-back natural soundstage", ["open back", "audiophile"])],
        "connect": [("wireless", "bluetooth multipoint wireless", ["wireless", "bluetooth"]), ("wired", "detachable 3.5mm cable wired", ["wired", "cabled"])],
        "use": [("gaming", "boom microphone gaming", ["gaming", "with mic"]), ("travel", "foldable travel case", ["travel", "commuting"])]}),
    "ssd": ("SD", "solid state drive", ["SSD", "flash storage"], ["Samsong", "WD-X", "Crucia", "Kingstone", "Seagat"], (35, 420), {
        "cap": [("1tb", "1TB capacity", ["1TB", "1 terabyte"]), ("2tb", "2TB capacity", ["2TB", "2 terabyte"]), ("500gb", "500GB capacity", ["500GB", "half terabyte"])],
        "iface": [("nvme", "NVMe PCIe Gen4 M.2", ["NVMe", "M.2", "fast"]), ("sata", "SATA III 2.5 inch", ["SATA", "2.5 inch"])]}),
    "mouse": ("MS", "mouse", ["mouse", "pointing device"], ["Logix", "Razur", "Glorio", "Zowi", "Pulsar"], (15, 160), {
        "connect": [("wireless", "2.4GHz lightspeed wireless", ["wireless", "cordless"]), ("wired", "lightweight paracord wired", ["wired", "cabled"])],
        "use": [("gaming", "26000 DPI optical sensor esports", ["gaming", "esports", "fps"]), ("ergonomic", "vertical ergonomic wrist support", ["ergonomic", "wrist friendly"])]}),
    "router": ("RT", "wifi router", ["router", "wireless access point"], ["Netgeer", "TP-Linx", "Asuron", "Ubiqui", "Linksy"], (40, 500), {
        "std": [("wifi6", "WiFi 6 AX3000", ["wifi 6", "AX"]), ("wifi7", "WiFi 7 BE9300 tri-band", ["wifi 7", "latest generation"])],
        "use": [("mesh", "whole-home mesh coverage", ["mesh", "whole home"]), ("gaming", "low latency QoS gaming", ["gaming", "low ping"])]}),
}
SUFFIXES = ["", "A", "B", "OC", "PRO", "MAX"]
QTYPES = ["exact_sku", "semantic", "multi_constraint", "hard_negative"]


def generate_catalog(n: int, seed: int = 42, llm=None) -> pd.DataFrame:
    rng = random.Random(seed); nrng = np.random.default_rng(seed)
    cats = list(CATS); rows, used = [], set()
    i = 0
    while len(rows) < n:
        cat = cats[i % len(cats)]; i += 1
        pre, noun, _, brands, (lo, hi), attrs = CATS[cat]
        num = rng.randint(1000, 9999)
        fam = rng.choice([1, 1, 2, 3])  # families share a base number -> near-miss SKU distractors
        brand = rng.choice(brands)
        base = {k: rng.choice(v) for k, v in attrs.items()}
        for f in range(fam):
            if len(rows) >= n: break
            suffix = SUFFIXES[(f + rng.randint(0, 2)) % len(SUFFIXES)] if f else rng.choice(SUFFIXES)
            sku = f"{pre}-{num}{suffix}" if suffix else f"{pre}-{num}"
            sku = f"{pre}-{num}-{suffix}" if suffix and rng.random() < .5 else sku
            if sku in used: continue
            used.add(sku)
            chosen = dict(base) if f == 0 else {k: (rng.choice(v) if rng.random() < .4 else base[k]) for k, v in attrs.items()}
            price = round(float(np.clip(lo + (hi - lo) * nrng.beta(2, 3), lo, hi)), 2)
            phrases = ", ".join(c[1] for c in chosen.values())
            title = f"{brand} {sku} {noun} - {' '.join(c[0] for c in chosen.values())}"
            pop = nrng.beta(2, 5)
            rows.append({
                "doc_id": len(rows), "sku": sku, "title": title, "description": f"{brand} {noun} featuring {phrases}.",
                "category": cat, "brand": brand, "price": price, "in_stock": bool(rng.random() > .12),
                "stock_qty": int(rng.randint(0, 400)), "ctr_30d": round(float(.01 + .25 * pop), 4),
                "cvr_30d": round(float(.005 + .12 * np.clip(pop + nrng.normal(0, .08), 0, 1)), 4),
                "profit_margin": round(float(np.clip(nrng.normal(.22, .08), .03, .55)), 4),
                "attrs": json.dumps({k: v[0] for k, v in chosen.items()})})
    df = pd.DataFrame(rows)
    df["text"] = df["title"] + ". " + df["description"]
    return df


def _qrel(df_attrs, df, cat, want, max_price):
    rels = {}
    for did, c, a, p in zip(df.doc_id, df.category, df_attrs, df.price):
        if c != cat: continue
        m = sum(a.get(k) == v for k, v in want.items())
        ok_price = max_price is None or p <= max_price
        if m == len(want) and ok_price: rels[int(did)] = 3
        elif m == len(want) or (m == len(want) - 1 and ok_price): rels[int(did)] = 1  # hard negatives
    return rels


def generate_queries(df: pd.DataFrame, n: int, seed: int = 42, llm=None) -> list[dict]:
    rng = random.Random(seed + 1)
    attrs = [json.loads(a) for a in df["attrs"]]
    out, tries = [], 0
    while len(out) < n and tries < n * 20:
        tries += 1
        qt = QTYPES[len(out) % 4]
        r = df.iloc[rng.randrange(len(df))]; a = attrs[int(r.doc_id)]; cat = r.category
        _, noun, qnouns, _, _, spec = CATS[cat]
        if qt == "exact_sku":
            rels = {int(r.doc_id): 3}
            base = r.sku.split("-")[1]
            for did, s in zip(df.doc_id, df.sku):  # same family, different suffix -> distractor
                if did != r.doc_id and s.split("-")[0] == r.sku.split("-")[0] and s.split("-")[1] == base: rels[int(did)] = 1
            q = {"query": r.sku, "filters": {}}
        else:
            k = {"semantic": 2, "multi_constraint": 2, "hard_negative": min(3, len(spec))}[qt]
            keys = rng.sample(list(spec), min(k, len(spec)))
            want = {x: a[x] for x in keys}
            words = [rng.choice(next(v for v in spec[x] if v[0] == want[x])[2]) for x in keys]
            maxp = None
            if qt == "multi_constraint":
                maxp = float(int(r.price * 1.15 / 10 + 1) * 10)
            qtxt = f"{' '.join(words)} {rng.choice(qnouns)}" + (f" under {int(maxp)}" if maxp else "")
            rels = _qrel(attrs, df, cat, want, maxp)
            if not any(v == 3 for v in rels.values()): continue
            q = {"query": qtxt, "filters": {"max_price": maxp} if maxp else {}}
        out.append({"qid": f"q{len(out):04d}", "type": qt, **q, "rels": rels})
    if llm is not None and llm.is_online():  # optional paraphrase of a few semantic queries
        for q in [x for x in out if x["type"] == "semantic"][:15]:
            p = llm.chat_json('Paraphrase this shopping query naturally. Reply JSON {"q": str}. Keep numbers.', q["query"], max_tokens=80)
            if isinstance(p, dict) and p.get("q"): q["query"] = str(p["q"])
    return out


def build_dataset(n_docs: int, n_queries: int, seed: int = 42, paths: Paths | None = None, llm=None):
    paths = paths or Paths()
    df = generate_catalog(n_docs, seed, llm)
    qs = generate_queries(df, n_queries, seed, llm)
    df.to_parquet(paths.data / "catalog.parquet", index=False)
    df.drop(columns=["text"]).to_json(paths.data / "catalog.jsonl", orient="records", lines=True)
    with open(paths.data / "qrels.jsonl", "w", encoding="utf-8") as f:
        for q in qs: f.write(json.dumps(q) + "\n")
    paths.snapshot(paths.data / "catalog.parquet"); paths.snapshot(paths.data / "qrels.jsonl")
    log.info("generated %d docs, %d queries", len(df), len(qs))
    return df, qs


def load_dataset(paths: Paths | None = None):
    paths = paths or Paths()
    df = pd.read_parquet(paths.data / "catalog.parquet")
    qs = [json.loads(l) for l in open(paths.data / "qrels.jsonl", encoding="utf-8")]
    for q in qs: q["rels"] = {int(k): v for k, v in q["rels"].items()}
    return df, qs


def llm_generate_products(llm, category: str = "keyboard", n: int = 5, seed: int = 0) -> dict:
    """Workflow 1: Qwen3 writes new products, an exact-SKU query, a semantic query and hard-negative distractors.
    Offline: deterministic template generator with the same shape."""
    out = llm.chat_json(
        'You generate realistic e-commerce test data. Reply JSON: {"products":[{"sku":str,"title":str,"description":str,"price":number}],'
        '"queries":[{"query":str,"type":"exact_sku|semantic","target_sku":str}],"hard_negatives":[{"sku":str,"title":str,"why_confusing":str}]}',
        f"Category: {category}. Make {n} products with alphanumeric SKUs, 2 queries and {max(2, n // 2)} hard-negative distractors.", max_tokens=1500)
    if isinstance(out, dict) and out.get("products"):
        return {"source": llm.model, **out}
    df = generate_catalog(60, seed)
    sub = df[df.category == category].head(n)
    qs = generate_queries(df, 8, seed)
    pick = [q for q in qs if q["type"] in ("exact_sku", "semantic")][:2]
    return {"source": "mock_template", "products": sub[["sku", "title", "description", "price"]].to_dict("records"),
            "queries": [{"query": q["query"], "type": q["type"], "target_sku": ""} for q in pick],
            "hard_negatives": [{"sku": s, "title": t, "why_confusing": "same family, different suffix/spec"} for s, t in zip(sub.sku[::-1][:2], sub.title[::-1][:2])]}
