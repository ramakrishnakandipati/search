"""Deterministic synthetic retail catalog: 540 SKUs, 384x384 Pillow renders, 120 ground-truth queries.

Grid design guarantees composed-retrieval ground truth: for every (category, silhouette, material) group
all 9 colors exist as *solid* items, so ``reference + "in <color>"`` always has exactly one target.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from config.settings import get_settings
from src.utils.logger import get_logger

log = get_logger("synthetic_catalog")
SIZE = 384

COLORS: dict[str, tuple[int, int, int]] = {
    "navy blue": (28, 45, 100), "emerald green": (18, 128, 82), "terracotta": (196, 98, 64),
    "charcoal": (62, 66, 72), "cream beige": (232, 218, 188), "burgundy": (112, 24, 44),
    "mustard yellow": (214, 168, 30), "white": (246, 246, 244), "black": (24, 24, 26),
}
COLOR_NAMES = list(COLORS)
PATTERNS = ["solid", "striped", "color-block"]

# category -> (silhouettes, materials, styles, base price range)
CATS: dict[str, dict] = {
    "sofas": dict(sil=["three-seater sofa", "compact loveseat"], mat=["fabric", "leather", "velvet"],
                  style=["modern", "classic", "scandinavian"], price=(450, 1400), noun="sofa"),
    "armchairs": dict(sil=["wingback armchair", "round club armchair"], mat=["fabric", "leather", "velvet"],
                      style=["modern", "classic", "mid-century"], price=(220, 700), noun="armchair"),
    "sneakers": dict(sil=["high-top sneaker", "low-top sneaker"], mat=["leather", "canvas", "suede"],
                     style=["streetwear", "casual", "athletic"], price=(60, 180), noun="sneakers"),
    "dresses": dict(sil=["a-line midi dress", "sleeved shift dress"], mat=["cotton", "silk", "linen"],
                    style=["elegant", "casual", "boho"], price=(45, 220), noun="dress"),
    "backpacks": dict(sil=["roll-top backpack", "rounded daypack"], mat=["canvas", "leather", "nylon"],
                      style=["outdoor", "urban", "minimal"], price=(40, 160), noun="backpack"),
    "table_lamps": dict(sil=["drum shade table lamp", "cone shade table lamp"], mat=["metal", "ceramic", "fabric"],
                        style=["modern", "classic", "industrial"], price=(30, 140), noun="table lamp"),
}
MAT_PRICE = {"leather": 1.35, "velvet": 1.15, "silk": 1.4, "suede": 1.2, "metal": 1.1, "ceramic": 1.1}


# ----------------------------------------------------------------------------- textures
def _texture(material: str, rng: np.random.Generator) -> np.ndarray:
    """Return a (H,W) float multiplier ~1.0 giving material feel."""
    n = rng.normal(0, 1, (SIZE, SIZE)).astype(np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    if material in ("leather",):
        g = np.array(Image.fromarray(((n * 40) + 128).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)),
                     dtype=np.float32)
        return 1 + (g - 128) / 128 * 0.28
    if material in ("fabric", "linen", "cotton", "canvas"):
        w = 0.06 * (np.sin(xx * 1.7) + np.sin(yy * 1.7)) + 0.03 * n
        return 1 + w
    if material == "velvet":
        return 1 + 0.025 * n + 0.07 * np.sin(yy / 18.0 + xx / 70.0)
    if material == "suede":
        return 1 + 0.07 * n
    if material == "silk":
        return 1 + 0.09 * np.sin(yy / 9.0 + xx / 40.0) + 0.01 * n
    if material == "nylon":
        return 1 + 0.035 * np.sin((xx + yy) * 1.2) + 0.02 * n
    if material == "metal":
        streak = np.array(Image.fromarray(((n * 60) + 128).clip(0, 255).astype(np.uint8)).resize((SIZE, 24)).resize((SIZE, SIZE)),
                          dtype=np.float32)
        return 1 + (streak - 128) / 128 * 0.22
    if material == "ceramic":
        return 1 + 0.12 * np.exp(-(((xx - 140) ** 2 + (yy - 150) ** 2) / 4500.0)) - 0.01 * n
    return np.ones((SIZE, SIZE), np.float32)


def _wood(rng: np.random.Generator) -> Image.Image:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    rings = 0.5 + 0.5 * np.sin(xx / 3.0 + 4 * np.sin(yy / 40.0) + rng.uniform(0, 6))
    base = np.array([138, 98, 62], np.float32)
    arr = base[None, None, :] * (0.78 + 0.28 * rings[..., None])
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")


# ----------------------------------------------------------------------------- shape drawing
def _mask(fn) -> Image.Image:
    m = Image.new("L", (SIZE, SIZE), 0)
    fn(ImageDraw.Draw(m), 255)
    return m


def _rr(d, box, r, fill):
    d.rounded_rectangle(box, radius=r, fill=fill)


def shape_sofa(sil):
    w = 0 if "three" in sil else 50  # loveseat narrower
    body = _mask(lambda d, f: (
        _rr(d, (50 + w, 105, 334 - w, 215), 30, f),            # back
        _rr(d, (40 + w, 195, 344 - w, 268), 20, f),            # seat base
        _rr(d, (22 + w, 150, 82 + w, 272), 26, f),             # left arm
        _rr(d, (302 - w, 150, 362 - w, 272), 26, f)))          # right arm
    legs = _mask(lambda d, f: [d.polygon([(x, 268), (x + 18, 268), (x + 14, 306), (x + 4, 306)], fill=f)
                               for x in (52 + w, 300 - w)])
    seams, buttons = [], []
    n = 3 if w == 0 else 2
    left, right = 85 + w, 301 - w
    for i in range(1, n):
        seams.append(left + (right - left) * i / n)
    for i in range(n * 2):
        buttons.append((left + (right - left) * (i + 0.5) / (n * 2), 145))
    def detail(d: ImageDraw.ImageDraw, dark):
        for x in seams:
            d.line([(x, 200), (x, 262)], fill=dark, width=3)
        d.line([(left, 200), (right, 200)], fill=dark, width=3)
        for (x, y) in buttons:
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=dark)
    return body, legs, detail, (60, 322)


def shape_armchair(sil):
    wing = "wing" in sil
    def body_fn(d, f):
        if wing:
            _rr(d, (110, 70, 274, 215), 26, f)
            d.ellipse((78, 80, 140, 200), fill=f); d.ellipse((244, 80, 306, 200), fill=f)  # wings
        else:
            d.ellipse((92, 60, 292, 230), fill=f)                                        # round back
        _rr(d, (96, 200, 288, 266), 18, f)
        _rr(d, (62, 160, 114, 272), 22, f); _rr(d, (270, 160, 322, 272), 22, f)
    body = _mask(body_fn)
    legs = _mask(lambda d, f: [d.polygon([(x, 268), (x + 14, 268), (x + 10, 308), (x + 3, 308)], fill=f) for x in (74, 296)])
    def detail(d, dark):
        d.line([(118, 205), (266, 205)], fill=dark, width=3)
        for i in range(3):
            for j in range(2):
                x, y = 160 + i * 32, 110 + j * 28
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=dark)
    return body, legs, detail, (74, 310)


def shape_sneaker(sil):
    high = sil.startswith("high")
    pts_hi = [(62, 268), (66, 118), (150, 112), (170, 190), (225, 214), (292, 238), (334, 262), (336, 268)]
    pts_lo = [(62, 268), (62, 205), (118, 198), (160, 184), (215, 214), (285, 236), (334, 262), (336, 268)]
    body = _mask(lambda d, f: d.polygon(pts_hi if high else pts_lo, fill=f))
    sole = _mask(lambda d, f: _rr(d, (50, 262, 350, 306), 18, f))
    def detail(d, dark):
        top = 130 if high else 205
        for i in range(4):
            y = (top + 40) + i * 14 if high else 196 + i * 8
            x0 = 150 + (i * 6 if not high else 0)
            d.line([(x0 - 12, y), (x0 + 22, y - 10)], fill=(240, 240, 240), width=5)
        d.line([(180, 232), (210, 218), (262, 210), (276, 226)], fill=dark, width=7)  # swoosh accent
    return body, sole, detail, None


def shape_dress(sil):
    sleeved = sil.startswith("sleeved")
    if sleeved:
        pts = [(146, 56), (238, 56), (244, 130), (238, 160), (270, 334), (114, 334), (146, 160), (140, 130)]
    else:
        pts = [(152, 56), (232, 56), (240, 130), (232, 160), (310, 334), (74, 334), (152, 160), (144, 130)]
    def body_fn(d, f):
        d.polygon(pts, fill=f)
        if sleeved:
            d.polygon([(146, 58), (96, 120), (118, 140), (150, 100)], fill=f)
            d.polygon([(238, 58), (288, 120), (266, 140), (234, 100)], fill=f)
    body = _mask(body_fn)
    def detail(d, dark):
        d.polygon([(168, 56), (216, 56), (192, 104)], fill=dark)                    # V neckline
        d.rectangle((146, 150, 238, 166), fill=dark)                                # waist band
        if not sleeved:
            d.line([(160, 56), (156, 20)], fill=dark, width=4); d.line([(224, 56), (228, 20)], fill=dark, width=4)
    return body, None, detail, None


def shape_backpack(sil):
    roll = sil.startswith("roll")
    def body_fn(d, f):
        _rr(d, (108, 74 if roll else 96, 276, 332), 52 if not roll else 24, f)
        if roll:
            _rr(d, (112, 44, 272, 96), 14, f)
        d.arc((150, 36, 234, 112), 180, 360, fill=f, width=12)       # top handle
        _rr(d, (84, 140, 112, 310), 12, f); _rr(d, (272, 140, 300, 310), 12, f)   # straps
    body = _mask(body_fn)
    def detail(d, dark):
        _rr(d, (138, 218, 246, 312), 14, dark)                        # front pocket
        d.line([(146, 232), (238, 232)], fill=(230, 230, 230), width=3)
        d.line([(120, 150), (264, 150)], fill=dark, width=3)
        if roll:
            d.line([(112, 96), (272, 96)], fill=dark, width=4)
        d.ellipse((184, 206, 200, 222), fill=(220, 220, 220))
    return body, None, detail, None


def shape_lamp(sil):
    drum = sil.startswith("drum")
    def body_fn(d, f):
        if drum:
            _rr(d, (104, 62, 280, 186), 8, f)
        else:
            d.polygon([(158, 62), (226, 62), (292, 186), (92, 186)], fill=f)
        d.rectangle((184, 186, 200, 282), fill=f)
        d.ellipse((130, 270, 254, 318), fill=f)
    body = _mask(body_fn)
    def detail(d, dark):
        d.line([(100 if drum else 90, 186), (284 if drum else 294, 186)], fill=dark, width=5)
        d.line([(100 if drum else 150, 62), (284 if drum else 234, 62)], fill=dark, width=3)
        d.ellipse((184, 292, 200, 304), fill=dark)
    return body, None, detail, None


SHAPES = dict(sofas=shape_sofa, armchairs=shape_armchair, sneakers=shape_sneaker, dresses=shape_dress,
              backpacks=shape_backpack, table_lamps=shape_lamp)


# ----------------------------------------------------------------------------- rendering
def _shade(rgb, k):
    return tuple(int(max(0, min(255, c * k))) for c in rgb)


def render_sku(row: dict, path: Path) -> None:
    rng = np.random.default_rng(int(row["sku_id"].split("-")[1]) + 1000)
    base = np.array(COLORS[row["color"]], np.float32)
    sec = COLORS[row["secondary_color"]]
    # studio backdrop gradient
    yy = np.linspace(0, 1, SIZE, dtype=np.float32)[:, None, None]
    bg = (np.array([238, 238, 240], np.float32) * (1 - 0.12 * yy)).repeat(SIZE, 1)
    img = Image.fromarray(np.broadcast_to(bg, (SIZE, SIZE, 3)).astype(np.uint8), "RGB")

    body, extra, detail, wood_span = SHAPES[row["category"]](row["silhouette"])
    # drop shadow
    sh = Image.new("L", (SIZE, SIZE), 0)
    ImageDraw.Draw(sh).ellipse((50, 300, 334, 340), fill=120)
    sh = sh.filter(ImageFilter.GaussianBlur(10))
    img.paste((70, 70, 78), (0, 0), sh)

    # pattern layer
    layer = Image.new("RGB", (SIZE, SIZE), tuple(int(c) for c in base))
    ld = ImageDraw.Draw(layer)
    if row["pattern"] == "striped":
        for x in range(-SIZE, SIZE * 2, 34):
            ld.polygon([(x, 0), (x + 14, 0), (x + 14 - 60, SIZE), (x - 60, SIZE)], fill=sec)
    elif row["pattern"] == "color-block":
        ld.rectangle((0, 190, SIZE, SIZE), fill=sec)

    arr = np.asarray(layer, np.float32)
    arr = arr * _texture(row["material"], rng)[..., None]
    # soft form shading (lighter top-left)
    yy2, xx2 = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    arr *= (1.08 - 0.22 * (yy2 / SIZE) - 0.06 * (xx2 / SIZE))[..., None]
    layer = Image.fromarray(arr.clip(0, 255).astype(np.uint8), "RGB")

    # extra (legs/sole) first so body overlaps
    if extra is not None:
        if row["category"] == "sneakers":
            sole_col = (235, 235, 232) if row["color"] != "white" else (205, 205, 200)
            img.paste(sole_col, (0, 0), extra)
            edge = ImageChops.subtract(extra.filter(ImageFilter.MaxFilter(5)), extra)
            img.paste((90, 90, 90), (0, 0), edge)
        else:
            img.paste(_wood(rng), (0, 0), extra)
    img.paste(layer, (0, 0), body)

    # detail overlay: dark lines on body only
    ov = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    dark = _shade(tuple(int(c) for c in base), 0.55) + (255,)
    detail(ImageDraw.Draw(ov), dark if row["category"] != "sneakers" else _shade(sec, 1.0) + (255,))
    ov_mask = ImageChops.multiply(ov.split()[3], body)
    ov.putalpha(ov_mask)
    img.paste(ov, (0, 0), ov)

    # outline
    edge = ImageChops.subtract(body.filter(ImageFilter.MaxFilter(5)), body)
    img.paste(_shade(tuple(int(c) for c in base), 0.45), (0, 0), edge)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    img.save(path)


# ----------------------------------------------------------------------------- catalog
def build_catalog(n_per_cat: int | None = None, seed: int | None = None) -> pd.DataFrame:
    s = get_settings()
    rng = random.Random(seed if seed is not None else s.seed)
    rows: list[dict] = []
    i = 0
    for cat, spec in CATS.items():
        combos = [(sil, mat, "solid", c, "") for sil in spec["sil"] for mat in spec["mat"] for c in COLOR_NAMES]  # 54
        extra = [(sil, mat, pat, c) for sil in spec["sil"] for mat in spec["mat"] for pat in PATTERNS[1:]
                 for c in COLOR_NAMES]
        rng.shuffle(extra)
        n_extra = (n_per_cat or 90) - len(combos)
        for sil, mat, pat, c in extra[:max(0, n_extra)]:
            sec = rng.choice([x for x in COLOR_NAMES if x != c])
            combos.append((sil, mat, pat, c, sec))
        for sil, mat, pat, c, sec in combos:
            if pat == "solid":  # neutral accent
                sec = "white" if c in ("black", "charcoal", "navy blue", "burgundy") else "charcoal"
            style = rng.choice(spec["style"])
            lo, hi = spec["price"]
            price = round(rng.uniform(lo, hi) * MAT_PRICE.get(mat, 1.0) / 5) * 5 - 0.01
            margin = round(rng.uniform(0.15, 0.45), 3)
            pat_txt = "" if pat == "solid" else f" with {sec} {pat.replace('-', ' ')} detail"
            title = f"{c.title()} {mat.title()} {sil.title()}"
            desc = (f"A {style} {c} {mat} {sil}{pat_txt}. "
                    f"{pat.capitalize()} finish, crafted for {spec['noun']} lovers.")
            rows.append(dict(sku_id=f"SKU-{i:04d}", title=title, description=desc, category=cat, silhouette=sil,
                             color=c, secondary_color=sec, material=mat, style=style, pattern=pat,
                             price=float(price), margin=margin, in_stock=bool(rng.random() < 0.85),
                             image_path=f"images/SKU-{i:04d}.png"))
            i += 1
    return pd.DataFrame(rows)


def caption_for(r: dict | pd.Series) -> str:
    """Natural-language description of an SKU (used for t2i queries and as text anchors)."""
    pat = "" if r["pattern"] == "solid" else f" with {r['secondary_color']} {r['pattern'].replace('-', ' ')} pattern"
    return f"a {r['color']} {r['material']} {r['silhouette']}{pat}"


def _augment(img: Image.Image, rng: random.Random) -> Image.Image:
    w = img.width
    crop = rng.uniform(0.82, 0.95)
    cw = int(w * crop)
    x0, y0 = rng.randint(0, w - cw), rng.randint(0, w - cw)
    out = img.crop((x0, y0, x0 + cw, y0 + cw)).resize((SIZE, SIZE), Image.BICUBIC)
    a = np.asarray(out, np.float32) * rng.uniform(0.9, 1.1) + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6, (SIZE, SIZE, 3))
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def split_groups(df: pd.DataFrame, seed: int = 42, frac: float = 0.25) -> tuple[set, set]:
    """(category, silhouette, material) groups: held-out ones feed composed eval, rest feed combiner training."""
    groups = sorted({(r.category, r.silhouette, r.material) for r in df.itertuples()})
    rng = random.Random(seed)
    rng.shuffle(groups)
    k = max(1, int(len(groups) * frac))
    return set(groups[:k]), set(groups[k:])


def build_queries(df: pd.DataFrame, qdir: Path, seed: int = 42) -> list[dict]:
    rng = random.Random(seed + 1)
    s = get_settings()
    qdir.mkdir(parents=True, exist_ok=True)
    queries: list[dict] = []
    recs = df.to_dict("records")

    # 40 image-to-image: noisy crops of catalog images (stratified over categories)
    cats = list(CATS)
    for i in range(40):
        r = rng.choice([x for x in recs if x["category"] == cats[i % 6]])
        img = _augment(Image.open(s.data_dir / r["image_path"]).convert("RGB"), rng)
        p = f"queries/i2i_{i:02d}.png"
        img.save(s.data_dir / p)
        queries.append(dict(qid=f"i2i-{i:02d}", type="image", image_path=p, relevant=[r["sku_id"]],
                            expected=dict(category=r["category"], color=r["color"], silhouette=r["silhouette"],
                                          material=r["material"])))

    # 40 text-to-image: descriptions; relevant = all SKUs matching the attributes stated in the text
    for i in range(40):
        r = rng.choice([x for x in recs if x["category"] == cats[i % 6]])
        text = caption_for(r)
        rel = [x["sku_id"] for x in recs if x["category"] == r["category"] and x["color"] == r["color"]
               and x["material"] == r["material"] and x["silhouette"] == r["silhouette"]
               and (x["pattern"] == r["pattern"]) and (r["pattern"] == "solid" or x["secondary_color"] == r["secondary_color"])]
        queries.append(dict(qid=f"t2i-{i:02d}", type="text", text=text, relevant=rel,
                            expected=dict(category=r["category"], color=r["color"], silhouette=r["silhouette"],
                                          material=r["material"])))

    # 40 composed: solid ref + "in <target color>" -> same group, target color (held-out groups only)
    held, _ = split_groups(df, seed)
    solid = [x for x in recs if x["pattern"] == "solid" and (x["category"], x["silhouette"], x["material"]) in held]
    by_key = {(x["category"], x["silhouette"], x["material"], x["color"]): x for x in solid}
    templates = ["in {c}", "this one in {c}", "same style but in {c}", "{c} version of this"]
    for i in range(40):
        ref = rng.choice(solid)
        tc = rng.choice([c for c in COLOR_NAMES if c != ref["color"]])
        tgt = by_key[(ref["category"], ref["silhouette"], ref["material"], tc)]
        mod = rng.choice(templates).format(c=tc)
        mp = None
        if i % 4 == 3:  # price-constrained
            mp = float(math.ceil(tgt["price"] / 10) * 10 + 10)
            mod += f" under ${int(mp)}"
        queries.append(dict(qid=f"cmp-{i:02d}", type="composed", ref_sku=ref["sku_id"],
                            image_path=ref["image_path"], modifier=mod, target_color=tc, relevant=[tgt["sku_id"]],
                            max_price=mp,
                            expected=dict(category=tgt["category"], color=tc, silhouette=tgt["silhouette"],
                                          material=tgt["material"])))
    return queries


def generate(force: bool = False) -> pd.DataFrame:
    s = get_settings()
    cat_path, q_path = s.data_dir / "catalog.parquet", s.data_dir / "queries.json"
    if cat_path.exists() and q_path.exists() and not force:
        log.info("catalog already present (%s) - skipping generation", cat_path)
        return pd.read_parquet(cat_path)
    df = build_catalog(s.n_skus_per_category, s.seed)
    log.info("rendering %d product images -> %s", len(df), s.images_dir)
    for r in df.to_dict("records"):
        render_sku(r, s.data_dir / r["image_path"])
    df.to_parquet(cat_path, index=False)
    queries = build_queries(df, s.data_dir / "queries", s.seed)
    q_path.write_text(json.dumps(queries, indent=1))
    log.info("wrote catalog (%d SKUs) and %d queries", len(df), len(queries))
    return df


if __name__ == "__main__":
    generate(force=True)
