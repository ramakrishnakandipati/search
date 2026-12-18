"""Deterministic synthetic long-tail query generator with exact BIO silver labels.

Run:  python -m src.data_gen.synthetic_queries [--n 2400] [--use-llm]
Writes data/{train,val,test,ood_test}.jsonl.  `--use-llm` appends teacher-labelled rows when the
local qwen3-vl-30b-a3b-instruct server is reachable (otherwise it is skipped with a log line).
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from typing import Callable

from src.config import load_config, path
from src.utils.logger import get_logger

log = get_logger("synthetic")
TAX = json.loads(open(path("data", "taxonomy.json"), encoding="utf-8").read())

LEAD_IN_ID = ["", "", "", "i want", "looking for", "show me", "need a", "find me", "best", "affordable", "good", "women's", "mens", "i need"]
LEAD_IN_OOD = ["can you recommend", "anyone know a", "i am shopping for", "what is a decent", "searching for", "help me pick"]
SIZES = ["size 10", "size m", "size 8", "xl", "size 7.5", "32 inch", "queen size", "size large"]
FILLER_TAIL = ["with free shipping", "on sale", "fast delivery", "that ships today", "for my sister"]
GENERAL = [
    "gift ideas for mom", "something nice for my birthday", "what is new this week", "best sellers", "help me find a present",
    "track my order", "return policy", "cheap stuff under $20", "trending products", "surprise me", "what should i buy",
    "deals of the day", "customer favorites", "gift card", "anything on sale", "unique present for dad", "top rated items",
    "store hours", "new arrivals under $30", "holiday gift guide", "good stuff", "things for the house", "last minute gift",
]
GENERAL_PRICE_ONLY = ["{color} under ${n}", "something {color} over ${n}", "{color} things between ${a} and ${b}", "gift under ${n}"]


@dataclass
class Row:
    tokens: list[str]
    tags: list[str]
    vertical: str


def _span(words: str, label: str | None) -> list[tuple[str, str]]:
    toks = words.split()
    if label is None:
        return [(t, "O") for t in toks]
    return [(t, f"{'B' if i == 0 else 'I'}-{label}") for i, t in enumerate(toks)]


def _price(rng: random.Random, lo: float, hi: float) -> list[tuple[str, str]]:
    def amt() -> int:
        return int(max(5, round(rng.uniform(lo, hi) / 5) * 5))
    kind = rng.choice(["under", "under", "less", "below", "over", "above", "between", "dash", "upto", "atleast", "bucks"])
    n = amt()
    if kind == "under":
        return _span(f"under ${n}", "PRICE_EXPR")
    if kind == "less":
        return _span(f"less than {n} bucks", "PRICE_EXPR")
    if kind == "below":
        return _span(f"below {n} dollars", "PRICE_EXPR")
    if kind == "over":
        return _span(f"over ${n}", "PRICE_EXPR")
    if kind == "above":
        return _span(f"above {n}", "PRICE_EXPR")
    if kind == "upto":
        return _span(f"up to ${n}", "PRICE_EXPR")
    if kind == "atleast":
        return _span(f"at least ${n}", "PRICE_EXPR")
    if kind == "bucks":
        return _span(f"{n} bucks", "PRICE_EXPR")
    a, b = sorted((amt(), amt() + 10))
    if kind == "between":
        return _span(f"between ${a} and ${b}", "PRICE_EXPR")
    return _span(f"${a}-${b}", "PRICE_EXPR")


class Gen:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def pick_alias(self, table: dict[str, list[str]], canonical: str | None = None) -> tuple[str, str]:
        c = canonical or self.rng.choice(list(table))
        pool = [c.lower()] + table[c]
        return c, self.rng.choice(pool)

    def vertical_row(self, vertical: str, form: int, ood: bool) -> Row:
        rng = self.rng
        v = TAX["verticals"][vertical]
        cat_c = rng.choice(list(v["categories"]))
        cat = rng.choice([cat_c.lower()] + v["categories"][cat_c])
        brand_c = rng.choice(list(v["brands"]))
        brand = rng.choice([brand_c.lower()] + v["brands"][brand_c])
        _, color = self.pick_alias(TAX["colors"])
        _, material = self.pick_alias(TAX["materials"])
        _, occ = self.pick_alias(TAX["occasions"])
        lo, hi = {"apparel_dresses": (25, 220), "footwear_running": (45, 260), "electronics_audio": (20, 400),
                  "home_furniture": (80, 1800), "beauty_skincare": (8, 90)}[vertical]
        attrs_pool = {"apparel_dresses": ["sleeveless", "backless", "long sleeve", "strapless", "lightweight"],
                      "footwear_running": ["waterproof", "lightweight", "breathable", "cushioned"],
                      "electronics_audio": ["wireless", "noise canceling", "bluetooth", "waterproof", "foldable"],
                      "home_furniture": ["reclining", "adjustable", "ergonomic", "foldable"],
                      "beauty_skincare": ["fragrance free", "oil free", "vegan"]}[vertical]
        attr = rng.choice(attrs_pool)
        lead_pool = LEAD_IN_OOD if ood else LEAD_IN_ID

        chunks: list[list[tuple[str, str]]] = []
        mods: list[list[tuple[str, str]]] = []
        if rng.random() < 0.65:
            mods.append(_span(color, "COLOR"))
        if rng.random() < 0.30:
            mods.append(_span(material, "MATERIAL"))
        if rng.random() < 0.35:
            mods.append(_span(brand, "BRAND"))
        if rng.random() < 0.40:
            mods.append(_span(attr, None))
        rng.shuffle(mods)
        head = _span(cat, "CATEGORY")
        tail: list[list[tuple[str, str]]] = []
        if rng.random() < 0.55:
            tail.append(_span("for", None) + _span(occ, "OCCASION"))
        if rng.random() < 0.20:
            tail.append(_span(rng.choice(SIZES), None))
        if rng.random() < 0.12:
            tail.append(_span(rng.choice(FILLER_TAIL), None))
        # negation
        neg_candidates = []
        other_brands = [b for b in v["brands"] if b != brand_c]
        neg_candidates.append(rng.choice(other_brands) if other_brands else "")
        neg_candidates.append(rng.choice([m for m in TAX["materials"] if m != material.title()]))
        neg_candidates.append(rng.choice([a for a in attrs_pool if a != attr]))
        if rng.random() < 0.32:
            tgt = rng.choice([t for t in neg_candidates if t])
            cue = rng.choice(["not", "not", "no", "without", "except", "excluding"])
            tail.append(_span(f"{cue} {tgt.lower()}", "NEGATION"))
        price = _price(rng, lo, hi) if rng.random() < 0.7 else None

        # forms: 0 front-price, 1 back-price, 2 brand-first, 3 compact, 4 long conversational, 5/6 OOD structures
        if form in (0, 4):
            if price:
                chunks.append(price)
        lead = rng.choice(lead_pool)
        if form == 4 or ood:
            lead = rng.choice(lead_pool + ["i am looking for a really nice", "my friend recommended"])
        if lead:
            chunks.append(_span(lead, None))
        if form == 2 and rng.random() < 0.8:
            chunks.append(_span(brand, "BRAND"))
            mods = [m for m in mods if not (m and m[0][1].endswith("BRAND"))]
        if form == 6:  # head first, modifiers after (postmodified) -- unseen ordering
            chunks.append(head)
            for m in mods:
                chunks.append(_span("in", None) + m)
        else:
            chunks.extend(mods)
            chunks.append(head)
        rng.shuffle(tail)
        if form in (1, 2, 3, 5) and price:
            tail.insert(rng.randint(0, len(tail)), price)
        chunks.extend(tail)
        if form == 4 and rng.random() < 0.6:
            chunks.append(_span(rng.choice(["thanks", "please", "if possible", "asap"]), None))
        flat = [p for c in chunks for p in c]
        return Row([w for w, _ in flat], [t for _, t in flat], vertical)

    def general_row(self) -> Row:
        rng = self.rng
        if rng.random() < 0.45:
            q = rng.choice(GENERAL)
            toks, tags = [], []
            if "$" in q:
                words = q.split()
                for i, w in enumerate(words):
                    toks.append(w)
                pr = None
                # tag "under $20" / "under $30"
                for i, w in enumerate(words):
                    tags.append("O")
                for i, w in enumerate(words):
                    if w.startswith("$"):
                        tags[i] = "I-PRICE_EXPR"
                        if i > 0 and words[i - 1] in ("under", "over", "below", "above"):
                            tags[i - 1] = "B-PRICE_EXPR"
                        else:
                            tags[i] = "B-PRICE_EXPR"
                return Row(toks, tags, "general_fallback")
            return Row(q.split(), ["O"] * len(q.split()), "general_fallback")
        tpl = rng.choice(GENERAL_PRICE_ONLY)
        _, color = self.pick_alias(TAX["colors"])
        a, b = sorted((rng.randint(10, 80), rng.randint(90, 200)))
        n = rng.randint(10, 150)
        text = tpl.format(color=color, n=n, a=a, b=b)
        out: list[tuple[str, str]] = []
        words = text.split()
        i = 0
        while i < len(words):
            w = words[i]
            if w in ("under", "over") and i + 1 < len(words) and words[i + 1].startswith("$"):
                out += _span(f"{w} {words[i + 1]}", "PRICE_EXPR"); i += 2
            elif w == "between":
                out += _span(" ".join(words[i:i + 4]), "PRICE_EXPR"); i += 4
            elif w == color.split()[0] and not out or (color.split()[0] == w and "COLOR" not in "".join(t for _, t in out)):
                n_c = len(color.split())
                out += _span(" ".join(words[i:i + n_c]), "COLOR"); i += n_c
            else:
                out.append((w, "O")); i += 1
        return Row([w for w, _ in out], [t for _, t in out], "general_fallback")


def add_typos(rng: random.Random, row: Row, p: float = 0.08) -> Row:
    toks = []
    for w, t in zip(row.tokens, row.tags):
        if len(w) >= 6 and w.isalpha() and t != "O" and rng.random() < p or len(w) >= 6 and w.isalpha() and rng.random() < p / 2:
            i = rng.randint(1, len(w) - 2)
            op = rng.choice(["drop", "swap", "dup"])
            if op == "drop":
                w = w[:i] + w[i + 1:]
            elif op == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            else:
                w = w[:i] + w[i] + w[i:]
        toks.append(w)
    return Row(toks, row.tags, row.vertical)


def generate(n: int, seed: int, forms: tuple[int, ...], ood: bool = False) -> list[dict]:
    g = Gen(seed)
    rng = g.rng
    verts = [v for v in TAX["verticals"] if v != "general_fallback"]
    seen: set[str] = set()
    rows: list[dict] = []
    guard = 0
    while len(rows) < n and guard < n * 40:
        guard += 1
        if rng.random() < 0.10:
            row = g.general_row()
        else:
            row = g.vertical_row(verts[len(rows) % len(verts)], rng.choice(forms), ood)
        row = add_typos(rng, row, 0.10 if ood else 0.07)
        q = " ".join(row.tokens)
        if q in seen or not row.tokens:
            continue
        seen.add(q)
        rows.append({"id": f"{'ood' if ood else 'q'}{seed}-{len(rows):05d}", "query": q, "tokens": row.tokens,
                     "tags": row.tags, "vertical": row.vertical, "source": "template"})
    return rows


def write_jsonl(rows: list[dict], p) -> None:
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    cfg = load_config()["train"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=cfg["n_queries"])
    ap.add_argument("--ood", type=int, default=240)
    ap.add_argument("--seed", type=int, default=cfg["seed"])
    ap.add_argument("--use-llm", action="store_true", help="enrich with qwen3-vl teacher labels if the server is reachable")
    ap.add_argument("--llm-n", type=int, default=200)
    args = ap.parse_args()

    rows = generate(args.n, args.seed, forms=(0, 1, 2, 3, 4))
    ood = generate(args.ood, args.seed + 99, forms=(5, 6), ood=True)
    ood_q = {r["query"] for r in ood}
    rows = [r for r in rows if r["query"] not in ood_q]
    if args.use_llm:
        from src.data_gen.llm_distiller import LLMTeacher
        teacher = LLMTeacher()
        if teacher.is_online():
            raw = [r["query"] for r in generate(args.llm_n, args.seed + 7, forms=(0, 1, 2, 3, 4))]
            extra = teacher.annotate_many(raw)
            log.info("teacher labelled %d extra rows", len(extra))
            rows += extra
        else:
            log.info("LLM teacher offline -> using deterministic silver labels only")
    random.Random(args.seed).shuffle(rows)
    n_val, n_test = int(len(rows) * cfg["val_frac"]), int(len(rows) * cfg["test_frac"])
    splits = {"test": rows[:n_test], "val": rows[n_test:n_test + n_val], "train": rows[n_test + n_val:], "ood_test": ood}
    for name, rs in splits.items():
        write_jsonl(rs, path("data", f"{name}.jsonl"))
    total = sum(len(v) for k, v in splits.items())
    log.info("wrote %s (total %d)", {k: len(v) for k, v in splits.items()}, total)
    print({k: len(v) for k, v in splits.items()}, "total", total)


if __name__ == "__main__":
    main()
