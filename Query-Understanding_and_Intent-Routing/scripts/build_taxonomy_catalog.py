"""Builds data/taxonomy.json and the 150-item mock data/sample_catalog.json (seeded, deterministic)."""
from __future__ import annotations

import json
import random
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

COLORS = {
    "Red": ["crimson", "burgundy", "scarlet", "maroon", "ruby", "wine red", "cherry"],
    "Blue": ["navy", "cobalt", "azure", "sky blue", "royal blue", "teal"],
    "Green": ["emerald", "olive", "sage", "forest green", "mint"],
    "Black": ["jet black", "onyx", "ebony"],
    "White": ["ivory", "off white", "snow", "pearl"],
    "Pink": ["blush", "rose", "fuchsia", "magenta", "salmon"],
    "Yellow": ["mustard", "lemon", "gold"],
    "Beige": ["tan", "sand", "khaki", "taupe", "nude"],
    "Gray": ["grey", "charcoal", "slate", "silver"],
    "Purple": ["lavender", "violet", "plum", "lilac"],
    "Brown": ["chocolate", "camel", "mocha", "walnut"],
    "Orange": ["coral", "tangerine", "rust", "peach"],
}
MATERIALS = {
    "Cotton": ["cotton", "organic cotton"],
    "Linen": ["linen"],
    "Silk": ["silk", "satin"],
    "Leather": ["leather", "suede", "faux leather"],
    "Velvet": ["velvet", "velour"],
    "Mesh": ["mesh", "knit"],
    "Wool": ["wool", "cashmere"],
    "Polyester": ["polyester", "nylon"],
    "Wood": ["wood", "oak", "walnut wood"],
    "Metal": ["metal", "steel", "aluminum"],
    "Glass": ["glass"],
    "Plastic": ["plastic"],
}
OCCASIONS = {
    "Wedding": ["wedding", "bridal", "bridesmaid"],
    "Party": ["party", "cocktail", "night out"],
    "Casual": ["casual", "everyday", "weekend"],
    "Work": ["work", "office", "business"],
    "Beach": ["beach", "vacation", "resort"],
    "Summer": ["summer", "summer wedding", "hot weather"],
    "Winter": ["winter", "cold weather"],
    "Gym": ["gym", "workout", "training"],
    "Trail": ["trail", "hiking", "off road"],
    "Marathon": ["marathon", "long distance", "race day"],
    "Commute": ["commute", "travel", "flight"],
    "Gaming": ["gaming", "esports"],
    "Living Room": ["living room", "lounge"],
    "Bedroom": ["bedroom"],
    "Daily Skincare": ["daily use", "morning routine", "night routine"],
    "Gift": ["gift", "birthday", "anniversary"],
}
ATTRIBUTES = [
    "sleeveless", "backless", "long sleeve", "strapless", "waterproof", "wireless", "noise canceling",
    "lightweight", "breathable", "cushioned", "foldable", "ergonomic", "fragrance free", "oil free",
    "vegan", "reclining", "adjustable", "bluetooth", "wired", "sustainable",
]
VERTICALS = {
    "apparel_dresses": {
        "ranker": "ltr_apparel_v2",
        "categories": {"Dresses": ["dress", "dresses", "gown", "maxi dress", "maxi", "midi dress", "sundress", "frock", "cocktail dress"]},
        "brands": {"Zara": ["zara"], "Reformation": ["reformation"], "Anthropologie": ["anthropologie"],
                   "Mango": ["mango"], "Aritzia": ["aritzia"], "Lulus": ["lulus"]},
        "price": (25, 220),
    },
    "footwear_running": {
        "ranker": "ltr_footwear_v1",
        "categories": {"Running Shoes": ["running shoes", "trail running shoes", "sneakers", "trainers", "runners", "running shoe"]},
        "brands": {"Nike": ["nike"], "Adidas": ["adidas"], "Brooks": ["brooks"], "Hoka": ["hoka"],
                   "Asics": ["asics"], "Saucony": ["saucony"], "New Balance": ["new balance"]},
        "price": (45, 260),
    },
    "electronics_audio": {
        "ranker": "ltr_electronics_v3",
        "categories": {"Headphones": ["headphones", "headset", "over ear headphones"],
                       "Earbuds": ["earbuds", "earphones", "airpods", "in ear"],
                       "Speakers": ["speaker", "speakers", "soundbar", "bluetooth speaker"]},
        "brands": {"Sony": ["sony"], "Bose": ["bose"], "Sennheiser": ["sennheiser"], "JBL": ["jbl"],
                   "Apple": ["apple"], "Anker": ["anker"], "Jabra": ["jabra"]},
        "price": (20, 400),
    },
    "home_furniture": {
        "ranker": "ltr_home_v1",
        "categories": {"Sofas": ["sofa", "couch", "sectional", "loveseat"],
                       "Tables": ["table", "coffee table", "desk", "dining table"],
                       "Chairs": ["chair", "armchair", "office chair", "recliner"]},
        "brands": {"IKEA": ["ikea"], "West Elm": ["west elm"], "Ashley": ["ashley"], "Wayfair": ["wayfair"],
                   "Article": ["article"], "Herman Miller": ["herman miller"]},
        "price": (80, 1800),
    },
    "beauty_skincare": {
        "ranker": "ltr_beauty_v1",
        "categories": {"Moisturizers": ["moisturizer", "face cream", "moisturiser", "lotion"],
                       "Serums": ["serum", "face serum", "vitamin c serum"],
                       "Sunscreen": ["sunscreen", "spf", "sun cream"]},
        "brands": {"CeraVe": ["cerave"], "Neutrogena": ["neutrogena"], "La Roche-Posay": ["la roche posay", "la roche-posay"],
                   "The Ordinary": ["the ordinary", "ordinary"], "Olay": ["olay"], "Clinique": ["clinique"]},
        "price": (8, 90),
    },
    "general_fallback": {"ranker": "ltr_general_v1", "categories": {}, "brands": {}, "price": (5, 100)},
}

# per-vertical compatible catalog attribute pools
POOLS = {
    "apparel_dresses": dict(colors=list(COLORS)[:10], materials=["Cotton", "Linen", "Silk", "Velvet", "Polyester"],
                            occasions=["Wedding", "Party", "Casual", "Work", "Beach", "Summer"],
                            attrs=["sleeveless", "backless", "long sleeve", "strapless", "lightweight", "breathable", "sustainable"]),
    "footwear_running": dict(colors=["Black", "White", "Blue", "Gray", "Red", "Green", "Orange", "Yellow"], materials=["Mesh", "Polyester", "Leather"],
                             occasions=["Trail", "Marathon", "Gym", "Casual"],
                             attrs=["waterproof", "lightweight", "breathable", "cushioned"]),
    "electronics_audio": dict(colors=["Black", "White", "Blue", "Gray", "Red", "Pink"], materials=["Plastic", "Metal", "Leather"],
                              occasions=["Gym", "Commute", "Gaming", "Work"],
                              attrs=["wireless", "noise canceling", "bluetooth", "wired", "waterproof", "foldable"]),
    "home_furniture": dict(colors=["Gray", "Beige", "Brown", "Black", "White", "Green", "Blue"], materials=["Wood", "Metal", "Velvet", "Leather", "Linen", "Glass"],
                           occasions=["Living Room", "Bedroom", "Work"],
                           attrs=["reclining", "adjustable", "ergonomic", "foldable", "sustainable"]),
    "beauty_skincare": dict(colors=["White", "Pink", "Yellow"], materials=["Glass", "Plastic"],
                            occasions=["Daily Skincare", "Summer", "Winter"],
                            attrs=["fragrance free", "oil free", "vegan", "sustainable"]),
}
TITLE_NOUN = {"Dresses": "Dress", "Running Shoes": "Running Shoes", "Headphones": "Headphones", "Earbuds": "Earbuds",
              "Speakers": "Speaker", "Sofas": "Sofa", "Tables": "Table", "Chairs": "Chair",
              "Moisturizers": "Moisturizer", "Serums": "Serum", "Sunscreen": "Sunscreen SPF 50"}
STYLE = {"apparel_dresses": ["Maxi", "Midi", "Wrap", "A-Line", "Slip", "Bodycon"], "footwear_running": ["Trail", "Road", "Racer", "Stability"],
         "electronics_audio": ["Pro", "Studio", "Air", "Max", "Lite"], "home_furniture": ["Modern", "Classic", "Nordic", "Compact"],
         "beauty_skincare": ["Hydrating", "Barrier", "Brightening", "Daily"]}


def build() -> None:
    taxonomy = {
        "verticals": {v: {"ranker": d["ranker"], "categories": d["categories"], "brands": d["brands"]} for v, d in VERTICALS.items()},
        "colors": COLORS, "materials": MATERIALS, "occasions": OCCASIONS, "attributes": ATTRIBUTES,
    }
    (DATA / "taxonomy.json").write_text(json.dumps(taxonomy, indent=2), encoding="utf-8")

    rng = random.Random(7)
    items = []
    per_v = {"apparel_dresses": 28, "footwear_running": 26, "electronics_audio": 30, "home_furniture": 26, "beauty_skincare": 30}
    for v, n in per_v.items():
        d, pool = VERTICALS[v], POOLS[v]
        cats = list(d["categories"])
        brands = list(d["brands"])
        lo, hi = d["price"]
        for _ in range(n):
            cat, brand = rng.choice(cats), rng.choice(brands)
            color, mat = rng.choice(pool["colors"]), rng.choice(pool["materials"])
            attrs = rng.sample(pool["attrs"], k=rng.randint(1, 3))
            occ = rng.sample(pool["occasions"], k=rng.randint(1, 2))
            price = round(rng.uniform(lo, hi) / 5) * 5 - 0.01
            items.append({
                "id": f"SKU{len(items) + 1:04d}",
                "title": f"{brand} {rng.choice(STYLE[v])} {color} {mat} {TITLE_NOUN[cat]}",
                "vertical": v, "category": cat, "brand": brand, "color": color, "material": mat,
                "price": round(max(price, lo), 2), "occasions": occ, "attributes": attrs,
                "rating": round(rng.uniform(3.4, 4.9), 1),
            })
    # curated items so the documented demo queries return meaningful results
    def cur(v, brand, color, mat, cat, price, occ, attrs, style):
        items.append({"id": f"SKU{len(items) + 1:04d}", "title": f"{brand} {style} {color} {mat} {TITLE_NOUN[cat]}", "vertical": v,
                      "category": cat, "brand": brand, "color": color, "material": mat, "price": price, "occasions": occ,
                      "attributes": attrs, "rating": round(rng.uniform(4.2, 4.9), 1)})
    cur("apparel_dresses", "Reformation", "Red", "Silk", "Dresses", 44.99, ["Wedding", "Summer"], ["lightweight"], "Midi")
    cur("apparel_dresses", "Zara", "Red", "Cotton", "Dresses", 39.99, ["Wedding", "Party"], ["sleeveless"], "Maxi")
    cur("apparel_dresses", "Lulus", "Red", "Polyester", "Dresses", 48.99, ["Summer", "Party"], ["backless"], "Wrap")
    cur("electronics_audio", "Bose", "Black", "Plastic", "Headphones", 129.99, ["Commute"], ["wireless", "noise canceling"], "Pro")
    cur("electronics_audio", "Sennheiser", "Gray", "Metal", "Headphones", 119.99, ["Work"], ["wireless", "noise canceling"], "Studio")
    cur("electronics_audio", "Sony", "Black", "Plastic", "Headphones", 99.99, ["Commute"], ["wireless", "noise canceling"], "Lite")
    cur("electronics_audio", "JBL", "Blue", "Plastic", "Headphones", 79.99, ["Gym"], ["wireless", "noise canceling"], "Air")
    cur("footwear_running", "Brooks", "Blue", "Mesh", "Running Shoes", 119.99, ["Trail"], ["waterproof", "cushioned"], "Trail")
    cur("footwear_running", "Hoka", "Black", "Mesh", "Running Shoes", 139.99, ["Trail"], ["waterproof", "lightweight"], "Trail")
    cur("footwear_running", "Nike", "Gray", "Polyester", "Running Shoes", 99.99, ["Trail", "Gym"], ["waterproof"], "Trail")
    (DATA / "sample_catalog.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"taxonomy.json written; catalog items: {len(items)}")


if __name__ == "__main__":
    build()
