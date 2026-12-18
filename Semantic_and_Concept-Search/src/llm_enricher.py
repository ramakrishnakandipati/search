"""Local Qwen3-coder (OpenAI-compatible) client: catalog enrichment, query parsing, synthetic pairs.

Every public function degrades to a deterministic rule-based fallback when the server is offline.
Results carry a ``source`` field: ``"llm"`` or ``"fallback"``.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from config.settings import get_settings
from src.logging_utils import get_logger, log_event

log = get_logger("llm")

# --------------------------------------------------------------------------------------
# Rule-based knowledge used by fallbacks. Deliberately generic domain knowledge keyed on
# product attributes (never on benchmark queries).
# --------------------------------------------------------------------------------------
CATEGORY_SYNONYMS = {
    "Trail Running": ["trail sneakers", "off-road runners", "dirt-path footwear", "mountain running kicks"],
    "Road Running": ["road sneakers", "pavement runners", "daily trainers", "jogging footwear"],
    "Hiking Boots": ["trekking footwear", "ankle boots for walking", "backcountry boots", "mountain walking footwear"],
    "Waterproof Outerwear": ["rain coat", "storm layer", "wet-weather jacket", "foul-weather outer layer"],
    "Camping Gear": ["outdoor camp equipment", "overnight gear", "backcountry kit", "wilderness equipment"],
    "Recovery Footwear": ["post-workout sandals", "comfy slip-ons", "after-exercise footwear", "casual cushioned slippers"],
}

TERRAIN_CONTEXT = {
    "soft ground": ["soft wet earth", "boggy terrain", "slippery turf", "loose ground"],
    "technical terrain": ["rocky ridgelines", "steep rugged slopes", "scree and boulders", "mountain paths"],
    "mixed terrain": ["varied surfaces", "forest tracks", "gravel and dirt", "rolling countryside"],
    "light trail": ["gentle dirt paths", "park trails", "gravel roads"],
    "wet terrain": ["rainy forest", "stream crossings", "damp conditions"],
    "ultra distance": ["very long events", "all-day mountain races", "multi-hour efforts"],
    "pavement daily": ["sidewalks and asphalt", "daily training", "easy road miles"],
    "pavement tempo": ["fast road workouts", "track sessions", "speed work"],
    "pavement racing": ["road races", "marathon day", "personal best attempts"],
    "day hike": ["weekend walks", "short scenic hikes", "park outings"],
    "backcountry": ["multi-day treks", "remote wilderness", "heavy pack carrying"],
    "alpine": ["high mountains", "snow and ice", "summit days"],
    "everyday": ["city commuting", "rainy errands", "daily wear"],
    "ultralight": ["fast-and-light adventures", "weight-conscious packing"],
    "cold": ["freezing temperatures", "winter outings"],
    "arctic": ["polar conditions", "extreme cold"],
    "backpacking": ["multi-day trips", "overnight wilderness trips", "weekend treks"],
    "car camping": ["family campgrounds", "short drives to a campsite"],
    "forest": ["wooded campsites", "between trees"],
    "night": ["after dark", "night-time navigation"],
    "remote": ["off-grid areas", "no cell coverage"],
    "post-run": ["after a workout", "recovering tired legs", "post-race relaxation"],
    "casual": ["around the house", "relaxed days", "everyday comfort"],
    "water": ["rivers and lakes", "beach and shower"],
}

# keyword in description/specs -> (use case / problem-solution phrases, synonyms)
FEATURE_KNOWLEDGE = [
    (r"\blugs?\b|\bstuds?\b|traction|grip", ["grip on slippery ground", "keeps you from sliding on wet surfaces"], ["grippy", "traction", "sure-footed"]),
    (r"rock plate|rock guard|rock shield|protective", ["protects feet from sharp stones"], ["rock protection", "stone bruise guard"]),
    (r"gore-tex|waterproof|membrane|taped|dwr|dry", ["stay dry when it rains", "keeps water out"], ["rainproof", "weatherproof", "water-resistant", "stormproof"]),
    (r"cushion|plush|max-cushion|stack|soft foam|zoomx|cloud", ["comfort over long distances", "reduces impact on joints"], ["cushy", "plush", "soft landing"]),
    (r"carbon|plate|energy return|responsive|race", ["faster race times", "efficient toe-off"], ["speedy", "racing", "fast"]),
    (r"wide toe box|foot-shaped|zero-drop", ["lets toes spread naturally", "comfortable for wide feet"], ["roomy", "natural fit"]),
    (r"lightweight|ultralight|feather|packable|\b\d(\.\d)? oz\b", ["saves weight in your pack", "easy to carry"], ["light", "featherweight", "compact"]),
    (r"arch support|orthotic|contoured|footbed", ["relieves foot fatigue", "supports aching arches"], ["supportive", "orthopedic"]),
    (r"insulat|down|loft|coreloft", ["keeps you warm in the cold"], ["warm", "cozy", "thermal"]),
    (r"leather|full-grain|nubuck", ["lasts many seasons"], ["durable", "long-lasting"]),
    (r"vent|breathable|mesh|knit", ["keeps feet or body cool"], ["airy", "ventilated"]),
    (r"crampon|mountaineering|ice", ["technical winter mountaineering"], ["rigid", "expedition"]),
    (r"stove|boil|filter|headlamp|poles", ["makes backcountry life easier"], ["gadget", "essential"]),
]

QUERY_EXPANSIONS = {
    r"\bmud(dy)?\b": "soft ground aggressive deep lugs traction wet",
    r"\bdownpour|drizzle|rain|storm|sleet\b": "waterproof rain jacket shell",
    r"\bcold|freez|winter|snow|ice\b": "insulated cold weather",
    r"\bhot|summer|warm weather\b": "breathable ventilated lightweight",
    r"\bultralight|lightweight|feather\b": "ultralight lightweight packable",
    r"\bwide feet|toe.?splay|roomy\b": "wide toe box foot-shaped",
    r"\bmarathon|race|racing|pb\b": "carbon plate racing responsive",
    r"\btrek|trail|mountain|hike\b": "hiking trail backcountry",
}

JSON_SYSTEM = "You are a precise retail catalog assistant. Reply with a single valid JSON object only. No prose, no code fences."


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------
class LLMClient:
    def __init__(self):
        self.s = get_settings()
        self._client = None
        self._health = (0.0, False)
        self._lock = threading.Lock()

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.s.llm_base_url, api_key=self.s.llm_api_key,
                                  timeout=self.s.llm_timeout, max_retries=0)
        return self._client

    def health(self, force: bool = False) -> dict:
        """Cached (30 s) health probe with a short timeout so offline mode stays fast."""
        with self._lock:
            ts, ok = self._health
            if not force and time.time() - ts < 30:
                return {"online": ok, "base_url": self.s.llm_base_url, "model": self.s.llm_model_name, "cached": True}
            t0 = time.time()
            err = None
            try:
                from openai import OpenAI
                probe = OpenAI(base_url=self.s.llm_base_url, api_key=self.s.llm_api_key, timeout=2.0, max_retries=0)
                models = [m.id for m in probe.models.list().data]
                ok = True
            except Exception as e:  # noqa: BLE001
                ok, models, err = False, [], f"{type(e).__name__}: {str(e)[:120]}"
            self._health = (time.time(), ok)
            return {"online": ok, "base_url": self.s.llm_base_url, "model": self.s.llm_model_name,
                    "available_models": models[:5], "error": err, "latency_ms": round((time.time() - t0) * 1000, 1)}

    def online(self) -> bool:
        return self.health()["online"]

    def chat_json(self, user: str, max_tokens: int = 700, temperature: float = 0.2) -> dict:
        resp = self.client.chat.completions.create(
            model=self.s.llm_model_name, temperature=temperature, max_tokens=max_tokens,
            messages=[{"role": "system", "content": JSON_SYSTEM}, {"role": "user", "content": user}])
        return extract_json(resp.choices[0].message.content or "")


_client_singleton: LLMClient | None = None


def get_client() -> LLMClient:
    global _client_singleton
    if _client_singleton is None:
        _client_singleton = LLMClient()
    return _client_singleton


def check_llm_health(force: bool = False) -> dict:
    return get_client().health(force=force)


def extract_json(text: str) -> dict:
    """Robustly pull the first JSON object out of model output (handles fences/prose/trailing commas)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    cand = re.sub(r",\s*([}\]])", r"\1", text[start:i + 1])
                    try:
                        return json.loads(cand)
                    except Exception:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no valid JSON object in model output")


# --------------------------------------------------------------------------------------
# Enrichment
# --------------------------------------------------------------------------------------
def _dedupe(xs: list[str]) -> list[str]:
    seen, out = set(), []
    for x in xs:
        x = str(x).strip()
        if x and x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out


def rule_enrich(item: dict) -> dict:
    text = f"{item.get('description', '')} {item.get('technical_specs', '')} {item.get('title', '')}".lower()
    uses, syns = [], []
    for pat, u, sy in FEATURE_KNOWLEDGE:
        if re.search(pat, text):
            uses += u
            syns += sy
    terr = TERRAIN_CONTEXT.get(item.get("terrain", ""), [item.get("terrain", "")])
    syns = CATEGORY_SYNONYMS.get(item.get("category", ""), []) + syns
    if item.get("waterproof"):
        uses.append("stay dry in wet weather")
        syns += ["waterproof", "rain-ready"]
    return {"use_cases": _dedupe(uses)[:6], "terrain_contexts": _dedupe(terr)[:5],
            "buyer_synonyms": _dedupe(syns)[:10]}


def _enriched_text(item: dict, e: dict) -> str:
    return (f"{item['title']}. {item.get('description', '')} "
            f"Best for: {'; '.join(e['use_cases'])}. Terrain and conditions: {'; '.join(e['terrain_contexts'])}. "
            f"Shoppers also call it: {', '.join(e['buyer_synonyms'])}.")


def _cache_path(item: dict) -> Path:
    s = get_settings()
    h = hashlib.sha1(f"{s.llm_model_name}|{item['title']}|{item.get('description', '')}".encode()).hexdigest()
    return s.enriched_dir / "cache" / f"{h}.json"


def enrich_item(item: dict, use_llm: bool = True) -> dict:
    """Return the item with enrichment fields added (non-destructive)."""
    out = dict(item)
    cp = _cache_path(item)
    e, source = None, "fallback"
    if use_llm and cp.exists():
        try:
            e, source = json.loads(cp.read_text(encoding="utf-8")), "llm"
        except Exception:
            e = None
    if e is None and use_llm and get_client().online():
        prompt = (
            "Enrich this retail SKU for semantic search. Add shopper-oriented language that does NOT repeat the title.\n"
            f"SKU: {json.dumps({k: item.get(k) for k in ('title', 'brand', 'category', 'terrain', 'waterproof', 'price', 'description', 'technical_specs')})}\n"
            'Return JSON: {"use_cases": [3-5 problem/solution phrases], "terrain_contexts": [3-5 conditions or places], '
            '"buyer_synonyms": [6-10 colloquial words a shopper might type instead of the product name]}')
        try:
            raw = get_client().chat_json(prompt)
            e = {k: _dedupe(raw.get(k, []))[:10] for k in ("use_cases", "terrain_contexts", "buyer_synonyms")}
            if not any(e.values()):
                raise ValueError("empty enrichment")
            cp.write_text(json.dumps(e, ensure_ascii=False), encoding="utf-8")
            source = "llm"
        except Exception as ex:  # noqa: BLE001
            log.warning("LLM enrichment failed for %s (%s); using fallback", item.get("sku"), ex)
            e = None
    if e is None:
        e, source = rule_enrich(item), "fallback"
    out.update(e)
    out["enriched_text"] = _enriched_text(item, e)
    out["enrichment_source"] = source
    return out


def enrich_catalog_batch(items: list[dict], use_llm: bool = True, workers: int | None = None,
                         write: bool = True) -> list[dict]:
    s = get_settings()
    online = use_llm and get_client().online()
    workers = workers or s.llm_workers
    t0 = time.time()
    if online:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            out = list(ex.map(lambda it: enrich_item(it, True), items))
    else:
        out = [enrich_item(it, False) for it in items]
    if write:
        with open(s.enriched_dir / "catalog_enriched.jsonl", "w", encoding="utf-8") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_llm = sum(r["enrichment_source"] == "llm" for r in out)
    log_event("catalog_enrichment", records=len(out), llm=n_llm, fallback=len(out) - n_llm,
              llm_online=online, seconds=round(time.time() - t0, 2))
    return out


# --------------------------------------------------------------------------------------
# Query understanding
# --------------------------------------------------------------------------------------
def rule_parse_query(q: str) -> dict:
    ql = q.lower()
    max_price = None
    m = re.search(r"(?:under|below|less than|cheaper than|up to|max(?:imum)?|<=?)\s*\$?\s*(\d+(?:\.\d+)?)", ql) \
        or re.search(r"\$\s*(\d+(?:\.\d+)?)\s*(?:or less|max|budget)", ql)
    if m:
        max_price = float(m.group(1))
    wp = True if re.search(r"water.?proof|rain.?proof|gore.?tex|weather.?proof", ql) else None
    stock = bool(re.search(r"in[- ]stock|available (now|today)|ready to ship", ql))
    extra = [exp for pat, exp in QUERY_EXPANSIONS.items() if re.search(pat, ql)]
    cleaned = re.sub(r"(?:under|below|less than|up to|max(?:imum)?)\s*\$?\s*\d+(?:\.\d+)?|in[- ]stock", "", q, flags=re.I).strip()
    expanded = " ".join([cleaned or q] + extra[:3])
    return {"expanded_query": expanded, "filters": {"waterproof": wp, "max_price": max_price, "in_stock_only": stock},
            "source": "fallback"}


def parse_query(raw_query: str, use_llm: bool = True) -> dict:
    """Return {"expanded_query", "filters": {waterproof, max_price, in_stock_only}, "source"}."""
    base = rule_parse_query(raw_query)
    if not use_llm or not get_client().online():
        return base
    prompt = (
        "Parse this retail shopper query. Expand the intent into a richer search phrase (add relevant product attributes, "
        "synonyms, conditions), and extract hard filters ONLY if explicitly stated.\n"
        f'Query: "{raw_query}"\n'
        'Return JSON: {"expanded_query": str, "filters": {"waterproof": true|false|null, "max_price": number|null, "in_stock_only": bool}}')
    try:
        raw = get_client().chat_json(prompt, max_tokens=300, temperature=0.0)
        f = raw.get("filters", {}) or {}
        mp = f.get("max_price")
        return {"expanded_query": str(raw.get("expanded_query") or raw_query),
                "filters": {"waterproof": f.get("waterproof") if isinstance(f.get("waterproof"), bool) else None,
                            "max_price": float(mp) if isinstance(mp, (int, float)) else None,
                            "in_stock_only": bool(f.get("in_stock_only", False))},
                "source": "llm"}
    except Exception as ex:  # noqa: BLE001
        log.warning("LLM parse failed (%s); using fallback", ex)
        return base


# --------------------------------------------------------------------------------------
# Synthetic training pairs
# --------------------------------------------------------------------------------------
_TEMPLATES = [
    "{syn} for {ctx}", "need {syn} that works for {ctx}", "best {syn} when dealing with {ctx}",
    "{use} - looking for {syn}", "something to help with {ctx}, like {syn}", "{syn} to {use}",
]


def rule_pairs(item: dict, n: int) -> list[str]:
    """SKU-specific shopper-style queries built from the item's own attributes (no brand/model names)."""
    rng = random.Random(item["sku"])
    e = item if "buyer_synonyms" in item else {**item, **rule_enrich(item)}
    cats = CATEGORY_SYNONYMS.get(item["category"], ["gear"])
    ctxs = e["terrain_contexts"] or ["everyday use"]
    clauses = [c.strip().lower() for c in re.split(r",| and |\.", item.get("description", "")) if 12 < len(c.strip()) < 70]
    price = item.get("price")
    out = []
    for _ in range(n * 6):
        kind = rng.random()
        if clauses and kind < 0.5:
            picks = rng.sample(clauses, min(2, len(clauses)))
            t = f"{rng.choice(cats)} with {' and '.join(picks)}"
        elif kind < 0.8:
            t = f"{rng.choice(cats)} for {rng.choice(ctxs)}" + (f" with {rng.choice(clauses)}" if clauses else "")
        else:
            t = f"{rng.choice(cats)} {rng.choice(ctxs)}" + (f" under ${int(price) + 20}" if price and rng.random() < .5 else "")
        if item.get("waterproof") and rng.random() < .3:
            t += ", must keep water out"
        if t not in out:
            out.append(t)
        if len(out) == n:
            break
    return out


def generate_training_pairs(items: list[dict], pairs_per_item: int = 3, use_llm: bool = True,
                            workers: int | None = None) -> list[dict]:
    """Return [{"query", "sku", "title", "source"}] shopper queries per SKU."""
    s = get_settings()
    online = use_llm and get_client().online()

    def one(it: dict) -> list[dict]:
        qs, src = [], "fallback"
        if online:
            prompt = (f"Write {pairs_per_item} realistic, varied shopper search queries that should lead to this product. "
                      "Queries must be natural language problems/situations and must NOT contain the brand or model name.\n"
                      f"Product: {it['title']} | {it.get('category')} | {it.get('description', '')}\n"
                      'Return JSON: {"queries": [str, ...]}')
            try:
                qs = [str(q) for q in get_client().chat_json(prompt, max_tokens=300, temperature=0.7).get("queries", [])][:pairs_per_item]
                src = "llm"
            except Exception as ex:  # noqa: BLE001
                log.warning("LLM pair generation failed for %s: %s", it.get("sku"), ex)
        if not qs:
            qs, src = rule_pairs(it, pairs_per_item), "fallback"
        return [{"query": q, "sku": it["sku"], "title": it["title"], "source": src} for q in qs]

    if online:
        with ThreadPoolExecutor(max_workers=workers or s.llm_workers) as ex:
            chunks = list(ex.map(one, items))
    else:
        chunks = [one(it) for it in items]
    pairs = [p for c in chunks for p in c]
    log_event("training_pair_generation", pairs=len(pairs), llm_online=online,
              llm_pairs=sum(p["source"] == "llm" for p in pairs))
    return pairs
