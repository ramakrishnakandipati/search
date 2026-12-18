"""Local qwen3-vl-30b-a3b-instruct client (OpenAI-compatible) + Pydantic JSON parsing + SigLIP/regex fallback."""
from __future__ import annotations
import base64
import io
import json
import re
import time
from typing import Optional
import requests
from PIL import Image
from pydantic import BaseModel, Field, field_validator
from config.settings import get_settings
from src.index.vector_store import normalize_category, normalize_color, normalize_material
from src.utils.logger import get_logger

log = get_logger("vlm")


class HardFilters(BaseModel):
    category: Optional[str] = None
    color: Optional[str] = None
    material: Optional[str] = None
    max_price: Optional[float] = None

    @field_validator("max_price", mode="before")
    @classmethod
    def _price(cls, v):
        if v in (None, "", "null"):
            return None
        try:
            return float(str(v).replace("$", "").replace(",", ""))
        except ValueError:
            return None

    @field_validator("category", "color", "material", mode="before")
    @classmethod
    def _nullish(cls, v):
        return None if v in ("", "null", "none", "None", "n/a") else v


class VLMAnalysis(BaseModel):
    category: str = ""
    silhouette: str = ""
    material: str = ""
    color: str = ""
    style: str = ""
    target_visual_caption: str
    filters: HardFilters = Field(default_factory=HardFilters)
    source: str = "qwen-vl"           # "qwen-vl" | "fallback"
    model: str = ""
    error: Optional[str] = None
    notes: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


SYSTEM = ("You are a retail visual-search assistant. Look at the reference product image and the shopper's "
          "modification request. Reply with ONE JSON object only, no prose, no markdown.")
PROMPT = """Modification request: "{mod}"

Return JSON with exactly these keys:
{{"category": one of [sofas, armchairs, sneakers, dresses, backpacks, table_lamps] (the reference item's category),
 "silhouette": short shape description of the reference,
 "material": reference material,
 "color": reference main color,
 "style": reference style,
 "target_visual_caption": one dense sentence describing how the product should look AFTER applying the request (keep unchanged attributes, change only what is asked),
 "filters": {{"category": same category unless the request changes it else null,
             "color": the requested target color if the request names one, from [navy blue, emerald green, terracotta, charcoal, cream beige, burgundy, mustard yellow, white, black], else null,
             "material": requested material if the request names one else null,
             "max_price": number if the request has a price limit else null}}}}"""

_PRICE_RE = re.compile(r"(?:under|below|less than|max(?:imum)?|up to|<=?|within)\s*\$?\s*(\d+(?:\.\d+)?)|\$\s*(\d+(?:\.\d+)?)", re.I)


def parse_modifier(text: str) -> dict:
    """Regex parser for price / color / material mentions in a modifier."""
    from src.data.synthetic_catalog import COLOR_NAMES, CATS
    t = text.lower()
    price = None
    m = _PRICE_RE.search(t)
    if m:
        price = float(m.group(1) or m.group(2))
    color = None
    for c in sorted(COLOR_NAMES, key=len, reverse=True):
        if c in t:
            color = c; break
    if color is None:
        for syn in sorted(__import__("src.index.vector_store", fromlist=["COLOR_SYNONYMS"]).COLOR_SYNONYMS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(syn)}\b", t):
                color = normalize_color(syn); break
    mats = sorted({mm for c in CATS.values() for mm in c["mat"]}, key=len, reverse=True)
    material = next((mm for mm in mats if re.search(rf"\b{mm}\b", t)), None)
    return dict(color=color, material=material, max_price=price)


def _b64(img: Image.Image, size: int = 384) -> str:
    buf = io.BytesIO()
    img.convert("RGB").resize((size, size)).save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


class QwenVLReasoner:
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.s = get_settings()
        self.base = self._norm(base_url or self.s.local_vlm_base_url)
        self.model = model or self.s.local_vlm_model
        self._resolved = False
        self._reachable: bool | None = None

    @staticmethod
    def _norm(u: str) -> str:
        u = u.rstrip("/")
        return u if u.endswith("/v1") else u + "/v1"

    # ---- connectivity
    def _candidates(self) -> list[str]:
        host = re.match(r"(https?://[^:/]+)", self.base)
        host = host.group(1) if host else "http://127.0.0.1"
        out = [self.base] + [f"{host}:{p}/v1" for p in self.s.vlm_probe_ports]
        seen, res = set(), []
        for u in out:
            if u not in seen:
                seen.add(u); res.append(u)
        return res

    def probe(self, force: bool = False) -> dict:
        """Find a reachable OpenAI-compatible endpoint; returns status dict (never raises)."""
        if self._resolved and not force:
            return self.status()
        for u in self._candidates():
            try:
                r = requests.get(u + "/models", timeout=2)
                if r.ok:
                    ids = [m.get("id") for m in r.json().get("data", [])]
                    self.base, self._resolved, self._reachable = u, True, True
                    self._models = ids
                    self._model_available = self.model in ids
                    log.info("VLM endpoint %s reachable; model %s %s", u, self.model,
                             "available" if self._model_available else "NOT listed")
                    return self.status()
            except Exception:
                continue
        self._resolved, self._reachable, self._models, self._model_available = True, False, [], False
        log.warning("local VLM unreachable on %s – fallback mode", self._candidates())
        return self.status()

    def status(self) -> dict:
        return dict(reachable=bool(self._reachable), base_url=self.base, model=self.model,
                    model_available=bool(getattr(self, "_model_available", False)))

    # ---- analysis
    def analyze(self, image: Image.Image, modifier: str, fallback_fn=None) -> VLMAnalysis:
        t0 = time.perf_counter()
        st = self.probe()
        err = None
        if st["reachable"] and st["model_available"]:
            for attempt in range(2):
                try:
                    out = self._call(image, modifier, strict=attempt > 0)
                    out.latency_ms = (time.perf_counter() - t0) * 1000
                    out.model = self.model
                    return out
                except Exception as e:  # network, JSON or validation error
                    err = f"{type(e).__name__}: {e}"
                    log.warning("VLM attempt %d failed: %s", attempt + 1, err)
        else:
            err = "VLM unreachable" if not st["reachable"] else f"model {self.model} not served"
        log.warning("USING FALLBACK (zero-shot SigLIP + regex): %s", err)
        out = fallback_fn(image, modifier) if fallback_fn else VLMAnalysis(target_visual_caption=modifier)
        out.source, out.error = "fallback", err
        out.latency_ms = (time.perf_counter() - t0) * 1000
        return out

    def _call(self, image: Image.Image, modifier: str, strict: bool) -> VLMAnalysis:
        content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _b64(image)}},
                   {"type": "text", "text": PROMPT.format(mod=modifier) + ("\nOutput raw JSON only." if strict else "")}]
        body = {"model": self.model, "temperature": 0, "max_tokens": 500,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}
        r = requests.post(self.base + "/chat/completions", json=body, timeout=self.s.vlm_timeout)
        r.raise_for_status()
        txt = r.json()["choices"][0]["message"]["content"]
        return self.parse(txt)

    @staticmethod
    def parse(txt: str) -> VLMAnalysis:
        txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            raise ValueError("no JSON object in reply")
        data = json.loads(m.group(0))
        a = VLMAnalysis.model_validate(data)
        f = a.filters   # snap to catalog vocabulary
        f.category, f.color, f.material = normalize_category(f.category), normalize_color(f.color), normalize_material(f.material)
        return a
