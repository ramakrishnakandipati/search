"""OpenAI-compatible client for the local qwen3-vl-30b-a3b-instruct server.

Includes a health probe, strict-JSON output, an LRU cache persisted to
outputs/models/llm_rewrite_cache.json and a deterministic rule-based fallback
used whenever the server is offline.
"""
from __future__ import annotations

import json
import re
import threading
import time
from collections import OrderedDict

import requests

from src.data.catalog import norm_token

from src.config import out_path
from src.utils.logger import get_logger

log = get_logger("llm")

REWRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "typo_fix": {"type": "string"},
        "relaxed_queries": {"type": "array", "items": {"type": "string"}},
        "synonyms": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["typo_fix", "relaxed_queries", "synonyms"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a retail search query reformulation engine. Given a query that returned zero catalog results, "
    "return ONLY a JSON object with keys: typo_fix (the query with spelling/phonetic/word-split errors fixed), "
    "relaxed_queries (up to 4 progressively simpler queries; drop price, size, then color constraints first and "
    "always keep the core product type), synonyms (up to 3 catalog-aligned equivalent queries). "
    "Never change the product category. Lowercase, no punctuation except $ and digits."
)

_PRICE_RE = re.compile(r"\b(?:under|below|less than|max|over|above)\s*\$?\s*\d+(?:\.\d+)?|\$\s*\d+(?:\.\d+)?", re.I)
_SIZE_RE = re.compile(r"\bsize\s*\d+(?:\.\d+)?\b", re.I)


class RuleRewriter:
    """Deterministic fallback with the same output contract as the LLM."""

    def __init__(self, vocab: set[str], attr_groups: dict[str, set[str]], corrector=None, synonyms: dict | None = None):
        self.vocab, self.groups, self.corrector = vocab, attr_groups, corrector
        self.synonyms = synonyms or {"sneakers": "running shoes", "trainers": "running shoes", "tee": "t shirt",
                                     "earbuds": "wireless headphones", "notebook": "laptop", "couch": "sofa"}

    def rewrite(self, query: str) -> dict:
        q = query.lower()
        q = _PRICE_RE.sub(" ", q)
        q = _SIZE_RE.sub(" ", q)
        q = re.sub(r"[^a-z0-9.\s]", " ", q)
        q = re.sub(r"\b\d+(?:\.\d+)?\b", " ", q)
        raw = q.split()
        fixed = self.corrector(" ".join(raw)) if self.corrector else " ".join(raw)
        toks = fixed.split()
        known = [t for t in toks if norm_token(t) in self.vocab]
        raw_known = [t for t in raw if norm_token(t) in self.vocab]  # unknown words dropped *without* spell-correcting them
        steps, cur = ([raw_known] if raw_known != raw and raw_known else []), known
        if cur != toks:
            steps.append(cur)
        for g in ("color", "gender", "brand"):
            nxt = [t for t in cur if norm_token(t) not in self.groups.get(g, set())]
            if nxt and nxt != cur:
                steps.append(nxt)
                cur = nxt
        feats = [t for t in cur if norm_token(t) in self.groups.get("feature", set())]
        while feats and len(cur) > 1:
            drop = feats.pop()
            cur = [t for t in cur if t != drop]
            steps.append(cur)
        relaxed, seen = [], set()
        for s in steps:
            s = " ".join(s)
            if s and s not in seen:
                seen.add(s)
                relaxed.append(s)
        syn = [" ".join(self.synonyms.get(t, t) for t in toks)] if any(t in self.synonyms for t in toks) else []
        return {"typo_fix": fixed, "relaxed_queries": relaxed[:4], "synonyms": syn[:3]}


class LLMClient:
    def __init__(self, cfg: dict, fallback: RuleRewriter | None = None):
        c = cfg["llm"]
        # "localhost" -> 127.0.0.1: avoids the IPv6-first retry (doubles the connect timeout on Windows)
        self.base_url, self.model = c["base_url"].rstrip("/").replace("//localhost", "//127.0.0.1"), c["model"]
        self.api_key = c.get("api_key", "not-needed")
        self.timeout, self.health_timeout = c.get("timeout_s", 60), c.get("health_timeout_s", 2)
        self.cache_size = c.get("cache_size", 5000)
        self.cache_file = out_path("models", "llm_rewrite_cache.json")
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.fallback = fallback
        self._lock = threading.Lock()
        self._health: tuple[float, dict] | None = None
        self._dirty = 0
        if self.cache_file.exists():
            try:
                self.cache.update(json.loads(self.cache_file.read_text(encoding="utf-8")))
            except Exception:
                log.warning("could not read LLM cache; starting empty")

    # ---- health ----
    def health(self, max_age_s: float = 10.0, force: bool = False) -> dict:
        now = time.time()
        if self._health and not force:  # offline verdicts are cached longer: an unreachable host costs a full connect timeout per probe
            age = 120.0 if self._health[1].get("online") is False else max_age_s
            if now - self._health[0] < age:
                return self._health[1]
        t0 = time.perf_counter()
        try:
            r = requests.get(f"{self.base_url}/models", timeout=self.health_timeout,
                             headers={"Authorization": f"Bearer {self.api_key}"})
            ok = r.status_code == 200
            ids = [m.get("id") for m in r.json().get("data", [])] if ok else []
            h = {"online": ok, "base_url": self.base_url, "model": self.model,
                 "model_listed": self.model in ids if ids else None,
                 "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
        except Exception as e:
            h = {"online": False, "base_url": self.base_url, "model": self.model, "error": type(e).__name__}
        self._health = (now, h)
        return h

    # ---- cache ----
    def _cache_get(self, key: str):
        with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        return None

    def _cache_put(self, key: str, val: dict) -> None:
        with self._lock:
            self.cache[key] = val
            self.cache.move_to_end(key)
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            self._dirty += 1
            if self._dirty >= 10:
                self.flush()

    def flush(self) -> None:
        try:
            self.cache_file.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")
            self._dirty = 0
        except Exception as e:  # pragma: no cover
            log.warning(f"cache flush failed: {e}")

    # ---- chat ----
    def chat_json(self, system: str, user: str, schema: dict | None = None, max_tokens: int = 400, temperature: float = 0.0) -> dict:
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "rewrite", "strict": True, "schema": schema}}
        r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                          headers={"Authorization": f"Bearer {self.api_key}"})
        if r.status_code >= 400 and schema:  # server may not support json_schema: retry w/o it
            body.pop("response_format")
            r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.api_key}"})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", text, re.S)
        return json.loads(m.group(0) if m else text)

    def rewrite(self, query: str, use_cache: bool = True) -> dict:
        """Returns {typo_fix, relaxed_queries, synonyms, source, latency_ms}; source in qwen3|cache|rules."""
        key = " ".join(query.lower().split())
        t0 = time.perf_counter()
        if use_cache:
            hit = self._cache_get(key)
            if hit is not None:
                return {**hit, "source": "cache", "latency_ms": (time.perf_counter() - t0) * 1000}
        if self.health()["online"]:
            try:
                out = self.chat_json(SYSTEM_PROMPT, f"Query: {query}", REWRITE_SCHEMA)
                res = {"typo_fix": str(out.get("typo_fix", "")), "relaxed_queries": [str(x) for x in out.get("relaxed_queries", [])][:4],
                       "synonyms": [str(x) for x in out.get("synonyms", [])][:3]}
                self._cache_put(key, res)
                return {**res, "source": "qwen3", "latency_ms": (time.perf_counter() - t0) * 1000}
            except Exception as e:
                log.warning(f"LLM call failed, using rule fallback: {type(e).__name__}: {e}")
                self._health = (time.time(), {"online": False, "base_url": self.base_url, "model": self.model, "error": str(e)[:80]})
        res = self.fallback.rewrite(query) if self.fallback else {"typo_fix": query, "relaxed_queries": [], "synonyms": []}
        return {**res, "source": "rules", "latency_ms": (time.perf_counter() - t0) * 1000}
