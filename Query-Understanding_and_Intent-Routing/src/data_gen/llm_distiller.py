"""Client for the local OpenAI-compatible qwen3-vl-30b-a3b-instruct teacher (text-only use).

Used for (1) offline silver-label distillation and (2) online tail-query fallback.
All network failures degrade gracefully: methods return None / [] instead of raising.
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

import requests

from src.config import load_config, path
from src.utils.logger import get_logger

log = get_logger("teacher")
CFG = load_config()
TAGS: list[str] = CFG["model"]["tags"]
VERTICALS: list[str] = CFG["model"]["verticals"]
ENTITY_LABELS = sorted({t[2:] for t in TAGS if t != "O"})

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "vertical": {"type": "string", "enum": VERTICALS},
        "entities": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "label": {"type": "string", "enum": ENTITY_LABELS}},
                "required": ["text", "label"],
            },
        },
    },
    "required": ["vertical", "entities"],
}

SYSTEM_PROMPT = (
    "You are an e-commerce query understanding annotator. Given a shopping query, return ONLY JSON with:\n"
    f"  vertical: one of {VERTICALS}\n"
    f"  entities: list of {{text, label}} where label is one of {ENTITY_LABELS}.\n"
    "Rules: `text` must be an exact contiguous substring of the query. PRICE_EXPR covers the full price phrase "
    "('under $50', 'between $20 and $40'). NEGATION covers the cue and its target ('not sony', 'no leather'); "
    "do not also label the target with another label. OCCASION is the use-case/season ('summer wedding'). "
    "Do not label filler words. Use general_fallback when there is no product category."
)


def bio_from_entities(tokens: list[str], entities: list[dict[str, str]]) -> list[str]:
    """Align (text,label) entities to whitespace tokens -> BIO. Unalignable entities are dropped."""
    tags = ["O"] * len(tokens)
    for ent in entities:
        label = str(ent.get("label", "")).upper()
        words = str(ent.get("text", "")).lower().split()
        if label not in ENTITY_LABELS or not words:
            continue
        n = len(words)
        for i in range(len(tokens) - n + 1):
            if [t.lower() for t in tokens[i:i + n]] == words and all(t == "O" for t in tags[i:i + n]):
                tags[i] = f"B-{label}"
                for j in range(1, n):
                    tags[i + j] = f"I-{label}"
                break
    return tags


class LLMTeacher:
    def __init__(self, base_url: str | None = None, model: str | None = None) -> None:
        llm = CFG["llm"]
        self.model = model or llm["model"]
        self.api_key = llm["api_key"]
        self.timeout = llm["timeout_s"]
        self.enabled = llm["enabled"]
        self.temperature = llm["temperature"]
        self._explicit = base_url or llm["base_url"]
        self._probe_urls: list[str] = [self._explicit] if self._explicit else list(llm["probe_urls"])
        self._base_url: str | None = None
        self._checked_at = 0.0
        self._online = False

    # ------------------------------------------------------------ discovery
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def is_online(self, force: bool = False, ttl: float = 30.0) -> bool:
        if not self.enabled:
            return False
        if not force and time.time() - self._checked_at < ttl:
            return self._online
        self._checked_at = time.time()
        self._online = False
        for url in self._probe_urls:
            try:
                r = requests.get(url.rstrip("/") + "/models", headers=self._headers(), timeout=1.5)
                if not r.ok:
                    continue
                ids = [str(m.get("id", "")).lower() for m in r.json().get("data", []) if isinstance(m, dict)]
                want = self.model.lower().split(":")[0]
                # a reachable server only counts when it actually serves the teacher model
                if any(want in i or i in want for i in ids if i):
                    self._base_url = url.rstrip("/")
                    self._online = True
                    break
                log.info("endpoint %s reachable but model %s not listed (%s)", url, self.model, ids[:5])
            except (requests.RequestException, ValueError):
                continue
        return self._online

    @property
    def base_url(self) -> str | None:
        return self._base_url

    # ------------------------------------------------------------ inference
    def _chat(self, query: str) -> dict[str, Any] | None:
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": query}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "qu", "schema": RESPONSE_SCHEMA, "strict": True}},
            "max_tokens": 400,
        }
        try:
            r = requests.post(f"{self._base_url}/chat/completions", headers=self._headers(), json=body, timeout=self.timeout)
            if r.status_code >= 400:  # servers without json_schema support: retry as plain JSON
                body["response_format"] = {"type": "json_object"}
                r = requests.post(f"{self._base_url}/chat/completions", headers=self._headers(), json=body, timeout=self.timeout)
            r.raise_for_status()
            content = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", content, re.S)
            return json.loads(m.group(0)) if m else None
        except (requests.RequestException, KeyError, ValueError, json.JSONDecodeError) as e:
            log.warning("teacher call failed: %s", e)
            return None

    def annotate(self, query: str) -> dict[str, Any] | None:
        """Returns {query,tokens,tags,vertical,entities,source} or None when the teacher is unavailable/invalid."""
        if not self.is_online():
            return None
        out = self._chat(query)
        if not out or out.get("vertical") not in VERTICALS:
            return None
        tokens = query.split()
        ents = [e for e in out.get("entities", []) if isinstance(e, dict)]
        return {"query": query, "tokens": tokens, "tags": bio_from_entities(tokens, ents),
                "vertical": out["vertical"], "entities": ents, "source": "teacher_qwen3"}

    def annotate_many(self, queries: list[str]) -> list[dict[str, Any]]:
        rows = []
        for i, q in enumerate(queries):
            r = self.annotate(q)
            if r:
                r["id"] = f"llm-{int(time.time())}-{i:05d}"
                rows.append(r)
        return rows


def append_to_train(rows: list[dict[str, Any]]) -> int:
    """Append teacher-labelled rows to data/train.jsonl (de-duplicated on query)."""
    p = path("data", "train.jsonl")
    existing = set()
    if p.exists():
        existing = {json.loads(l)["query"] for l in open(p, encoding="utf-8") if l.strip()}
    n = 0
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            if r["query"] in existing:
                continue
            f.write(json.dumps({k: r[k] for k in ("id", "query", "tokens", "tags", "vertical", "source")}, ensure_ascii=False) + "\n")
            existing.add(r["query"])
            n += 1
    return n


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Distil silver labels from the local teacher")
    ap.add_argument("--queries-file", help="text file, one query per line", default=None)
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()
    t = LLMTeacher()
    if not t.is_online(force=True):
        print("teacher offline - skipping distillation (deterministic silver labels remain in use)")
        return
    if args.queries_file:
        qs = [l.strip() for l in open(args.queries_file, encoding="utf-8") if l.strip()][: args.limit]
    else:
        qs = [json.loads(l)["query"] for l in open(path("data", "train.jsonl"), encoding="utf-8")][: args.limit]
    rows = t.annotate_many(qs)
    print(f"annotated {len(rows)}/{len(qs)}; appended {append_to_train(rows)} new rows")


if __name__ == "__main__":
    main()
