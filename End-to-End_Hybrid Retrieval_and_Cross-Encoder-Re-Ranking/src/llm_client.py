"""Local OpenAI-compatible LLM client (qwen3-vl-30b-a3b-instruct) with backoff + offline mock fallback."""
from __future__ import annotations
import json, re, time, threading
from .config import LLMSettings
from .logger import get_logger

log = get_logger()


def _extract_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"(\{.*\}|\[.*\])", text, flags=re.S)
    return json.loads(m.group(1) if m else text)


class LocalLLM:
    def __init__(self, force_mock: bool = False, retries: int = 3, timeout: float = 60.0):
        s = LLMSettings()
        base = s.local_llm_base_url.rstrip("/")
        self.base_url = base if base.endswith("/v1") else base + "/v1"
        self.model, self.key = s.local_llm_model, s.local_llm_api_key
        self.force_mock, self.retries, self.timeout = force_mock, retries, timeout
        self._online: bool | None = None
        self._checked = 0.0
        self._lock = threading.Lock()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(base_url=self.base_url, api_key=self.key, timeout=self.timeout, max_retries=0)
        return self._client

    def is_online(self, ttl: float = 30.0) -> bool:
        if self.force_mock:
            return False
        with self._lock:
            if self._online is not None and time.time() - self._checked < ttl:
                return self._online
            try:
                import requests
                r = requests.get(self.base_url + "/models", timeout=1.5, headers={"Authorization": f"Bearer {self.key}"})
                self._online = r.ok
            except Exception:
                self._online = False
            self._checked = time.time()
            return self._online

    def chat(self, system: str, user: str, temperature: float = 0.3, max_tokens: int = 1024) -> str | None:
        """Returns None when the server is unreachable (callers then use their mock path)."""
        if not self.is_online():
            return None
        for i in range(self.retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, temperature=temperature, max_tokens=max_tokens,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                return r.choices[0].message.content
            except Exception as e:
                log.warning("LLM call failed (%s), retry %d", e, i + 1)
                time.sleep(0.5 * 2 ** i)
        self._online = False; self._checked = time.time()
        return None

    def chat_json(self, system: str, user: str, **kw):
        txt = self.chat(system, user, **kw)
        if txt is None:
            return None
        try:
            return _extract_json(txt)
        except Exception:
            log.warning("LLM returned non-JSON output")
            return None

    # ---- workflow 2: query rewriting -------------------------------------------------
    _SYN = {"quiet": "silent low-noise", "cheap": "budget affordable", "laptop": "notebook", "monitor": "display screen",
            "keyboard": "keypad", "gpu": "graphics card", "headphones": "headset", "ssd": "solid state drive"}

    def rewrite_query(self, query: str) -> str:
        cache = self.__dict__.setdefault("_rw_cache", {})
        if (query, self.is_online()) not in cache: cache[(query, self.is_online())] = self._rewrite(query)
        return cache[(query, self.is_online())]

    def _rewrite(self, query: str) -> str:
        out = self.chat_json("You expand e-commerce search queries. Reply JSON {\"rewritten\": str} with synonyms added; keep SKUs verbatim.",
                             query, temperature=0.2, max_tokens=200)
        if isinstance(out, dict) and out.get("rewritten"):
            return str(out["rewritten"])
        extra = [v for k, v in self._SYN.items() if k in query.lower().split()]
        return (query + " " + " ".join(extra)).strip()
