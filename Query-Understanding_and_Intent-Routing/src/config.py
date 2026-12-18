"""Central config loader: YAML + .env overrides."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    llm = cfg["llm"]
    llm["model"] = os.getenv("LLM_MODEL", llm["model"])
    llm["base_url"] = os.getenv("LLM_BASE_URL", "").strip()
    llm["api_key"] = os.getenv("LLM_API_KEY", "EMPTY")
    llm["timeout_s"] = float(os.getenv("LLM_TIMEOUT_S", llm["timeout_s"]))
    llm["enabled"] = os.getenv("LLM_ENABLED", str(llm["enabled"])).lower() in ("1", "true", "yes")
    cfg["backend"] = os.getenv("QU_BACKEND", "auto")
    return cfg


def path(*parts: str) -> Path:
    """Resolve a project-relative path."""
    return ROOT.joinpath(*parts)


def out_dir(name: str) -> Path:
    p = ROOT / load_config()["paths"]["outputs"] / name
    p.mkdir(parents=True, exist_ok=True)
    return p
