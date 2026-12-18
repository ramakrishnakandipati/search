"""Configuration loading (config.yaml + .env overrides) and output-path helpers."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def load_env(path: Path | None = None) -> None:
    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def load_config(path: str | Path | None = None) -> dict:
    load_env()
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    llm = cfg["llm"]
    llm["base_url"] = os.environ.get("LOCAL_LLM_BASE_URL", llm["base_url"])
    llm["model"] = os.environ.get("LOCAL_LLM_MODEL", llm["model"])
    llm["api_key"] = os.environ.get("LOCAL_LLM_API_KEY", "not-needed")
    return cfg


def out_path(*parts: str, mkdir: bool = True) -> Path:
    """Path under ./outputs; creates parent directories."""
    p = OUTPUTS.joinpath(*parts)
    if mkdir:
        (p if not p.suffix else p.parent).mkdir(parents=True, exist_ok=True)
    return p
