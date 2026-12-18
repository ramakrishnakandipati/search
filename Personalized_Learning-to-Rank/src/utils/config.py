"""Config loading and path helpers."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config(path: Path | str | None = None, small: bool = False) -> dict[str, Any]:
    """Load YAML config. ``small`` shrinks the data/model scale for smoke runs."""
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = deepcopy(cfg)
    if small:
        cfg["data"].update(n_items=3000, n_users=800, n_queries=3000)
        cfg["models"]["xgb"].update(n_estimators=80)
        cfg["models"]["lgbm"].update(n_estimators=80)
        cfg["models"]["dcn"].update(epochs=4)
        cfg["funnel"].update(retrieve_k=200, rank_k=30)
        cfg["funnel"]["session_quota"] = 20
    return cfg


def path(cfg: dict[str, Any], key: str, *parts: str) -> Path:
    """Resolve (and create) an output directory from config, optionally joining parts."""
    p = ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p.joinpath(*parts) if parts else p
