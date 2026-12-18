"""Request validation for the REST API (dependency-free, returns clean error lists)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MODEL_TYPES = ("lgbm", "xgb", "dcn_v2", "ensemble")


class ValidationError(ValueError):
    """Raised with a list of human-readable problems."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


@dataclass
class RankRequest:
    query: str
    user_id: int
    session_clicked_item_ids: list[int] = field(default_factory=list)
    model_type: str = "dcn_v2"
    diversity_lambda: float = 0.3
    top_k: int = 20


@dataclass
class RetrieveRequest:
    query: str
    user_id: int | None = None
    top_k: int = 500
    session_clicked_item_ids: list[int] = field(default_factory=list)


def _int(v: Any, name: str, errs: list[str], lo: int, hi: int, default: int | None = None) -> int | None:
    if v is None:
        if default is None:
            errs.append(f"'{name}' is required")
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v:
        errs.append(f"'{name}' must be an integer")
        return default
    if not lo <= int(v) <= hi:
        errs.append(f"'{name}' must be in [{lo}, {hi}]")
    return int(v)


def _query(body: dict[str, Any], errs: list[str]) -> str:
    q = body.get("query")
    if not isinstance(q, str) or not q.strip():
        errs.append("'query' must be a non-empty string")
        return ""
    if len(q) > 200:
        errs.append("'query' must be at most 200 characters")
    return q.strip()


def _clicks(body: dict[str, Any], errs: list[str], n_items: int) -> list[int]:
    c = body.get("session_clicked_item_ids", [])
    if not isinstance(c, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in c):
        errs.append("'session_clicked_item_ids' must be a list of integers")
        return []
    if any(not 0 <= x < n_items for x in c):
        errs.append(f"'session_clicked_item_ids' must be item indices in [0, {n_items - 1}]")
    return c[-5:]


def parse_rank(body: Any, n_users: int, n_items: int) -> RankRequest:
    """Validate a /rank or /compare payload."""
    if not isinstance(body, dict):
        raise ValidationError(["JSON object body required"])
    errs: list[str] = []
    q = _query(body, errs)
    uid = _int(body.get("user_id"), "user_id", errs, 0, n_users - 1)
    clicks = _clicks(body, errs, n_items)
    mt = body.get("model_type", "dcn_v2")
    if mt not in MODEL_TYPES:
        errs.append(f"'model_type' must be one of {list(MODEL_TYPES)}")
    dl = body.get("diversity_lambda", 0.3)
    if isinstance(dl, bool) or not isinstance(dl, (int, float)) or not 0.0 <= dl <= 1.0:
        errs.append("'diversity_lambda' must be a number in [0, 1]")
        dl = 0.3
    k = _int(body.get("top_k"), "top_k", errs, 1, 50, 20)
    if errs:
        raise ValidationError(errs)
    return RankRequest(q, uid, clicks, mt, float(dl), k)  # type: ignore[arg-type]


def parse_retrieve(body: Any, n_users: int, n_items: int) -> RetrieveRequest:
    """Validate a /retrieve payload."""
    if not isinstance(body, dict):
        raise ValidationError(["JSON object body required"])
    errs: list[str] = []
    q = _query(body, errs)
    uid = None
    if body.get("user_id") is not None:
        uid = _int(body.get("user_id"), "user_id", errs, 0, n_users - 1)
    k = _int(body.get("top_k"), "top_k", errs, 1, 2000, 500)
    clicks = _clicks(body, errs, n_items)
    if errs:
        raise ValidationError(errs)
    return RetrieveRequest(q, uid, k, clicks)  # type: ignore[arg-type]
