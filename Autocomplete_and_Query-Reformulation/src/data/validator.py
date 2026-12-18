"""Pydantic data contracts and validation gates between pipeline stages."""
from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator


class QueryLogRow(BaseModel):
    query: str = Field(min_length=1)
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    conversions: int = Field(ge=0)
    ctr: float = Field(ge=0, le=1)
    cvr: float = Field(ge=0, le=1)
    catalog_hit_count: int = Field(ge=0)
    in_stock_ratio: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _consistent(self):
        if self.clicks > self.impressions or self.conversions > self.clicks:
            raise ValueError("funnel must satisfy impressions >= clicks >= conversions")
        return self


class PairRow(BaseModel):
    source: str
    target: str
    corruption: str

    @field_validator("source", "target")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("empty query")
        return v


class ValidationError_(Exception):
    pass


def validate_query_log(df: pd.DataFrame, sample: int | None = None) -> None:
    rows = df if sample is None else df.sample(min(sample, len(df)), random_state=0)
    for rec in rows.to_dict("records"):
        QueryLogRow(**rec)
    if df["query"].duplicated().any():
        raise ValidationError_("duplicate queries in log")


def validate_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    for name, df in (("train", train), ("val", val), ("test", test)):
        if df.empty:
            raise ValidationError_(f"{name} split is empty")
        for rec in df[["source", "target", "corruption"]].to_dict("records"):
            PairRow(**rec)
        if (df.source == df.target).any():
            raise ValidationError_(f"{name}: identical source/target pairs")
    sets = {n: (set(d.target), set(d.source)) for n, d in (("train", train), ("val", val), ("test", test))}
    names = list(sets)
    leaks = {}
    for i in range(3):
        for j in range(i + 1, 3):
            t_leak = len(sets[names[i]][0] & sets[names[j]][0])
            s_leak = len(sets[names[i]][1] & sets[names[j]][1])
            leaks[f"{names[i]}-{names[j]}"] = {"targets": t_leak, "sources": s_leak}
            if t_leak or s_leak:
                raise ValidationError_(f"data leakage between {names[i]} and {names[j]}: {t_leak} targets, {s_leak} sources")
    return {"ok": True, "overlaps": leaks, "sizes": {"train": len(train), "val": len(val), "test": len(test)}}
