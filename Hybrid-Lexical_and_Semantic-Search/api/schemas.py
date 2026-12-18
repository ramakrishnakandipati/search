"""Pydantic request models for the REST API."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchRequest(_Base):
    query: str = Field(..., description="Free-text query, SKU or part number")
    top_k: int = Field(10, ge=1, le=100)
    candidate_pool: int = Field(100, ge=1, le=1000)
    sparse_mode: Literal["bm25", "splade", "both"] = "bm25"
    rrf_k: int = Field(60, ge=1, le=1000)
    sparse_weight: Optional[float] = Field(None, ge=0, le=100)
    dense_weight: Optional[float] = Field(None, ge=0, le=100)
    auto_route: bool = True
    use_reranker: bool = False

    @field_validator("query")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("query must not be blank")
        if len(v) > 512:
            raise ValueError("query must be at most 512 characters")
        return v


class CompareRequest(_Base):
    query: str
    top_k: int = Field(10, ge=1, le=100)
    candidate_pool: int = Field(100, ge=1, le=1000)
    sparse_mode: Literal["bm25", "splade", "both"] = "bm25"
    rrf_k: int = Field(60, ge=1, le=1000)
    sparse_weight: Optional[float] = Field(None, ge=0, le=100)
    dense_weight: Optional[float] = Field(None, ge=0, le=100)
    auto_route: bool = True

    _non_blank = field_validator("query")(SearchRequest._non_blank.__func__)  # type: ignore[attr-defined]


class ProductDoc(_Base):
    doc_id: Optional[str] = None
    sku: str = ""
    title: str = ""
    brand: str = ""
    category: str = ""
    description: str = ""
    oem_codes: list[str] = Field(default_factory=list)


class UpsertRequest(_Base):
    documents: list[ProductDoc] = Field(..., min_length=1, max_length=1000)
    persist: bool = True


class BuildRequest(_Base):
    dataset_path: Optional[str] = Field(None, description="JSONL catalog path inside the project directory")
    documents: Optional[list[ProductDoc]] = None
    index_type: Optional[Literal["flat", "hnsw"]] = None
    engines: list[Literal["bm25", "splade", "dense"]] = ["bm25", "splade", "dense"]


class EvaluateRequest(_Base):
    queries_path: Optional[str] = None
    max_queries: Optional[int] = Field(None, ge=1)
    use_reranker: bool = True
    save: bool = True
