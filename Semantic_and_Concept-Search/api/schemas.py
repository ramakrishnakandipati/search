"""Request/response validation (pydantic)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Filters(BaseModel):
    in_stock_only: bool = False
    waterproof: Optional[bool] = None
    max_price: Optional[float] = Field(default=None, gt=0)
    category: Optional[str] = None


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=10, ge=1, le=100)
    mode: Literal["dense", "lexical", "hybrid"] = "dense"
    use_llm_parser: bool = False
    filters: Filters = Filters()
    ef_search: Optional[int] = Field(default=None, ge=1, le=2048)


class IndexBuildRequest(BaseModel):
    regenerate_data: bool = False
    re_enrich: bool = True
    use_llm: bool = True
    regenerate_visualizations: bool = True


class EnrichRequest(BaseModel):
    title: str = Field(min_length=1)
    brand: str = ""
    category: str = "Camping Gear"
    description: str = ""
    terrain: str = ""
    technical_specs: str = ""
    price: float = 0.0
    waterproof: bool = False
    use_llm: bool = True


class TrainRequest(BaseModel):
    epochs: int = Field(default=3, ge=1, le=20)
    batch_size: int = Field(default=32, ge=2, le=128)
    grad_accum: int = Field(default=2, ge=1, le=16)
    lr: float = Field(default=1e-5, gt=0)
    pairs_per_item: int = Field(default=6, ge=1, le=20)
    max_steps: Optional[int] = Field(default=None, ge=1)
    use_llm: bool = True
