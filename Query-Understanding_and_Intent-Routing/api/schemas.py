"""Pydantic v2 request/response contracts."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ExecutionPath = Literal["student_onnx_gpu", "student_onnx_cpu", "student_pytorch_cuda", "student_pytorch_cpu",
                        "student_heuristic", "teacher_qwen3_fallback"]


class ParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500, examples=["under $50 red dress for summer wedding"])
    use_llm_fallback: bool = True
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v


class BatchParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    queries: list[str] = Field(min_length=1, max_length=5000)
    use_llm_fallback: bool = True
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    batch_size: int = Field(default=64, ge=1, le=512)
    include_preview: bool = False

    @field_validator("queries")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        v = [q.strip() for q in v if q and q.strip()]
        if not v:
            raise ValueError("queries must contain at least one non-blank string")
        if any(len(q) > 500 for q in v):
            raise ValueError("each query must be <= 500 characters")
        return v


class DistillRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    queries: list[str] = Field(min_length=1, max_length=200)
    append_to_train: bool = False


class TraceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500)
    confidence_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    teacher: Literal["offline", "simulated"] = "offline"


class TokenSpan(BaseModel):
    word: str
    tag: str
    start: int
    end: int


class ParseResponse(BaseModel):
    query: str
    normalized_query: str
    intent_vertical: str
    confidence: float
    routing_target: str
    token_spans: list[TokenSpan]
    entities: list[dict[str, Any]]
    hard_filters: dict[str, Any]
    exclude_filters: dict[str, list[str]]
    soft_boosts: dict[str, Any]
    filter_mode: Literal["hard", "soft_boost"]
    residual_semantic_query: str
    matched_catalog_preview: list[dict[str, Any]]
    matched_count: int
    inference_time_ms: float
    execution_path: ExecutionPath
    student_backend: str
    fallback_reasons: list[str]
    llm_attempted: bool


class ConfigUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confidence_threshold: float = Field(ge=0.5, le=0.95)


class ErrorBody(BaseModel):
    code: str
    message: str
    details: Any | None = None
