"""YAML + environment config loader (HYBRID_<SECTION>__<KEY> overrides)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class ModelConfig:
    splade: str = "naver/splade-cocondenser-ensembledistil"
    dense: str = "BAAI/bge-large-en-v1.5"
    reranker: str = "BAAI/bge-reranker-large"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    dense_batch_size: int = 64
    splade_batch_size: int = 32
    rerank_batch_size: int = 32
    max_doc_len: int = 256
    fp16: bool = True


@dataclass
class FaissConfig:
    index_type: str = "flat"
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    use_gpu: bool = True


@dataclass
class RRFConfig:
    k: int = 60
    sparse_weight: float = 1.0
    dense_weight: float = 1.2
    sku_sparse_weight: float = 2.0
    sku_dense_weight: float = 0.5
    candidate_pool: int = 100
    rerank_top_n: int = 30


@dataclass
class SearchConfig:
    sparse_mode: str = "bm25"
    top_k: int = 10


@dataclass
class PathConfig:
    catalog: str = "data/catalog.jsonl"
    queries: str = "data/queries.jsonl"
    index_dir: str = "outputs/indexes"
    metrics_dir: str = "outputs/metrics"
    plots_dir: str = "outputs/plots"
    log_dir: str = "outputs/logs"

    def abs(self, name: str) -> Path:
        p = Path(getattr(self, name))
        return p if p.is_absolute() else ROOT / p


@dataclass
class Settings:
    models: ModelConfig = field(default_factory=ModelConfig)
    faiss: FaissConfig = field(default_factory=FaissConfig)
    rrf: RRFConfig = field(default_factory=RRFConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    paths: PathConfig = field(default_factory=PathConfig)


def _coerce(value: str, current: Any) -> Any:
    if isinstance(current, bool):
        return value.lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def load_settings(path: str | Path | None = None) -> Settings:
    path = Path(path or os.environ.get("HYBRID_CONFIG", ROOT / "config" / "settings.yaml"))
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    s = Settings()
    for f in fields(s):
        section = getattr(s, f.name)
        for k, v in (raw.get(f.name) or {}).items():
            if hasattr(section, k):
                setattr(section, k, v)
        for k in [x.name for x in fields(section)]:
            env = os.environ.get(f"HYBRID_{f.name.upper()}__{k.upper()}")
            if env is not None:
                setattr(section, k, _coerce(env, getattr(section, k)))
    return s
