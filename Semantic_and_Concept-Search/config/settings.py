"""Central configuration (pydantic-settings, .env aware)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    # LLM
    llm_base_url: str = "http://localhost:8000/v1"
    llm_model_name: str = "qwen3-coder-30b-a3b-instruct"
    llm_api_key: str = "EMPTY"
    llm_timeout: float = 60.0
    llm_workers: int = 4

    # Encoder / GPU
    embed_model_name: str = "BAAI/bge-large-en-v1.5"
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    encode_batch_size: int = 64
    use_finetuned: bool = True

    # FAISS
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 64

    # Services
    flask_host: str = "127.0.0.1"
    flask_port: int = 5000
    api_url: str = "http://127.0.0.1:5000"

    # Data
    n_products: int = 500
    seed: int = 42

    # Paths
    @property
    def root(self) -> Path:
        return ROOT

    @property
    def raw_dir(self) -> Path:
        return ROOT / "data" / "raw"

    @property
    def enriched_dir(self) -> Path:
        return ROOT / "data" / "enriched"

    @property
    def eval_dir(self) -> Path:
        return ROOT / "data" / "eval"

    @property
    def outputs(self) -> Path:
        return ROOT / "outputs"

    @property
    def models_dir(self) -> Path:
        return self.outputs / "models"

    @property
    def index_dir(self) -> Path:
        return self.models_dir / "faiss_hnsw"

    @property
    def finetuned_dir(self) -> Path:
        return self.models_dir / "bge-large-finetuned"

    @property
    def plots_dir(self) -> Path:
        return self.outputs / "plots"

    @property
    def viz_dir(self) -> Path:
        return self.outputs / "feature_visualizations"

    @property
    def metrics_dir(self) -> Path:
        return self.outputs / "metrics"

    @property
    def logs_dir(self) -> Path:
        return self.outputs / "logs"

    def ensure_dirs(self) -> None:
        for d in (self.raw_dir, self.enriched_dir, self.eval_dir, self.models_dir,
                  self.index_dir, self.plots_dir, self.viz_dir, self.metrics_dir,
                  self.logs_dir, self.enriched_dir / "cache"):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
