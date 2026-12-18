"""Central configuration (pydantic BaseSettings). All artifacts live under outputs/."""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import torch
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(ROOT / ".env"), extra="ignore")

    output_dir: Path = ROOT / "outputs"
    seed: int = 42
    n_skus_per_category: int = 90  # 6 categories -> 540 SKUs

    siglip_model: str = "google/siglip-so400m-patch14-384"
    openclip_model: str = "ViT-L-14"
    openclip_pretrained: str = "laion2b_s32b_b82k"
    batch_size: int = 32

    local_vlm_base_url: str = "http://127.0.0.1:1234"
    local_vlm_model: str = "qwen3-vl-30b-a3b-instruct"
    vlm_probe_ports: list[int] = [1234, 8000, 11434, 8080]
    vlm_timeout: float = 60.0

    top_k_ann: int = 50
    top_k_final: int = 10
    fusion_alpha: float = 1.0   # reference image weight
    fusion_beta: float = 1.0    # target text weight
    fusion_gamma: float = 0.5   # source text weight (arithmetic)
    margin_weight: float = 0.01      # business tie-breaker (swept: scripts/sweep_rerank.py)
    stock_penalty: float = 0.02      # soft demotion of out-of-stock items
    cross_weight_text: float = 0.35  # weight of SigLIP sigmoid text<->image match when re-ranking text queries
    cross_weight_composed: float = 0.0   # sweep: 0.0->R@1 .55, 0.1->.375, .35->.175 (vector_arithmetic); caption sigmoid hurts composed

    api_port: int = 5055
    api_url: str = "http://127.0.0.1:5055"

    # ---- derived paths ----
    @property
    def data_dir(self) -> Path: return self.output_dir / "data"
    @property
    def images_dir(self) -> Path: return self.data_dir / "images"
    @property
    def models_dir(self) -> Path: return self.output_dir / "models"
    @property
    def indices_dir(self) -> Path: return self.output_dir / "indices"
    @property
    def metrics_dir(self) -> Path: return self.output_dir / "metrics"
    @property
    def plots_dir(self) -> Path: return self.output_dir / "plots"
    @property
    def screenshots_dir(self) -> Path: return self.output_dir / "screenshots"
    @property
    def logs_dir(self) -> Path: return self.output_dir / "logs"
    @property
    def cache_dir(self) -> Path: return self.output_dir / "cache"

    @property
    def device(self) -> str:
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def amp_dtype(self) -> torch.dtype:
        if self.device == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.images_dir, self.models_dir, self.indices_dir, self.metrics_dir,
                  self.plots_dir, self.screenshots_dir, self.logs_dir, self.cache_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
