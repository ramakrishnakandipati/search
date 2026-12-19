"""Settings (pydantic + YAML) and CUDA device manager."""
from __future__ import annotations
import os, shutil, json, time
from pathlib import Path
from functools import lru_cache
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel
from pydantic_settings import BaseSettings

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
for _k, _v in {"HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TOKENIZERS_PARALLELISM": "false"}.items():
    os.environ.setdefault(_k, _v)


class LLMSettings(BaseSettings):
    local_llm_base_url: str = "http://127.0.0.1:1234"
    local_llm_api_key: str = "not-needed"
    local_llm_model: str = "qwen3-vl-30b-a3b-instruct"
    model_config = {"env_file": str(ROOT / ".env"), "extra": "ignore"}


class Settings(BaseModel):
    models: dict
    retrieval: dict
    ltr: dict
    data: dict
    api: dict
    ui: dict


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        return Settings(**yaml.safe_load(f))


class Paths:
    """outputs/ layout; every write is mirrored to a timestamped copy + `latest` (plain copy; symlinks need admin on Windows)."""

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root or os.environ.get("HRE_OUTPUTS") or ROOT / "outputs")
        for d in ("data", "models", "metrics", "plots", "logs"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.data, self.models = self.root / "data", self.root / "models"
        self.metrics, self.plots, self.logs = self.root / "metrics", self.root / "plots", self.root / "logs"

    def snapshot(self, path: Path) -> Path:
        """Keep a timestamped copy under <dir>/history/ alongside the 'latest' file at `path`."""
        if path.is_file():
            h = path.parent / "history"; h.mkdir(exist_ok=True)
            shutil.copy2(path, h / f"{time.strftime('%Y%m%d_%H%M%S')}_{path.name}")
        return path

    def write_json(self, path: Path, obj) -> Path:
        path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
        return self.snapshot(path)


class DeviceManager:
    def __init__(self):
        import torch
        self.torch = torch
        self.cuda = torch.cuda.is_available()
        self.device = "cuda" if self.cuda else "cpu"
        if self.cuda and torch.cuda.is_bf16_supported() and os.environ.get("HRE_DTYPE") == "bf16":
            self.dtype = torch.bfloat16
        else:
            self.dtype = torch.float16 if self.cuda else torch.float32

    def info(self) -> dict:
        t = self.torch
        if not self.cuda:
            return {"cuda": False, "device": "cpu"}
        free, total = t.cuda.mem_get_info()
        return {"cuda": True, "device": t.cuda.get_device_name(0), "torch": t.__version__,
                "vram_total_gb": round(total / 2**30, 2), "vram_used_gb": round((total - free) / 2**30, 2)}


@lru_cache(maxsize=1)
def get_device() -> DeviceManager:
    return DeviceManager()
