"""Data gen -> enrichment -> index -> evaluation -> visualizations -> outputs/."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import get_pipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-llm", action="store_true", help="force rule-based enrichment/parsing")
    ap.add_argument("--train", action="store_true", help="also run contrastive fine-tuning and re-evaluate")
    ap.add_argument("--regenerate", action="store_true", help="regenerate synthetic catalog")
    a = ap.parse_args()
    out = get_pipeline().run_all(use_llm=not a.skip_llm, train=a.train, regenerate=a.regenerate)
    print(json.dumps(out, indent=2))
