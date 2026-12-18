"""Single command: generate data -> build index -> train XGB/LGBM/DCN-v2 -> evaluate -> export plots/metrics.

Usage: python scripts/run_e2e_pipeline.py [--small] [--skip-data] [--data-only]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training import run_pipeline  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--small", action="store_true", help="fast smoke-scale run")
    ap.add_argument("--skip-data", action="store_true", help="reuse outputs/data if present")
    ap.add_argument("--data-only", action="store_true", help="only generate the dataset")
    a = ap.parse_args()
    run_pipeline(load_config(small=a.small), skip_data=a.skip_data, data_only=a.data_only)


if __name__ == "__main__":
    main()
