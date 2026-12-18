"""PowerShell/cross-platform equivalent of run_e2e.sh."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ("taxonomy + catalog", [sys.executable, "scripts/build_taxonomy_catalog.py"]),
    ("synthetic data", [sys.executable, "-m", "src.data_gen.synthetic_queries", "--use-llm"]),
    ("teacher distillation", [sys.executable, "-m", "src.data_gen.llm_distiller", "--limit", "200"]),
    ("train", [sys.executable, "-m", "src.train.trainer"]),
    ("onnx export + benchmark", [sys.executable, "-m", "src.models.onnx_exporter"]),
    ("flows report", [sys.executable, "-m", "src.flows"]),
    ("render README flows", [sys.executable, "scripts/render_readme_flows.py"]),
    ("pytest", [sys.executable, "-m", "pytest", "-q"]),
]

if __name__ == "__main__":
    env = {**os.environ, "PYTHONUTF8": "1"}
    for i, (name, cmd) in enumerate(STEPS, 1):
        print(f"==> [{i}/{len(STEPS)}] {name}", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print("DONE")
