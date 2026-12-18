#!/usr/bin/env bash
# One-command pipeline: generate -> distill -> train -> export/benchmark -> test
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
PY="${PYTHON:-python}"

echo "==> [0/5] environment"
$PY - <<'PYEOF'
import torch
print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
PYEOF

echo "==> [1/5] taxonomy + catalog + synthetic data (>=1,200 queries)"
$PY scripts/build_taxonomy_catalog.py
$PY -m src.data_gen.synthetic_queries --use-llm
test "$(cat data/train.jsonl data/val.jsonl data/test.jsonl | wc -l)" -ge 1200

echo "==> [2/5] teacher distillation (skipped automatically when qwen3-vl-30b-a3b-instruct is offline)"
$PY -m src.data_gen.llm_distiller --limit "${DISTILL_LIMIT:-200}"

echo "==> [3/5] train multi-task DeBERTa-v3 + CRF"
$PY -m src.train.trainer

echo "==> [4/5] export to ONNX + GPU benchmark"
$PY -m src.models.onnx_exporter

echo "==> [5/5] pytest"
$PY -m pytest -q

echo "DONE. Artifacts in outputs/{checkpoints,onnx,plots,metrics,logs}"
