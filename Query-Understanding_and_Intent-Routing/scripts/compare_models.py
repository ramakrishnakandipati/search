"""Compare every model/backend through the same held-out flows -> outputs/metrics/model_comparison.json + plots.

Models: DeBERTa-v3-small (ONNX Runtime GPU and PyTorch bf16), DeBERTa-v3-base (PyTorch bf16), dictionary heuristic (no ML).
The Qwen teacher is NOT measured (no server reachable); flow B uses the simulated stand-in for every model.
Train the base model first:  python -m src.train.trainer --backbone microsoft/deberta-v3-base --tag base
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from seqeval.metrics import classification_report, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, out_dir, path  # noqa: E402
from src.data_gen.llm_distiller import LLMTeacher  # noqa: E402
from src.flows import run_all_flows  # noqa: E402
from src.models.multitask_deberta import MultiTaskDeberta  # noqa: E402
from src.models.onnx_exporter import _time, sample_batch  # noqa: E402
from src.pipeline.backends import HeuristicBackend, OnnxBackend, PyTorchBackend  # noqa: E402
from src.pipeline.qu_router import QURouter  # noqa: E402
from src.train.dataset import load_tokenizer  # noqa: E402
from src.utils.gpu_monitor import amp_dtype, get_device  # noqa: E402

CFG = load_config()
SMALL, BASE = out_dir("checkpoints"), out_dir("checkpoints_base")
MODELS = [
    ("small_onnx", "DeBERTa-v3-small + CRF (ONNX Runtime GPU)", lambda: OnnxBackend(), SMALL),
    ("small_pt", "DeBERTa-v3-small + CRF (PyTorch bf16)", lambda: PyTorchBackend(SMALL), SMALL),
    ("base_pt", "DeBERTa-v3-base + CRF (PyTorch bf16)", lambda: PyTorchBackend(BASE), BASE),
    ("heuristic", "Dictionary heuristic (no ML)", lambda: HeuristicBackend(), None),
]


def per_tag(backend, split: str) -> dict[str, float]:
    rows = [json.loads(l) for l in open(path("data", f"{split}.jsonl"), encoding="utf-8")]
    gold, pred = [], []
    for i in range(0, len(rows), 64):
        chunk = rows[i:i + 64]
        outs = backend.infer([r["tokens"] for r in chunk])
        for r, o in zip(chunk, outs):
            gold.append(r["tags"]); pred.append(o.tags[: len(r["tags"])])
    rep = classification_report(gold, pred, output_dict=True, zero_division=0)
    d = {k: round(v["f1-score"], 4) for k, v in rep.items() if k not in ("micro avg", "macro avg", "weighted avg")}
    d["ALL"] = round(f1_score(gold, pred), 4)
    return d


def bench_pytorch(ckpt: Path) -> dict:
    dev = get_device()
    model = MultiTaskDeberta.load(ckpt, dev).float().eval()
    tok = load_tokenizer(ckpt)
    cpu_b = sample_batch(tok, CFG["benchmark"]["batch_size"], "test")
    b = {k: v.to(dev) for k, v in cpu_b.items()}
    res = {}
    with torch.no_grad():
        for name, amp in (("eager_fp32", False), (f"amp_{str(amp_dtype()).split('.')[-1]}", True)):
            def fn():
                with torch.autocast(device_type=dev.type, dtype=amp_dtype(), enabled=amp and dev.type == "cuda"):
                    return model(b["input_ids"], b["attention_mask"], b["word_index"])
            t = _time(fn, CFG["benchmark"]["iters"], CFG["benchmark"]["warmup"], dev.type == "cuda")
            res[name] = {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95)), "p99_ms": float(np.percentile(t, 99))}
    params = sum(p.numel() for p in model.parameters())
    del model
    torch.cuda.empty_cache()
    return {"params_m": round(params / 1e6, 1), "latency": res}


def main() -> None:
    out: dict = {"models": {}, "note": "All rows evaluated on the same 479 held-out queries (test + out-of-template). Qwen teacher not measured."}
    bench = {str(SMALL): bench_pytorch(SMALL), str(BASE): bench_pytorch(BASE)}
    ort_lat = json.loads((out_dir("metrics") / "latency_benchmark.json").read_text(encoding="utf-8"))["results"].get("onnxruntime_gpu")
    for key, label, make, ckpt in MODELS:
        print("==", label, flush=True)
        backend = make()
        router = QURouter(backend=backend, teacher=LLMTeacher(base_url="http://127.0.0.1:9/v1"))
        rep = run_all_flows(router, save=False)
        entry = {"label": label, "backend": backend.name, "overall": rep["overall"],
                 "flows": {f["id"]: {"name": f["name"], "population": f["population"],
                                     "metrics": {k: v for s in f["stages"] for k, v in s["metrics"].items()}} for f in rep["flows"]},
                 "per_tag_f1_test": per_tag(backend, "test"), "per_tag_f1_ood": per_tag(backend, "ood_test")}
        if ckpt is not None:
            tm = json.loads((out_dir("metrics") / ("train_metrics.json" if ckpt == SMALL else "train_metrics_base.json")).read_text(encoding="utf-8"))
            entry["train"] = {k: tm[k] for k in ("backbone", "epochs_run", "train_seconds", "temperature", "ece_after")}
            entry["split_metrics"] = {s: {k: v for k, v in tm[s].items() if not isinstance(v, dict)} for s in ("val", "test", "ood_test")}
            b = bench[str(ckpt)]
            entry["params_m"], entry["latency_batch8_ms"] = b["params_m"], b["latency"]
            if key == "small_onnx" and ort_lat:
                entry["latency_batch8_ms"] = {"onnxruntime_gpu": {k: ort_lat[k] for k in ("p50_ms", "p95_ms", "p99_ms")}}
        else:
            entry["params_m"] = 0.0
        out["models"][key] = entry
        del router, backend
        torch.cuda.empty_cache()
    (out_dir("metrics") / "model_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ---- plots
    names = {k: m["label"].replace(" + CRF", "").replace(" (", "\n(") for k, m in out["models"].items()}
    cols = ["#0E7C86", "#2563EB", "#7A4FB5", "#8A94A6"]
    keys = ["entity_span_f1", "hard_filter_exact_match", "residual_exact_match", "precision_at_8_vs_oracle_constraints"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.2
    for i, (k, m) in enumerate(out["models"].items()):
        vals = [m["overall"]["headline"][x] for x in keys]
        bars = ax.bar(np.arange(len(keys)) + (i - 1.5) * w, vals, w, label=names[k].replace("\n", " "), color=cols[i])
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(keys)), ["entity span-F1", "hard-filter exact match", "residual exact match", "precision@8 vs oracle"])
    ax.set_ylim(0, 1.12); ax.legend(fontsize=7, loc="lower left"); ax.set_title("Model comparison: end-to-end quality on 479 held-out queries")
    fig.tight_layout(); fig.savefig(out_dir("plots") / "model_comparison_quality.png", dpi=150); plt.close(fig)

    lat = {}
    for k, m in out["models"].items():
        if "latency_batch8_ms" in m:
            for name, v in m["latency_batch8_ms"].items():
                lat[f"{m['label'].split('(')[0].strip().replace(' + CRF', '')}\n{name}"] = v
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(lat))
    for i, (p, c) in enumerate((("p50_ms", "#2563EB"), ("p95_ms", "#F59E0B"), ("p99_ms", "#E4572E"))):
        ax.bar(x + (i - 1) * 0.27, [v[p] for v in lat.values()], 0.27, label=p[:3].upper(), color=c)
    ax.set_xticks(x, list(lat), fontsize=7); ax.set_ylabel("ms / batch of 8"); ax.legend(); ax.set_title("Model latency (RTX 3090, shared GPU)")
    fig.tight_layout(); fig.savefig(out_dir("plots") / "model_comparison_latency.png", dpi=150); plt.close(fig)
    print("wrote model_comparison.json + 2 plots")


if __name__ == "__main__":
    main()
