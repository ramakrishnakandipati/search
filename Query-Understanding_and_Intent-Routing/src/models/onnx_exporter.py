"""Export encoder + heads to ONNX (opset 17, dynamic axes) and benchmark Eager vs AMP vs ONNX Runtime GPU."""
from __future__ import annotations

import os

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import load_config, out_dir, path
from src.models.multitask_deberta import ExportWrapper, MultiTaskDeberta
from src.train.dataset import encode_words, load_tokenizer, make_collate
from src.utils.gpu_monitor import amp_dtype, get_device
from src.utils.logger import get_logger

log = get_logger("onnx")
CFG = load_config()


def sample_batch(tok, n: int, split: str = "test") -> dict[str, torch.Tensor]:
    rows = [json.loads(l) for l in open(path("data", f"{split}.jsonl"), encoding="utf-8")][:n]
    items = []
    for r in rows:
        e = encode_words(tok, r["tokens"], CFG["model"]["max_length"])
        items.append({**e, "tag_ids": [0] * len(e["word_index"]), "intent": 0})
    return make_collate(tok.pad_token_id)(items)


def export(ckpt: Path, onnx_path: Path) -> Path:
    tok = load_tokenizer(ckpt)
    model = MultiTaskDeberta.load(ckpt, "cpu").float().eval()
    wrapper = ExportWrapper(model).eval()
    b = sample_batch(tok, 4, "val")
    args = (b["input_ids"], b["attention_mask"], b["word_index"])
    axes = {"input_ids": {0: "batch_size", 1: "seq_len"}, "attention_mask": {0: "batch_size", 1: "seq_len"},
            "word_index": {0: "batch_size", 1: "n_words"}, "intent_logits": {0: "batch_size"},
            "emissions": {0: "batch_size", 1: "n_words"}}
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(input_names=["input_ids", "attention_mask", "word_index"], output_names=["intent_logits", "emissions"],
              dynamic_axes=axes, opset_version=17, do_constant_folding=True)
    try:
        torch.onnx.export(wrapper, args, str(onnx_path), dynamo=False, **kw)
        how = "torch.onnx.export (TorchScript exporter)"
    except Exception as e:  # fall back to the dynamo exporter
        log.warning("legacy export failed (%s); trying dynamo exporter", e)
        torch.onnx.export(wrapper, args, str(onnx_path), dynamo=True, **{k: v for k, v in kw.items() if k != "dynamic_axes"},
                          dynamic_shapes=None)
        how = "torch.onnx.export (dynamo)"
    import onnx
    onnx.checker.check_model(onnx.load(str(onnx_path), load_external_data=False))
    meta = {"opset": 17, "exporter": how, "size_mb": round(onnx_path.stat().st_size / 2**20, 1), "inputs": kw["input_names"],
            "outputs": kw["output_names"], "dynamic_axes": list(axes), "quantization": "none (fp32 graph; fp16/bf16 via AMP in eager only)"}
    (out_dir("onnx") / "export_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("exported %s (%s MB) via %s", onnx_path, meta["size_mb"], how)
    return onnx_path


def make_session(onnx_path: Path):
    import onnxruntime as ort
    avail = ort.get_available_providers()
    providers = [p for p in (("TensorrtExecutionProvider",) if os.getenv("QU_ENABLE_TRT") == "1" else ()) + ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
    return sess


def parity(ckpt: Path, onnx_path: Path) -> dict[str, float]:
    tok = load_tokenizer(ckpt)
    model = MultiTaskDeberta.load(ckpt, "cpu").float().eval()
    b = sample_batch(tok, 32, "test")
    with torch.no_grad():
        lg, em = model(b["input_ids"], b["attention_mask"], b["word_index"])
    sess = make_session(onnx_path)
    feed = {k: b[k].numpy() for k in ("input_ids", "attention_mask", "word_index")}
    o_lg, o_em = sess.run(["intent_logits", "emissions"], feed)
    mask = b["word_mask"].numpy()[..., None]
    res = {"provider": sess.get_providers()[0], "max_abs_diff_logits": float(np.abs(lg.numpy() - o_lg).max()),
           "max_abs_diff_emissions": float((np.abs(em.numpy() - o_em) * mask).max()),
           "argmax_agreement": float((lg.argmax(1).numpy() == o_lg.argmax(1)).mean())}
    assert res["max_abs_diff_logits"] < 5e-2 and res["argmax_agreement"] == 1.0, f"ONNX parity failed: {res}"
    return res


def _time(fn: Callable[[], Any], iters: int, warmup: int, sync: bool) -> np.ndarray:
    for _ in range(warmup):
        fn()
    if sync:
        torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if sync:
            torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return np.array(ts)


def benchmark(ckpt: Path, onnx_path: Path) -> dict[str, Any]:
    bc = CFG["benchmark"]
    device = get_device()
    tok = load_tokenizer(ckpt)
    model = MultiTaskDeberta.load(ckpt, device).float().eval()
    cpu_b = sample_batch(tok, bc["batch_size"], "test")
    b = {k: v.to(device) for k, v in cpu_b.items()}
    sync = device.type == "cuda"
    results: dict[str, np.ndarray] = {}

    with torch.no_grad():
        results["pytorch_eager_fp32"] = _time(lambda: model(b["input_ids"], b["attention_mask"], b["word_index"]), bc["iters"], bc["warmup"], sync)

        def amp():
            with torch.autocast(device_type=device.type, dtype=amp_dtype(), enabled=sync):
                return model(b["input_ids"], b["attention_mask"], b["word_index"])
        results[f"pytorch_amp_{str(amp_dtype()).split('.')[-1]}"] = _time(amp, bc["iters"], bc["warmup"], sync)

    sess = make_session(onnx_path)
    feed = {k: cpu_b[k].numpy() for k in ("input_ids", "attention_mask", "word_index")}
    prov = sess.get_providers()[0]
    label = "onnxruntime_gpu" if prov in ("CUDAExecutionProvider", "TensorrtExecutionProvider") else "onnxruntime_cpu"
    results[label] = _time(lambda: sess.run(None, feed), bc["iters"], bc["warmup"], False)

    stats = {k: {"p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)), "p99_ms": float(np.percentile(v, 99)),
                 "mean_ms": float(v.mean()), "qps": float(bc["batch_size"] * 1000 / v.mean())} for k, v in results.items()}
    report = {"device": torch.cuda.get_device_name(0) if sync else "cpu", "batch_size": bc["batch_size"], "iters": bc["iters"],
              "warmup": bc["warmup"], "onnx_provider": prov, "results": stats}
    (out_dir("metrics") / "latency_benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(out_dir("metrics") / "latency_benchmark.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["backend", "p50_ms", "p95_ms", "p99_ms", "mean_ms", "qps"])
        for k, s in stats.items():
            w.writerow([k, *(round(s[c], 3) for c in ("p50_ms", "p95_ms", "p99_ms", "mean_ms", "qps"))])

    names = list(stats)
    x = np.arange(len(names))
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for i, (p, c) in enumerate((("p50_ms", "#3b6fb6"), ("p95_ms", "#e0a030"), ("p99_ms", "#c0504d"))):
        ax[0].bar(x + (i - 1) * 0.27, [stats[n][p] for n in names], 0.27, label=p[:3].upper(), color=c)
    ax[0].set_xticks(x, names, rotation=15); ax[0].set_ylabel("ms / batch"); ax[0].legend()
    ax[0].set_title(f"Latency, batch={bc['batch_size']} ({report['device']})")
    for n, v in results.items():
        ax[1].hist(v, bins=40, alpha=0.55, label=n)
    ax[1].set_xlabel("ms"); ax[1].set_title("Latency distribution"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir("plots") / "latency_comparison.png", dpi=140); plt.close(fig)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()
    ckpt, onnx_path = out_dir("checkpoints"), out_dir("onnx") / "model.onnx"
    if not args.skip_export:
        export(ckpt, onnx_path)
    par = parity(ckpt, onnx_path)
    print("parity:", par)
    rep = benchmark(ckpt, onnx_path)
    rep["parity"] = par
    (out_dir("metrics") / "latency_benchmark.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep["results"], indent=2))


if __name__ == "__main__":
    main()
