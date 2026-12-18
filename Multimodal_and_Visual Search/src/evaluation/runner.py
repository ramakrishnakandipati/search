"""Runs all 120 benchmark queries across encoders and fusion modes."""
from __future__ import annotations
import json
import time
import pandas as pd
from PIL import Image
from config.settings import get_settings
from src.engine import FUSION_MODES, SearchEngine
from src.evaluation.metrics import summarize
from src.utils.logger import get_logger

log = get_logger("eval")


def _top1(res):
    return res["results"][0] if res["results"] else None


def run_eval(engine: SearchEngine, queries: list[dict], modes=FUSION_MODES, with_ablation=True) -> dict:
    s = get_settings()
    img_q = [q for q in queries if q["type"] == "image"]
    txt_q = [q for q in queries if q["type"] == "text"]
    cmp_q = [q for q in queries if q["type"] == "composed"]
    out: dict = {"encoders": {}, "fusion": {}}
    # warmup (CUDA kernels / cudnn) so latency isn't polluted
    warm = Image.open(s.data_dir / img_q[0]["image_path"])
    engine.search_image(warm); engine.search_text("a sofa")

    models = ["siglip"] + (["openclip"] if engine.bench else [])
    for m in models:
        for kind, qs in (("image_to_image", img_q), ("text_to_image", txt_q)):
            pq, lat = [], []
            for q in qs:
                t = time.perf_counter()
                if kind == "image_to_image":
                    r = engine.search_image(Image.open(s.data_dir / q["image_path"]), top_k=10, model=m)
                else:
                    r = engine.search_text(q["text"], top_k=10, model=m)
                lat.append((time.perf_counter() - t) * 1000)
                pq.append(dict(ranked=[x["sku_id"] for x in r["results"]], relevant=q["relevant"], top1=_top1(r),
                               expected=q["expected"]))
            out["encoders"].setdefault(m, {})[kind] = summarize(pq, lat)
            log.info("%s %s: R@1=%.3f R@10=%.3f", m, kind, out["encoders"][m][kind]["recall@1"], out["encoders"][m][kind]["recall@10"])

    configs = [(m, m, True) for m in modes] + ([("vlm_guided_no_hard_filters", "vlm_guided", False)] if with_ablation and "vlm_guided" in modes else [])
    for name, mode, vf in configs:
        if mode == "combiner_mlp" and engine.combiner is None:
            continue
        pq, lat, srcs = [], [], []
        for q in cmp_q:
            f = {"max_price": q["max_price"]} if False else None  # price comes from the modifier text itself
            t = time.perf_counter()
            r = engine.search_composed(Image.open(s.data_dir / q["image_path"]), q["modifier"], mode=mode, filters=f,
                                       top_k=10, use_vlm_filters=vf)
            lat.append((time.perf_counter() - t) * 1000)
            if r["analysis"]:
                srcs.append(r["analysis"]["source"])
            pq.append(dict(ranked=[x["sku_id"] for x in r["results"]], relevant=q["relevant"], top1=_top1(r),
                           expected=q["expected"]))
        sm = summarize(pq, lat)
        if srcs:
            sm["reasoner_sources"] = {k: srcs.count(k) for k in set(srcs)}
        out["fusion"][name] = sm
        log.info("composed %s: R@1=%.3f R@10=%.3f p50=%.0fms %s", name, sm["recall@1"], sm["recall@10"], sm["latency_p50_ms"], sm.get("reasoner_sources", ""))
    return out


def save_eval(res: dict, extra: dict | None = None):
    s = get_settings()
    res = {**res, **(extra or {})}
    (s.metrics_dir / "evaluation_summary.json").write_text(json.dumps(res, indent=1))
    rows = []
    for m, kinds in res["encoders"].items():
        for kind, v in kinds.items():
            rows.append({"group": "encoder", "config": m, "task": kind, **v})
    for m, v in res["fusion"].items():
        rows.append({"group": "fusion", "config": m, "task": "composed", **v})
    pd.DataFrame(rows).drop(columns=["reasoner_sources"], errors="ignore").to_csv(s.metrics_dir / "model_comparison.csv", index=False)
