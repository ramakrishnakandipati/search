"""Model comparison across flows -> outputs/metrics/model_comparison_flows.json

* SigLIP vs OpenCLIP on the SAME flow-A / flow-B protocol (in-stock hard rule, in-stock ground truth), incl. candidate recall@50
* image-only baseline for composed queries (modifier ignored) - how much does the modifier machinery add?
* model facts: parameter count, embedding dim, VRAM delta, encode throughput (img/s, text/s)
Fusion engines (C-F) and cold start (G) come from outputs/metrics/flows_report.json.

    python scripts/compare_models.py
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from PIL import Image
from config.settings import get_settings
from src.engine import SearchEngine
from src.evaluation.metrics import summarize
from src.index.vector_store import VectorStore
from src.models.combiner_net import load_combiner
from src.models.openclip_encoder import OpenCLIPEncoder
from src.models.siglip_encoder import SigLIPEncoder

s = get_settings()
gb = lambda: torch.cuda.memory_allocated() / 2**30  # noqa: E731
params = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731


def sync(): torch.cuda.synchronize() if torch.cuda.is_available() else None


facts = {}
m0 = gb(); sig = SigLIPEncoder(); facts["siglip"] = dict(params_m=round(params(sig.model) / 1e6, 1), dim=sig.dim, vram_gb=round(gb() - m0, 2))
m0 = gb(); oc = OpenCLIPEncoder(); facts["openclip"] = dict(params_m=round(params(oc.model) / 1e6, 1), dim=int(oc.dim), vram_gb=round(gb() - m0, 2))
m0 = gb(); cmb = load_combiner(); facts["combiner"] = dict(params_m=round(params(cmb) / 1e6, 2), dim=cmb.dim, vram_gb=round(gb() - m0, 3))

df_paths = [s.data_dir / p for p in __import__("pandas").read_parquet(s.data_dir / "catalog.parquet").image_path[:128]]
for name, enc in (("siglip", sig), ("openclip", oc)):
    imgs = [Image.open(p).convert("RGB") for p in df_paths]
    enc.encode_images(imgs[:8]); sync(); t = time.perf_counter(); enc.encode_images(imgs); sync()
    facts[name]["images_per_s"] = round(len(imgs) / (time.perf_counter() - t), 1)
    txt = ["a navy blue velvet three-seater sofa"] * 128
    enc.encode_texts(txt[:8]); sync(); t = time.perf_counter(); enc.encode_texts(txt); sync()
    facts[name]["texts_per_s"] = round(len(txt) / (time.perf_counter() - t), 1)

store, store_oc = VectorStore.load("siglip"), VectorStore.load("openclip")
eng = SearchEngine(sig, store, oc, store_oc, cmb)
Q = json.loads((s.data_dir / "queries.json").read_text())
meta = store.meta.set_index("sku_id")
FILT = {"in_stock_only": True}


def stage_eval(model: str, kind: str):
    ret = eng.bench if model == "openclip" else eng.primary
    pq, lat, ann_ok, enc_ms, ann_ms, rr_ms = [], [], [], [], [], []
    for q in [x for x in Q if x["type"] == kind]:
        rel = [r for r in q["relevant"] if bool(meta.loc[r, "in_stock"])]
        if not rel:
            continue
        t = time.perf_counter()
        if kind == "image":
            res = eng.search_image(Image.open(s.data_dir / q["image_path"]), FILT, 10, model); z = res["_vectors"]["image"]
        else:
            res = eng.search_text(q["text"], FILT, 10, model); z = res["_vectors"]["text"]
        lat.append((time.perf_counter() - t) * 1000)
        a, _ = ret.store.search(z, 50, None)
        ann_ok.append(bool(set(ret.store.meta.sku_id.iloc[a]) & set(rel)))
        L = res["latency_ms"]; enc_ms.append(L.get("encode_image", L.get("encode_text"))); ann_ms.append(L["ann_retrieval"]); rr_ms.append(L["rerank"])
        pq.append(dict(ranked=[r["sku_id"] for r in res["results"]], relevant=rel, top1=res["results"][0], expected=q["expected"]))
    out = summarize(pq, lat); out["candidate_recall_at_50"] = float(np.mean(ann_ok))
    out["stage_p50_ms"] = dict(encode=float(np.percentile(enc_ms, 50)), ann_filter=float(np.percentile(ann_ms, 50)), rerank=float(np.percentile(rr_ms, 50)))
    return out


# warm-up
w = Image.open(s.data_dir / Q[0]["image_path"]); eng.search_image(w, None, 10, "siglip"); eng.search_image(w, None, 10, "openclip")
res = {"facts": facts, "encoders": {m: {"A": stage_eval(m, "image"), "B": stage_eval(m, "text")} for m in ("siglip", "openclip")}}

# image-only baseline (modifier ignored) on the composed queries
pq, lat = [], []
for q in [x for x in Q if x["type"] == "composed"]:
    t = time.perf_counter(); r = eng.search_image(Image.open(s.data_dir / q["image_path"]), None, 10); lat.append((time.perf_counter() - t) * 1000)
    pq.append(dict(ranked=[x["sku_id"] for x in r["results"]], relevant=q["relevant"], top1=r["results"][0], expected=q["expected"]))
res["baseline_image_only_composed"] = summarize(pq, lat)
(s.metrics_dir / "model_comparison_flows.json").write_text(json.dumps(res, indent=1))
print(json.dumps(facts, indent=1))
for m in res["encoders"]:
    for f in "AB":
        v = res["encoders"][m][f]; print(m, f, {k: round(v[k], 3) for k in ("candidate_recall_at_50", "recall@1", "recall@10", "mrr@10", "attribute_accuracy", "latency_p50_ms")}, v["n_queries"])
b = res["baseline_image_only_composed"]; print("image-only baseline", {k: round(b[k], 3) for k in ("recall@1", "recall@10", "mrr@10")})
