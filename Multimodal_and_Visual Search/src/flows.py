"""End-to-end flows: per-stage metrics, worked examples (>=2 per flow) and an overall scorecard.

Flows (all REAL runs - nothing simulated; flow D really takes the offline-VLM fallback path):
  A  Image -> Image visual search              (40 noisy-crop queries)
  B  Text  -> Image cross-modal search          (40 description queries)
  C  Composed - vlm_guided, live qwen3-vl       (40 composed queries; needs the local VLM, else it is skipped)
  D  Composed - vlm_guided, VLM OFFLINE         (same queries, endpoint unreachable -> SigLIP probe + regex fallback)
  E  Composed - combiner_mlp                    (trained CombinerNet)
  F  Composed - vector_arithmetic               (training-free)
  G  Cold-start onboarding                      (20 SKUs removed from a copy of the index, live-upserted, re-queried)

    python -m src.flows                 # -> outputs/metrics/flows_report.json, outputs/flows/*.jpg, outputs/plots/flows_overview.png
    python -m src.flows --readme        # also rewrites the FLOWS block of README.md
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

from config.settings import ROOT, get_settings
from src.evaluation.metrics import attribute_accuracy, mrr_at_k, ndcg_at_k, recall_at_k
from src.index.vector_store import COLOR_SYNONYMS, VectorStore, normalize_category
from src.models.qwen_vl_reasoner import QwenVLReasoner, parse_modifier
from src.utils.logger import get_logger

log = get_logger("flows")
S = get_settings()
FILTERS_IMG_TXT = {"in_stock_only": True}
COMPOSED_STAGES = ["1 Encode reference image", "2 Reason / fuse query", "3 ANN retrieval (top-50)", "4 Hard filters", "5 Re-rank + top-K"]
SIMPLE_STAGES = ["1 Encode query", "2 ANN retrieval (top-50)", "3 Hard filters", "4 Re-rank + top-K"]
COLD_STAGES = ["1 Encode new image", "2 Append to FAISS + metadata", "3 Persist index", "4 Retrieve new SKU"]


def _diagram(nodes, edges) -> dict[str, str]:
    m = ["flowchart LR"] + [f'  {i}["{lbl}"]' for i, lbl in nodes] + [
        f'  {a} -->|"{l}"| {b}' if l else f"  {a} --> {b}" for a, b, l in edges]
    d = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#eef3fb", color="#3b6fb6", fontname="Helvetica"];'] + [
        f'{i} [label="{lbl.replace("<br/>", chr(92) + "n")}"];' for i, lbl in nodes] + [
        f'{a} -> {b} [label="{l}", fontsize=10];' if l else f"{a} -> {b};" for a, b, l in edges] + ["}"]
    return {"mermaid": "\n".join(m), "dot": "\n".join(d)}


def _simple(kind: str) -> dict:
    enc = "SigLIP image encoder<br/>bf16 · L2" if kind == "image" else "SigLIP text encoder<br/>bf16 · L2"
    return _diagram([("Q", "image query" if kind == "image" else "text query"), ("E", enc), ("A", "FAISS ANN<br/>top-50"),
                     ("F", "hard filters<br/>in_stock"), ("R", "re-rank<br/>sigmoid + margin"), ("O", "top-K SKUs")],
                    [("Q", "E", ""), ("E", "A", "z"), ("A", "F", "50 cand."), ("F", "R", "pool"), ("R", "O", "")])


def _composed(mid_label: str, filt: str) -> dict:
    return _diagram([("Q", "reference image<br/>+ modifier"), ("E", "SigLIP image enc."), ("M", mid_label),
                     ("A", "FAISS ANN<br/>top-50"), ("F", filt), ("R", "re-rank"), ("O", "top-K SKUs")],
                    [("Q", "E", ""), ("E", "M", "z_img"), ("M", "A", "fused q"), ("A", "F", ""), ("F", "R", ""), ("R", "O", "")])


FLOWS: dict[str, dict] = {
    "A": dict(name="A · Image → Image", kind="image", stages=SIMPLE_STAGES, diagram=_simple("image"),
              desc="Upload a product photo; retrieve visually similar SKUs. Queries are noisy crops (82-95 %) of catalog images. "
                   "Hard rule: in-stock only (metrics use the in-stock subset of ground truth)."),
    "B": dict(name="B · Text → Image", kind="text", stages=SIMPLE_STAGES, diagram=_simple("text"),
              desc="Natural-language description matched against product imagery (SigLIP sigmoid scorer drives the cross-modal re-rank). In-stock only."),
    "C": dict(name="C · Composed — vlm_guided (live Qwen3-VL)", kind="composed", mode="vlm_guided", stages=COMPOSED_STAGES,
              diagram=_composed("qwen3-vl-30b-a3b<br/>JSON: caption + filters<br/>+ SigLIP-probe guards", "VLM filters<br/>category · color · price"),
              desc="Reference image + modifier go to the local VLM; its target caption is encoded by SigLIP and fused with the image embedding; "
                   "VLM-extracted hard filters (guarded by the SigLIP category probe) cut the pool."),
    "D": dict(name="D · Composed — vlm_guided, VLM offline (fallback)", kind="composed", mode="vlm_guided", offline=True, stages=COMPOSED_STAGES,
              diagram=_composed("VLM unreachable -> fallback<br/>SigLIP zero-shot probe<br/>+ regex parser", "regex filters<br/>color · material · price"),
              desc="Same queries with the VLM endpoint unreachable. The engine logs the fallback and answers with a SigLIP attribute probe + regex parser. This is the real fallback path."),
    "E": dict(name="E · Composed — combiner_mlp", kind="composed", mode="combiner_mlp", stages=COMPOSED_STAGES,
              diagram=_composed("CombinerNet (residual MLP)<br/>img + modifier-text emb", "price from modifier"),
              desc="Trained residual CombinerNet maps (reference image emb, modifier text emb) to a target embedding. Only the price rule from the modifier is applied."),
    "F": dict(name="F · Composed — vector_arithmetic", kind="composed", mode="vector_arithmetic", stages=COMPOSED_STAGES,
              diagram=_composed("norm(α·z_img + β·z_tgt − γ·z_src)<br/>captions from probe + regex", "price from modifier"),
              desc="Training-free: q = norm(α·z_img + β·z_target_text − γ·z_source_text), captions built from the SigLIP probe and a regex parse of the modifier."),
    "G": dict(name="G · Cold-start SKU onboarding", kind="coldstart", stages=COLD_STAGES,
              diagram=_diagram([("N", "new product<br/>image + metadata"), ("E", "SigLIP encode<br/>GPU"), ("U", "append to FAISS<br/>+ metadata row"), ("P", "persist index<br/>files"), ("T", "image search<br/>(noisy crop)")],
                               [("N", "E", ""), ("E", "U", "z"), ("U", "P", ""), ("P", "T", "retrievable?")]),
              desc="20 SKUs are removed from a copy of the index, then live-upserted one by one and queried again with a noisy crop. Measures whether a brand-new SKU becomes top-1 immediately."),
}


# ----------------------------------------------------------------------------------------------- helpers
def _rank(ids: list[str], rel: set[str]) -> int | None:
    for i, s in enumerate(ids, 1):
        if s in rel:
            return i
    return None


def _p(v, q):
    return float(np.percentile(v, q)) if len(v) else 0.0


def _r(x, n=4):
    return None if x is None else round(float(x), n)


def _aliases(color: str) -> set[str]:
    return {color} | {k for k, v in COLOR_SYNONYMS.items() if v == color} | {color.split()[0]}


_OFFLINE: dict = {}


class OfflineReasoner(QwenVLReasoner):
    """Real reasoner pointed at a dead endpoint (no probing of other ports) -> exercises the genuine fallback."""
    def __init__(self):
        super().__init__("http://127.0.0.1:9", "qwen3-vl-30b-a3b-instruct")

    def _candidates(self): return [self.base]


def _engine_for(flow: dict, base):
    from src.engine import SearchEngine
    if flow.get("offline"):
        key = id(base)
        if key not in _OFFLINE:   # one reasoner => the dead endpoint is probed once, not per query
            _OFFLINE[key] = SearchEngine(base.siglip, base.store, combiner=base.combiner, reasoner=OfflineReasoner())
        return _OFFLINE[key]
    return base


def _top(res_list, n=5):
    return [dict(sku_id=r["sku_id"], title=r["title"], price=round(r["price"], 2), score=round(r["score"], 4),
                 color=r["color"], category=r["category"], in_stock=bool(r["in_stock"])) for r in res_list[:n]]


# ----------------------------------------------------------------------------------------------- tracing
def trace(engine, flow_id: str, q: dict, top_k: int = 10) -> dict:
    """Run ONE query through a flow and return stage-by-stage outputs + timings + ranks. `q` keys: image(PIL)|image_path,
    text (type=text), modifier (composed), relevant (optional), expected (optional), target_color (optional)."""
    fl = FLOWS[flow_id]
    kind, store = fl["kind"], engine.store
    eng = _engine_for(fl, engine)
    rel = set(q.get("relevant") or [])
    row_of = {s: i for i, s in enumerate(store.meta.sku_id)}
    img = q.get("image")
    if img is None and q.get("image_path"):
        img = Image.open(S.data_dir / q["image_path"]).convert("RGB")
    st: list[dict] = []

    if kind == "image":
        filters = dict(FILTERS_IMG_TXT)
        res = eng.search_image(img, filters, top_k); z = res["_vectors"]["image"]
    elif kind == "text":
        filters = dict(FILTERS_IMG_TXT)
        res = eng.search_text(q["text"], filters, top_k); z = res["_vectors"]["text"]
    else:
        res = eng.search_composed(img, q["modifier"], fl["mode"], None, top_k); z = res["_vectors"]["fused"]
        filters = res["applied_filters"]
    lat = res["latency_ms"]

    t = time.perf_counter(); a_idx, a_sc = store.search(z, S.top_k_ann, None); t_ann = (time.perf_counter() - t) * 1000
    t = time.perf_counter(); f_idx, f_sc = store.search(z, S.top_k_ann, filters); t_flt = (time.perf_counter() - t) * 1000
    ann_ids, pool_ids = store.meta.sku_id.iloc[a_idx].tolist(), store.meta.sku_id.iloc[f_idx].tolist()
    final_ids = [r["sku_id"] for r in res["results"]]
    r_ann, r_pool, r_final = _rank(ann_ids, rel), _rank(pool_ids, rel), _rank(final_ids, rel)
    r_annorder = _rank(pool_ids[:top_k], rel)
    meta = store.meta

    # --- stage 1
    if kind == "composed":
        st.append(dict(name=fl["stages"][0], ms=lat["encode_image"], info=dict(embedding_dim=int(z.shape[0]), l2_norm=_r(np.linalg.norm(res["_vectors"]["image"]), 4))))
        mid_ms = sum(lat.get(k, 0) for k in ("vlm_reasoning", "attribute_probe", "encode_text", "fusion"))
        an = res.get("analysis") or {}
        tgt = meta.iloc[row_of[next(iter(rel))]] if rel and next(iter(rel)) in row_of else None
        shift = None
        if tgt is not None:
            tv = store.vecs[row_of[tgt.sku_id]]
            shift = float(z @ tv - z @ res["_vectors"]["image"])   # does the fused query prefer the target over the reference?
        info: dict[str, Any] = dict(mode=fl["mode"], fused_margin_target_vs_ref=_r(shift))
        if fl["mode"] == "vlm_guided":
            tc = q.get("target_color")
            cap = (an.get("target_visual_caption") or "").lower()
            info.update(reasoner_source=an.get("source"), reasoner_error=an.get("error"), vlm_category=an.get("category"), vlm_color=an.get("color"),
                        vlm_material=an.get("material"), target_caption=an.get("target_visual_caption"), guard_notes=an.get("notes", []),
                        category_correct=(normalize_category(an.get("category")) == (q.get("expected") or {}).get("category")) if q.get("expected") else None,
                        caption_mentions_target_color=(any(a in cap for a in _aliases(tc)) if tc else None),
                        color_filter_correct=(res["applied_filters"].get("color") == tc) if tc else None)
        elif fl["mode"] == "vector_arithmetic":
            info.update(source_caption=None, target_caption=an.get("target_visual_caption"), probed_category=an.get("category"), probed_color=an.get("color"),
                        parsed_color_correct=(an.get("filters", {}).get("color") == q.get("target_color")) if q.get("target_color") else None)
        else:
            info.update(modifier_text=q["modifier"], note="residual MLP: img + gate*delta + W_t*txt")
        st.append(dict(name=fl["stages"][1], ms=round(mid_ms, 2), info=info))
        off = 2
    else:
        enc_ms = lat.get("encode_image", lat.get("encode_text", 0))
        st.append(dict(name=fl["stages"][0], ms=enc_ms, info=dict(embedding_dim=int(z.shape[0]), l2_norm=_r(np.linalg.norm(z), 4))))
        off = 1
    st.append(dict(name=fl["stages"][off], ms=round(t_ann, 2),
                   info=dict(candidates=len(ann_ids), target_in_candidates=(r_ann is not None) if rel else None, target_rank_in_ann=r_ann,
                             top1_cosine=_r(a_sc[0]) if len(a_sc) else None)))
    st.append(dict(name=fl["stages"][off + 1], ms=round(max(t_flt - t_ann, 0.0), 2),
                   info=dict(filters={k: v for k, v in filters.items() if v not in (None, False)}, pool_size=len(pool_ids),
                             target_kept=(r_pool is not None) if (rel and r_ann is not None) else None)))
    st.append(dict(name=fl["stages"][off + 2], ms=lat["rerank"],
                   info=dict(returned=len(final_ids), target_rank_ann_order=r_annorder, target_rank_final=r_final,
                             top1=final_ids[0] if final_ids else None, top1_title=res["results"][0]["title"] if res["results"] else None)))
    top1 = res["results"][0] if res["results"] else None
    return dict(flow=flow_id, stages=st, total_ms=lat["total"], results=_top(res["results"], 5), final_ids=final_ids,
                rank_final=r_final, rank_ann=r_ann, rank_pool=r_pool, rank_annorder=r_annorder, top1=top1,
                pool_size=len(pool_ids), analysis=res.get("analysis"), applied_filters=filters)


# ----------------------------------------------------------------------------------------------- aggregation
def _stage_metrics(flow_id: str, traces: list[dict], qs: list[dict]) -> list[dict]:
    fl = FLOWS[flow_id]
    kind = fl["kind"]
    n_st = len(traces[0]["stages"])
    out = []
    for i in range(n_st):
        ms = [t["stages"][i]["ms"] for t in traces]
        m: dict[str, Any] = dict(stage=fl["stages"][i], p50_ms=_r(_p(ms, 50), 2), p95_ms=_r(_p(ms, 95), 2), metrics={})
        infos = [t["stages"][i]["info"] for t in traces]
        k = fl["stages"][i]
        if k.startswith("1"):
            m["metrics"] = {"mean_l2_norm": _r(np.mean([x["l2_norm"] for x in infos]), 4)}
        elif k.startswith("2 Reason"):
            sh = [x["fused_margin_target_vs_ref"] for x in infos if x.get("fused_margin_target_vs_ref") is not None]
            mm = {"fused_margin_target_vs_ref(mean)": _r(np.mean(sh)), "fused_prefers_target": _r(np.mean([s > 0 for s in sh]))}
            if fl["mode"] == "vlm_guided":
                src = [x["reasoner_source"] for x in infos]
                mm.update({"live_vlm_rate": _r(np.mean([s == "qwen-vl" for s in src])), "fallback_rate": _r(np.mean([s == "fallback" for s in src])),
                           "category_accuracy": _r(np.mean([x["category_correct"] for x in infos if x["category_correct"] is not None])),
                           "caption_has_target_color": _r(np.mean([x["caption_mentions_target_color"] for x in infos])),
                           "color_filter_accuracy": _r(np.mean([x["color_filter_correct"] for x in infos])),
                           "guard_override_rate": _r(np.mean([bool(x["guard_notes"]) for x in infos]))})
            elif fl["mode"] == "vector_arithmetic":
                mm["parsed_color_accuracy"] = _r(np.mean([x["parsed_color_correct"] for x in infos]))
            m["metrics"] = mm
        elif "ANN" in k:
            m["metrics"] = {"candidate_recall@50": _r(np.mean([x["target_in_candidates"] for x in infos])),
                            "mean_rank_when_found": _r(np.mean([x["target_rank_in_ann"] for x in infos if x["target_rank_in_ann"]] or [np.nan]), 2)}
        elif "filters" in k:
            kept = [x["target_kept"] for x in infos if x["target_kept"] is not None]
            m["metrics"] = {"target_kept_rate": _r(np.mean(kept)) if kept else None, "mean_pool_size": _r(np.mean([x["pool_size"] if "pool_size" in x else 0 for x in infos]), 1),
                            "empty_pool_rate": _r(np.mean([x["pool_size"] == 0 for x in infos]))}
        else:
            per = [dict(ranked=t["final_ids"], relevant=q["relevant"], top1=t["top1"], expected=q["expected"]) for t, q in zip(traces, qs)]
            ann_order = [t["rank_annorder"] for t in traces]
            m["metrics"] = {"recall@1": _r(np.mean([recall_at_k(p["ranked"], p["relevant"], 1) for p in per])),
                            "recall@5": _r(np.mean([recall_at_k(p["ranked"], p["relevant"], 5) for p in per])),
                            "recall@10": _r(np.mean([recall_at_k(p["ranked"], p["relevant"], 10) for p in per])),
                            "mrr@10": _r(np.mean([mrr_at_k(p["ranked"], p["relevant"], 10) for p in per])),
                            "ndcg@10": _r(np.mean([ndcg_at_k(p["ranked"], p["relevant"], 10) for p in per])),
                            "attribute_accuracy": _r(np.mean([attribute_accuracy(p["top1"], p["expected"]) for p in per])),
                            "recall@1_before_rerank": _r(np.mean([r == 1 for r in ann_order])),
                            "rerank_uplift_r@1": _r(np.mean([t["rank_final"] == 1 for t in traces]) - np.mean([r == 1 for r in ann_order]))}
        out.append(m)
    return out


def _overall(flow_id: str, traces, qs, stage_metrics, elapsed) -> dict:
    last = stage_metrics[-1]["metrics"]
    tot = [t["total_ms"] for t in traces]
    dom = max(stage_metrics, key=lambda s: s["p50_ms"])
    ann = next(s for s in stage_metrics if "ANN" in s["stage"])["metrics"]["candidate_recall@50"]
    return dict(flow=flow_id, name=FLOWS[flow_id]["name"], n_queries=len(qs), candidate_recall_at_50=ann, **{k: last[k] for k in
                ("recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10", "attribute_accuracy")},
                latency_p50_ms=_r(_p(tot, 50), 1), latency_p95_ms=_r(_p(tot, 95), 1), dominant_stage=dom["stage"], elapsed_s=round(elapsed, 1))


# ----------------------------------------------------------------------------------------------- example rendering
def _font(sz):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default(size=sz)


def render_example(path: Path, header: str, sub: str, query_img: Image.Image | None, query_text: str | None,
                   results: list[dict], target: set[str]) -> None:
    T, H = 200, 74
    W = T * 6
    canvas = Image.new("RGB", (W, H + T + 60), "white")
    d = ImageDraw.Draw(canvas)
    d.text((8, 6), header, fill="#1c2b4a", font=_font(17)); d.text((8, 32), sub, fill="#556", font=_font(13))
    if query_img is not None:
        canvas.paste(query_img.resize((T - 8, T - 8)), (4, H + 4))
    else:
        d.rectangle((4, H + 4, T - 4, H + T - 4), fill="#eef3fb")
        words, line, y = (query_text or "").split(), "", H + 20
        for w in words:
            if d.textlength(line + " " + w, font=_font(14)) > T - 24:
                d.text((12, y), line, fill="#1c2b4a", font=_font(14)); y += 20; line = w
            else:
                line = (line + " " + w).strip()
        d.text((12, y), line, fill="#1c2b4a", font=_font(14))
    d.text((6, H + T + 2), "QUERY", fill="#3b6fb6", font=_font(12))
    for i, r in enumerate(results[:5], 1):
        x = i * T
        im = Image.open(S.data_dir / r["image_path"]).convert("RGB").resize((T - 8, T - 8)) if "image_path" in r else Image.new("RGB", (T - 8, T - 8), "#ddd")
        canvas.paste(im, (x + 4, H + 4))
        hit = r["sku_id"] in target
        if hit:
            d.rectangle((x + 2, H + 2, x + T - 2, H + T - 2), outline="#2a9d6f", width=5)
        d.text((x + 6, H + T + 2), f"#{i} {r['title'][:27]}", fill="#1c2b4a", font=_font(12))
        d.text((x + 6, H + T + 18), f"${r['price']:.0f}  score {r['score']:.3f}" + ("  TARGET" if hit else ""), fill="#2a9d6f" if hit else "#556", font=_font(12))
        d.text((x + 6, H + T + 34), r["sku_id"], fill="#889", font=_font(11))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=86)


def _with_paths(engine, t: dict) -> dict:
    """add image_path to the compact results (for rendering)."""
    m = engine.store.meta.set_index("sku_id")
    for r in t["results"]:
        r["image_path"] = m.loc[r["sku_id"], "image_path"]
    return t


def _pick_examples(traces: list[dict], n: int = 2) -> list[int]:
    hits = [i for i, t in enumerate(traces) if t["rank_final"] == 1]
    miss = [i for i, t in enumerate(traces) if t["rank_final"] != 1]
    pick = ([hits[0]] if hits else []) + ([miss[0]] if miss else [])
    for i in range(len(traces)):
        if len(pick) >= n:
            break
        if i not in pick:
            pick.append(i)
    return pick[:max(n, 2)]


def _example_record(engine, flow_id: str, idx: int, q: dict, t: dict, k: int) -> dict:
    fl = FLOWS[flow_id]
    t = _with_paths(engine, t)
    fn = Path(S.output_dir / "flows" / f"{flow_id}_ex{k}.jpg")
    qi = Image.open(S.data_dir / q["image_path"]).convert("RGB") if q.get("image_path") else None
    verdict = ("target @1" if t["rank_final"] == 1 else f"target @{t['rank_final']}" if t["rank_final"] else "target NOT in top-10")
    quoted = f"  |  \"{q['modifier']}\"" if q.get("modifier") else ""
    sub = f"{q['qid']} | {verdict} | {t['total_ms']:.0f} ms{quoted}" + (f" | ref {q['ref_sku']}" if q.get("ref_sku") else "")
    render_example(fn, fl["name"], sub, qi, q.get("text") if qi is None else None, t["results"], set(q["relevant"]))
    verdict = ("✔ " if t["rank_final"] == 1 else "") + verdict
    return dict(example=k, qid=q["qid"], query=dict(text=q.get("text"), modifier=q.get("modifier"), image_path=q.get("image_path"), ref_sku=q.get("ref_sku"),
                                                      relevant=q["relevant"], expected=q["expected"]),
                verdict=verdict, rank_final=t["rank_final"], total_ms=t["total_ms"], stages=t["stages"], top5=[{k2: v for k2, v in r.items() if k2 != "image_path"} for r in t["results"]],
                image=f"outputs/flows/{fn.name}")


# ----------------------------------------------------------------------------------------------- cold start
def run_coldstart(engine, n: int = 20, seed: int = 7) -> dict:
    from src.data.synthetic_catalog import _augment
    from src.engine import SearchEngine
    rng = random.Random(seed)
    meta = engine.store.meta
    base = meta[~meta.sku_id.str.startswith(("NEW-", "COLD-"))]
    pick = rng.sample(list(base.index), n)
    keep = [i for i in range(len(meta)) if i not in set(pick)]
    tmp = VectorStore("siglip_cold", engine.store.dim)
    tmp.build(engine.store.vecs[keep], meta.iloc[keep])
    eng = SearchEngine(engine.siglip, tmp, combiner=None, reasoner=engine.reasoner)
    recs, written = [], []
    tdir = S.cache_dir / "coldstart_idx"; tdir.mkdir(parents=True, exist_ok=True)
    for i in pick:
        r = meta.iloc[i].to_dict()
        img = Image.open(S.data_dir / r["image_path"]).convert("RGB")
        md = {k: v for k, v in r.items() if k not in ("image_path", "sku_id")}
        md["sku_id"] = "COLD-" + r["sku_id"]; md["title"] = "[cold] " + r["title"]; md["in_stock"] = True  # new inventory enters in stock
        n0 = tmp.ntotal
        t0 = time.perf_counter(); z = engine.siglip.encode_images([img])[0]; t_enc = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter(); eng.upsert(img, md, save=False); t_all = (time.perf_counter() - t0) * 1000
        written.append(S.data_dir / "images" / f"{md['sku_id']}.png")
        t0 = time.perf_counter(); tmp.save(tdir); t_save = (time.perf_counter() - t0) * 1000
        q = _augment(img, rng)
        res = eng.search_image(q, None, 10)
        ids = [x["sku_id"] for x in res["results"]]
        rk = _rank(ids, {md["sku_id"]})
        # the original catalog row of the same SKU is absent from the temp index, so a hit means the NEW row won
        recs.append(dict(orig=r["sku_id"], new=md["sku_id"], rank=rk, enc=t_enc, upsert=t_all, save=t_save, search=res["latency_ms"]["total"],
                         index_before=n0, index_after=tmp.ntotal, top=_top(res["results"], 5), title=r["title"], query_img=q, result_rows=res["results"]))
    ranks = [r["rank"] for r in recs]
    stages = [dict(stage=COLD_STAGES[0], p50_ms=_r(_p([r["enc"] for r in recs], 50), 2), p95_ms=_r(_p([r["enc"] for r in recs], 95), 2), metrics={"embedding_dim": int(engine.store.dim)}),
              dict(stage=COLD_STAGES[1], p50_ms=_r(_p([r["upsert"] - r["enc"] for r in recs], 50), 2), p95_ms=_r(_p([r["upsert"] - r["enc"] for r in recs], 95), 2),
                   metrics={"index_growth_per_upsert": 1, "index_size_before→after": f"{recs[0]['index_before']}→{recs[-1]['index_after']}"}),
              dict(stage=COLD_STAGES[2], p50_ms=_r(_p([r["save"] for r in recs], 50), 2), p95_ms=_r(_p([r["save"] for r in recs], 95), 2), metrics={"persisted_files": 3}),
              dict(stage=COLD_STAGES[3], p50_ms=_r(_p([r["search"] for r in recs], 50), 2), p95_ms=_r(_p([r["search"] for r in recs], 95), 2),
                   metrics={"recall@1": _r(np.mean([r == 1 for r in ranks])), "recall@5": _r(np.mean([bool(r) and r <= 5 for r in ranks])),
                            "recall@10": _r(np.mean([bool(r) for r in ranks])), "mrr@10": _r(np.mean([1 / r if r else 0 for r in ranks]))})]
    # examples
    order = _pick_examples([dict(rank_final=r["rank"]) for r in recs])
    exs = []
    for k, ix in enumerate(order[:2], 1):
        r = recs[ix]
        fn = S.output_dir / "flows" / f"G_ex{k}.jpg"
        res = [dict(sku_id=x["sku_id"], title=x["title"], price=x["price"], score=x["score"], image_path=x["image_path"]) for x in r["result_rows"][:5]]
        render_example(fn, FLOWS["G"]["name"], f"{r['orig']} re-added as {r['new']} | rank {r['rank']} | upsert {r['upsert']:.0f} ms", r["query_img"], None, res, {r["new"]})
        exs.append(dict(example=k, qid=r["orig"], query=dict(note="noisy crop of the just-onboarded product", relevant=[r["new"]]),
                        verdict="✔ new SKU top-1" if r["rank"] == 1 else f"rank {r['rank']}", rank_final=r["rank"], total_ms=round(r["enc"] + r["upsert"] + r["search"], 1),
                        stages=[dict(name=COLD_STAGES[0], ms=round(r["enc"], 1), info=dict(sku=r["new"])),
                                dict(name=COLD_STAGES[1], ms=round(r["upsert"] - r["enc"], 1), info=dict(index_size=f"{r['index_before']}→{r['index_after']}")),
                                dict(name=COLD_STAGES[2], ms=round(r["save"], 1), info=dict(files="faiss + vectors + meta + id_map")),
                                dict(name=COLD_STAGES[3], ms=round(r["search"], 1), info=dict(target_rank=r["rank"], top1=r["top"][0]["sku_id"]))],
                        top5=r["top"], image=f"outputs/flows/{fn.name}"))
    ov = dict(flow="G", name=FLOWS["G"]["name"], n_queries=len(recs), candidate_recall_at_50=_r(np.mean([bool(r) for r in ranks])),  # for G: found within top-10
              **{k: stages[3]["metrics"][k] for k in ("recall@1", "recall@5", "recall@10", "mrr@10")}, **{"ndcg@10": None}, attribute_accuracy=None,
              latency_p50_ms=_r(_p([r["enc"] + r["upsert"] + r["search"] for r in recs], 50), 1), latency_p95_ms=_r(_p([r["enc"] + r["upsert"] + r["search"] for r in recs], 95), 1),
              dominant_stage=max(stages, key=lambda s: s["p50_ms"])["stage"], elapsed_s=0)
    for p in written:   # cleanup AFTER the example strips were rendered (they show the COLD- rows)
        p.unlink(missing_ok=True)
    import shutil
    shutil.rmtree(tdir, ignore_errors=True)
    return dict(stage_metrics=stages, overall=ov, examples=exs)


# ----------------------------------------------------------------------------------------------- driver
def run_all_flows(engine, queries: list[dict], skip: set[str] | None = None, progress=None) -> dict:
    skip = skip or set()
    meta = engine.store.meta.set_index("sku_id")
    vlm = engine.reasoner.probe(force=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    by = {t: [q for q in queries if q["type"] == t] for t in ("image", "text", "composed")}
    # warm-up
    w = Image.open(S.data_dir / by["image"][0]["image_path"]).convert("RGB")
    engine.search_image(w); engine.search_text("a sofa"); engine.search_composed(w, "in navy blue", "vector_arithmetic")
    report = dict(flows=[], overall=[], system={})
    t_all = time.time()
    for fid, fl in FLOWS.items():
        if fid in skip:
            continue
        if progress:
            progress(f"flow {fid}")
        log.info("=== flow %s", fid)
        if fid == "G":
            r = run_coldstart(engine)
            report["flows"].append(dict(id=fid, name=fl["name"], description=fl["desc"], diagram=fl["diagram"], n_queries=r["overall"]["n_queries"],
                                        stage_metrics=r["stage_metrics"], examples=r["examples"]))
            report["overall"].append(r["overall"]); continue
        if fid == "C" and not vlm["reachable"]:
            log.warning("flow C skipped: VLM unreachable")
            report["flows"].append(dict(id=fid, name=fl["name"], description=fl["desc"], diagram=fl["diagram"], skipped="local VLM unreachable"))
            continue
        qs = by[fl["kind"]]
        if fl["kind"] in ("image", "text"):   # hard rule = in stock: score against in-stock ground truth only
            q2 = []
            for q in qs:
                rel = [s for s in q["relevant"] if bool(meta.loc[s, "in_stock"])]
                if rel:
                    q2.append({**q, "relevant": rel})
            qs = q2
        t0, traces = time.time(), []
        for q in qs:
            traces.append(trace(engine, fid, q))
        el = time.time() - t0
        sm = _stage_metrics(fid, traces, qs)
        ov = _overall(fid, traces, qs, sm, el)
        exs = [_example_record(engine, fid, i, qs[i], traces[i], k) for k, i in enumerate(_pick_examples(traces), 1)]
        report["flows"].append(dict(id=fid, name=fl["name"], description=fl["desc"], diagram=fl["diagram"], n_queries=len(qs), stage_metrics=sm, examples=exs))
        report["overall"].append(ov)
        log.info("flow %s: n=%d R@1=%.3f R@10=%.3f p50=%.0fms (%.0fs)", fid, len(qs), ov["recall@1"], ov["recall@10"], ov["latency_p50_ms"], el)
    s = get_settings()
    report["system"] = dict(gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, amp_dtype=str(s.amp_dtype),
                            peak_vram_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
                            faiss_backend=engine.store.backend, catalog_size=int(engine.store.ntotal), vlm_status=vlm,
                            total_runtime_s=round(time.time() - t_all, 1), note="Synthetic catalog - numbers describe synthetic data only.")
    return report


def save_report(rep: dict) -> Path:
    S.metrics_dir.mkdir(parents=True, exist_ok=True)
    p = S.metrics_dir / "flows_report.json"
    p.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return p


def load_report() -> dict | None:
    p = S.metrics_dir / "flows_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# ----------------------------------------------------------------------------------------------- README block
def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def render_markdown(rep: dict) -> str:
    L: list[str] = []
    sy = rep["system"]
    L += ["### Overall scorecard", "",
          f"GPU **{sy['gpu']}** · {sy['amp_dtype']} · FAISS `{sy['faiss_backend']}` · {sy['catalog_size']} SKUs · peak VRAM (this process) {sy['peak_vram_gb']} GB · "
          f"local VLM reachable during run: **{sy['vlm_status']['reachable']}** · all flows ran in {sy['total_runtime_s']} s.", "",
          "| Flow | n | ANN cand. R@50 | R@1 | R@5 | R@10 | MRR@10 | NDCG@10 | Attr.acc | p50 ms | p95 ms | slowest stage |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in rep["overall"]:
        L.append(f"| {o['name']} | {o['n_queries']} | {_fmt(o['candidate_recall_at_50'])} | {_fmt(o['recall@1'])} | {_fmt(o['recall@5'])} | {_fmt(o['recall@10'])} | "
                 f"{_fmt(o['mrr@10'])} | {_fmt(o['ndcg@10'])} | {_fmt(o['attribute_accuracy'])} | {o['latency_p50_ms']:.0f} | {o['latency_p95_ms']:.0f} | {o['dominant_stage']} |")
    for f in rep["flows"]:
        L += ["", f"### {f['name']}", "", f["description"], ""]
        if f.get("skipped"):
            L += [f"_Skipped: {f['skipped']}._"]; continue
        L += ["```mermaid", f["diagram"]["mermaid"], "```", "", f"**Metrics at every stage** (n = {f['n_queries']})", "", "| Stage | p50 ms | p95 ms | Metrics |", "|---|---|---|---|"]
        for s in f["stage_metrics"]:
            L.append(f"| {s['stage']} | {s['p50_ms']} | {s['p95_ms']} | " + "<br/>".join(f"`{k}` = {_fmt(v)}" for k, v in s["metrics"].items()) + " |")
        for e in f["examples"]:
            q = e["query"]
            qd = q.get("modifier") or q.get("text") or q.get("note") or "noisy crop of a catalog image"
            L += ["", f"**Example {e['example']}** — `{e['qid']}` · query: “{qd}”" + (f" (reference `{q['ref_sku']}`)" if q.get("ref_sku") else "") + f" · **{e['verdict']}**", "",
                  f"![{f['id']} example {e['example']}]({e['image']})", "", "| Stage | ms | Output |", "|---|---|---|"]
            for s in e["stages"]:
                info = "; ".join(f"{k}={_fmt(v) if not isinstance(v, (dict, list)) else json.dumps(v, default=str)}" for k, v in s["info"].items() if v not in (None, "", []))
                L.append(f"| {s['name']} | {s['ms']:.1f} | {info} |")
    L += ["", "![flows overview](outputs/plots/flows_overview.png)", ""]
    return "\n".join(L)


def update_readme(rep: dict) -> None:
    p = ROOT / "README.md"
    txt = p.read_text(encoding="utf-8")
    block = "<!-- FLOWS:START -->\n" + render_markdown(rep) + "\n<!-- FLOWS:END -->"
    if "<!-- FLOWS:START -->" in txt:
        a, b = txt.index("<!-- FLOWS:START -->"), txt.index("<!-- FLOWS:END -->") + len("<!-- FLOWS:END -->")
        txt = txt[:a] + block + txt[b:]
    else:
        txt = txt.replace("## Notes / limitations", "## End-to-end flows\n\n" + block + "\n\n## Notes / limitations")
    p.write_text(txt, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--readme", action="store_true")
    ap.add_argument("--skip", default="", help="comma list of flow ids to skip")
    a = ap.parse_args()
    from src.engine import SearchEngine
    from src.evaluation.visualizer import plot_flows
    eng = SearchEngine.load(with_openclip=False)
    queries = json.loads((S.data_dir / "queries.json").read_text())
    rep = run_all_flows(eng, queries, {x for x in a.skip.split(",") if x})
    save_report(rep); plot_flows(rep)
    if a.readme:
        update_readme(rep)
    log.info("flows report written")


if __name__ == "__main__":
    main()
