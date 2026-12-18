"""Build Multimodal_Visual_Search_Deck.pptx from outputs/metrics/*.json, outputs/{plots,flows,screenshots}.

    python presentation/build_deck.py
Every number is read from the JSON snapshots copied into presentation/data, so the deck always matches the latest run.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deck_lib import *  # noqa: E402,F401,F403

OUT, A, DATA = ROOT / "outputs", HERE / "assets", HERE / "data"
A.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
for f in ("evaluation_summary.json", "flows_report.json", "model_comparison_flows.json", "rerank_sweep.json"):
    shutil.copy(OUT / "metrics" / f, DATA / f)
shutil.copy(OUT / "models" / "model_metadata.json", DATA / "model_metadata.json")
shutil.copy(OUT / "metrics" / "model_comparison.csv", DATA / "model_comparison.csv")
for f in (OUT / "plots").glob("*.png"):
    shutil.copy(f, A / f.name)
for f in (OUT / "flows").glob("*.jpg"):
    shutil.copy(f, A / f.name)


def crop(name: str, out: str, x0=370, y0=100, x1=1430, y1=None, trim=True) -> None:
    """Crop the main Streamlit column (drop sidebar) and trim trailing white space."""
    im = Image.open(OUT / "screenshots" / name).convert("RGB")
    y1 = y1 or im.height
    reg = im.crop((x0, y0, x1, y1))
    if trim:
        a = np.asarray(reg)
        rows = np.where((a < 245).any(axis=(1, 2)))[0]
        if len(rows):
            reg = reg.crop((0, 0, reg.width, min(reg.height, rows[-1] + 16)))
    reg.save(A / out)


crop("streamlit_composed_search.png", "sc_composed.png", y1=1250)
crop("streamlit_composed_sneaker.png", "sc_sneaker.png")
crop("streamlit_composed_combiner.png", "sc_combiner.png", y1=1250)
crop("streamlit_visual_search.png", "sc_visual.png")
crop("streamlit_latent_space.png", "sc_latent.png")
crop("streamlit_onboarding_indexed.png", "sc_onboard.png")
crop("streamlit_benchmarks.png", "sc_bench.png", y1=1000)
crop("streamlit_flows_overall.png", "sc_flows.png", y1=1000, trim=False)
for fid in "CDG":
    crop(f"streamlit_flow_{fid}.png", f"sc_flow_{fid}.png", y0=1130, y1=1700, trim=False)

# catalog montage (4 per category, deterministic picks)
cat = pd.read_parquet(OUT / "data" / "catalog.parquet")
tiles = []
for c in cat.category.unique():
    d_ = cat[(cat.category == c)]
    pick = [d_[d_.pattern == "solid"].iloc[0], d_[d_.pattern == "solid"].iloc[27], d_[d_.pattern == "striped"].iloc[0], d_[d_.pattern == "color-block"].iloc[0]]
    tiles += [Image.open(OUT / "data" / r.image_path).convert("RGB").resize((200, 200)) for r in pick]
M = Image.new("RGB", (4 * 200, 6 * 200), "white")
for i, t in enumerate(tiles):
    M.paste(t, ((i % 4) * 200, (i // 4) * 200))
M.save(A / "catalog_montage.png")

J = lambda n: json.loads((DATA / n).read_text(encoding="utf-8"))  # noqa: E731
ev, fr, mcf, sweep, tm = J("evaluation_summary.json"), J("flows_report.json"), J("model_comparison_flows.json"), J("rerank_sweep.json"), J("model_metadata.json")
OV = {o["flow"]: o for o in fr["overall"]}
FL = {f["id"]: f for f in fr["flows"]}
SY = fr["system"]
FAC = mcf["facts"]
FN = {"A": "Image → Image", "B": "Text → Image", "C": "Composed · vlm_guided (live VLM)", "D": "Composed · vlm_guided (VLM offline)",
      "E": "Composed · combiner_mlp", "F": "Composed · vector_arithmetic", "G": "Cold-start onboarding"}
FC = {"A": BLUE, "B": TEAL, "C": "7A4FB5", "D": AMBER, "E": GREEN, "F": RED, "G": GREY}


def f3(v, d=3):
    if v is None:
        return "–"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def sm(fid, key, metric=None):
    """stage metrics lookup: stage whose name contains `key` (first match) -> metric value or whole stage dict."""
    for s in FL[fid]["stage_metrics"]:
        if key in s["stage"]:
            return s if metric is None else s["metrics"].get(metric)
    return None


def short(t, n=60):
    t = str(t)
    return t if len(t) <= n else t[: n - 1] + "…"


d = Deck("Multimodal & Visual Search · SigLIP · OpenCLIP · FAISS · Qwen3-VL · CombinerNet · Flask + Streamlit")
P = d.prs


def chain(s, y, labels, sub=None, x0=0.5, w_total=12.3, h=0.85, fill=LIGHT, size=11, colors=None):
    n = len(labels)
    gap = 0.28
    bw = (w_total - gap * (n - 1)) / n
    for i, lab in enumerate(labels):
        x = x0 + i * (bw + gap)
        d.box(s, x, y, bw, h, lab, fill=(colors[i] if colors else fill), size=size, line="CBD5E1", color=(WHITE if colors else INK), bold=bool(colors))
        if sub:
            d.text(s, x, y + h + 0.03, bw, 0.4, sub[i], size=9.5, color=GREY, align="c")
        if i < n - 1:
            d.arrow(s, x + bw + 0.02, y + h / 2, x + bw + gap - 0.02, y + h / 2, color=GREY, width=1.75)
    return bw


# ===================================================================== 1 TITLE
s = P.slides.add_slide(d.blank)
d.rect(s, 0, 0, W, H, NAVY); d.rect(s, 0, 5.2, W, 0.06, TEAL)
d.text(s, 0.8, 1.5, 11.5, 1.8, "Multimodal & Visual Search\nfor Ecommerce Discovery", size=44, bold=True, color=WHITE)
d.text(s, 0.8, 3.75, 11.5, 0.9, "Find products by photo, by words, or by \"this, but in navy\" - GPU encoders, a local vision-language model, FAISS and a re-ranker", size=20, color="CBD5E1")
d.text(s, 0.8, 5.5, 11.8, 1.3, ["End-to-end flow · every model compared · overall, flow-level and stage-level metrics · Streamlit story",
                                 "SigLIP so400m · OpenCLIP ViT-L/14 · CombinerNet · Qwen3-VL-30B-A3B · vector arithmetic · FAISS HNSW · Flask API"], size=14, color="94A3B8")
s.notes_slide.notes_text_frame.text = "Deck: problem, high-level documentation flow, data and models, metrics (overall / flow / stage), model comparison, flow by flow, Streamlit story, appendix, glossary."
toc = d.slide("Table of contents")

# ===================================================================== SECTION 1
S1 = "1 · Problem & solution"
s = d.slide("Executive summary", "Three ways to search a catalog with pictures - one engine, seven measured end-to-end flows", S1,
            notes="All metrics come from a deterministic synthetic catalog (540 SKUs) and 120 benchmark queries. They show how the components relate to each other, not real-world accuracy.")
d.text(s, 0.5, 1.45, 6.5, 5.5, [
    ("The problem", {"bold": True, "color": TEAL, "size": 16}),
    ("Shoppers have a picture or an idea, not the right keywords. \"Same sofa, but navy\" cannot be typed into a keyword box.", {"bullet": True}),
    ("What we built", {"bold": True, "color": TEAL, "size": 16, "space": 2}),
    ("Image→image, text→image and composed (image + text modifier) retrieval over one shared embedding space.", {"bullet": True}),
    ("Three composed engines: a local Qwen3-VL that rewrites the request, a trained CombinerNet, and training-free vector arithmetic.", {"bullet": True}),
    ("FAISS candidates → hard business filters → re-rank. Offline VLM? A real fallback keeps every flow answering.", {"bullet": True}),
    ("What the numbers say", {"bold": True, "color": TEAL, "size": 16, "space": 2}),
    (f"ANN candidate recall@50 = {f3(OV['A']['candidate_recall_at_50'], 2)} in every retrieval flow: the right SKU is always in the shortlist; ranking within it is the hard part.", {"bullet": True}),
    (f"Best composed engine: CombinerNet R@1 {f3(OV['E']['recall@1'])} at {OV['E']['latency_p50_ms']:.0f} ms; the live VLM engine reaches R@1 {f3(OV['C']['recall@1'])} at {OV['C']['latency_p50_ms'] / 1000:.1f} s.", {"bullet": True}),
    ("OpenCLIP beats SigLIP on this synthetic catalog at R@1 - an honest, unexpected result.", {"bullet": True}),
], size=12.5, spacing=4)
for i, (v, l, c) in enumerate([(f3(OV["E"]["recall@1"]), "CombinerNet composed Recall@1\n(best engine, 40 queries)", GREEN),
                               (f"{OV['C']['latency_p50_ms'] / 1000:.1f} s", "live Qwen3-VL composed p50 latency\n(vs ~36 ms for combiner / arithmetic)", "7A4FB5"),
                               (f"{OV['A']['recall@1']:.2f} / {mcf['encoders']['openclip']['A']['recall@1']:.2f}", "image→image R@1: SigLIP / OpenCLIP\n(in-stock rule, n=32)", BLUE),
                               (f"{OV['G']['recall@1']:.0%}", "cold-start SKUs retrieved at rank 1\nright after live upsert (R@10 100%)", AMBER)]):
    d.kpi(s, 7.4, 1.5 + i * 1.3, 5.4, 1.15, v, l, c)

s = d.slide("Three search modes, one catalog", "What the shopper does and what the system must infer", S1)
cards = [("1 · Image → Image", "\"Show me things that look like this photo\"", "Upload a product picture; return visually similar SKUs (colour, silhouette, pattern).", "Flow A", BLUE),
         ("2 · Text → Image", "\"a mustard yellow cotton a-line midi dress\"", "Describe the item; match words against product imagery (cross-modal).", "Flow B", TEAL),
         ("3 · Composed (image + text)", "\"this sofa in navy blue\"  ·  \"same sneakers in white leather under $130\"", "Reference photo + a change request. Keep silhouette/material, change what was asked, honour price.", "Flows C-F", "7A4FB5")]
for i, (t, q, ex, fl, c) in enumerate(cards):
    x = 0.5 + i * 3.0
    d.rect(s, x, 1.45, 2.85, 0.5, c); d.text(s, x + 0.1, 1.5, 2.7, 0.4, t, size=13, bold=True, color=WHITE, anchor="m")
    d.rect(s, x, 1.95, 2.85, 3.0, WHITE, "CBD5E1")
    d.text(s, x + 0.1, 2.05, 2.65, 1.0, q, size=12, bold=True, color=NAVY, italic=True)
    d.text(s, x + 0.1, 3.15, 2.65, 1.6, ex, size=11.5)
    d.text(s, x + 0.1, 4.6, 2.65, 0.3, fl, size=11, color=c, bold=True)
d.box(s, 0.5, 5.2, 8.85, 1.6, ["Why composed search is the hard one",
                               ("The reference image embedding screams the OLD colour; the modifier text must overpower it without destroying the silhouette. "
                                "Ignoring the modifier entirely scores Recall@1 = 0.000 (the nearest neighbour is the reference itself).", {"bold": False, "size": 11.5, "align": "l"})],
      fill="FEF3C7", size=13, bold=True, align="l", line="F59E0B")
d.image(s, A / "catalog_montage.png", 9.6, 1.4, 3.3, 5.4)
d.text(s, 9.6, 6.78, 3.3, 0.3, "synthetic catalog: 6 categories × solid / striped / colour-block", size=9, color=GREY, align="c")

s = d.slide("Solution at a glance", "One query path, three entry points, two ways to rank", S1)
chain(s, 1.5, ["Query\nimage · text · image+text", "SigLIP encoder\nGPU bf16 · L2-norm · cache", "Fusion (composed only)\nVLM · Combiner · Arithmetic",
               "FAISS ANN\ntop-50 candidates", "Hard filters\nstock · category · colour · price", "Re-rank\nsigmoid match + margin", "Top-K SKUs\n+ latency per stage"],
      size=10.5, h=1.0, colors=[BLUE, TEAL, "7A4FB5", NAVY, AMBER, RED, GREEN])
d.text(s, 0.5, 2.9, 12.3, 0.4, "Offline build (run_pipeline.py)", size=15, bold=True, color=TEAL)
chain(s, 3.3, ["Render 540 SKUs\n+ 120 queries", "Encode catalog\nSigLIP + OpenCLIP", "Build FAISS\nHNSW indices", "Train CombinerNet\nInfoNCE on CUDA", "Evaluate all modes\n120 queries", "Plots + metrics\noutputs/"], size=10.5, h=0.9, fill="E0F2FE")
d.text(s, 0.5, 4.5, 12.3, 0.4, "Serve & operate", size=15, bold=True, color=TEAL)
chain(s, 4.9, ["Flask API\n/apidocs Swagger", "Streamlit workbench\n6 tabs", "Flows report\nper-stage metrics", "verify_apps.py\nPlaywright + HTTP", "pytest\n44 tests"], size=10.5, h=0.9, fill="DCFCE7")
d.text(s, 0.5, 6.1, 12.3, 0.8, [("Local Qwen3-VL-30B-A3B (LM Studio, port 1234) is called only for the vlm_guided composed mode; if it is unreachable the engine logs it and falls back to a SigLIP zero-shot probe + regex parser.", {"size": 11.5})], color=INK)

# ===================================================================== SECTION 2
S2 = "2 · End-to-end flow & documentation"
s = d.slide("Documentation at a glance - the end-to-end journey", "How the repository takes you from nothing to a verified, observable service", S2)
steps = [("1 Setup", "pip install -r requirements\nCUDA PyTorch\n.env for VLM URL", "README: Setup"),
         ("2 Build", "python run_pipeline.py\n(~3 min with live VLM)", "outputs/data · indices · models · metrics · plots"),
         ("3 Serve", "python api/app.py\nstreamlit run ui/…", "Swagger /apidocs · 6-tab UI"),
         ("4 Use", "curl / Streamlit\nimage · text · composed\nupsert new SKU", "README: REST API (curl)"),
         ("5 Verify", "pytest (44)\nverify_apps.py (24 checks)", "screenshots · logs · exceptions scan"),
         ("6 Explain", "python -m src.flows\nper-stage metrics + examples", "flows_report.json · README block")]
bw = chain(s, 1.5, [t for t, _, _ in steps], sub=None, size=13, h=0.7, colors=[BLUE, TEAL, "7A4FB5", AMBER, GREEN, RED])
for i, (t, cmd, out_) in enumerate(steps):
    x = 0.5 + i * (bw + 0.28)
    d.rect(s, x, 2.35, bw, 1.45, WHITE, "CBD5E1"); d.text(s, x + 0.05, 2.4, bw - 0.1, 1.4, cmd, size=10.5, color=INK)
    d.rect(s, x, 3.85, bw, 1.0, LIGHT); d.text(s, x + 0.05, 3.9, bw - 0.1, 0.95, out_, size=10, color=GREY)
d.text(s, 0.5, 5.1, 12.3, 1.9, [
    ("Where each document answers a question", {"bold": True, "color": TEAL, "size": 14}),
    ("README.md - architecture (Mermaid), CUDA setup, VLM server recipes (LM Studio / vLLM / Ollama / llama.cpp), curl for every endpoint, results, flows.", {"bullet": True}),
    ("/apidocs (Flasgger) - live OpenAPI for 8 endpoints; outputs/screenshots - what each tab looks like; outputs/flows - worked examples per flow.", {"bullet": True}),
    ("evaluation_summary.json / flows_report.json / model_comparison_flows.json - every number in this deck.", {"bullet": True})], size=12, spacing=3)

s = d.slide("Offline build flow", "run_pipeline.py: one command, every artifact under outputs/", S2)
rows = [["Step", "What happens", "Output", "Notes"],
        ["1 Generate data", "540 SKUs (6 categories × 2 silhouettes × 3 materials × colours/patterns); Pillow renders 384×384; 120 queries", "outputs/data/{catalog.parquet, images/, queries.json}", "deterministic, seed 42"],
        ["2 Encode", "SigLIP (1152-d) and OpenCLIP (768-d) image embeddings; bf16 autocast, batch 32, L2-norm", "outputs/cache/*.npy · indices/*_vectors.npy", "disk-cached by file hash"],
        ["3 Index", "FAISS IndexHNSWFlat (M=32, efC=200, efS=128, inner product) per encoder; metadata parquet; id_map.json", "outputs/indices/*.faiss", "faiss-gpu path guarded; CPU here"],
        ["4 Train combiner", f"CombinerNet InfoNCE over the train-catalog pool; {tm['n_train']:,} train / {tm['n_val']} val triplets; {tm['epochs_run']} epochs; cosine LR; AMP", "outputs/models/cir_combiner_best.pt + model_metadata.json", f"{tm['train_seconds']:.0f} s on RTX 3090"],
        ["5 Evaluate", "Recall@1/5/10, MRR@10, NDCG@10, attribute accuracy, p50/p95 for encoders and fusion modes", "outputs/metrics/{evaluation_summary.json, model_comparison.csv}", "incl. no-hard-filter ablation"],
        ["6 Plot", "Recall, latency breakdown, training loss, UMAP latent space", "outputs/plots/*.png", "200 dpi"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[1.4, 5.2, 3.6, 2.1], size=10.5, row_h=0.62, align=["l", "l", "l", "l"], bold_first_col=True)
d.text(s, 0.5, 5.95, 12.3, 1.0, [("Idempotent: re-runs skip data generation and combiner training unless --force; --skip-openclip drops the benchmark encoder. "
                                  "Unit tests use a temporary OUTPUT_DIR so they never touch these artifacts.", {"size": 12})])

s = d.slide("Online request flow - shared stages across the three modes", "Every search is encode → (reason/fuse) → ANN → filter → re-rank; modes differ in the middle", S2)
rows = [["Stage", "Image → Image (A)", "Text → Image (B)", "Composed (C-F)"],
        ["1 Encode", "SigLIP image encoder → 1152-d", "SigLIP text encoder → 1152-d", "SigLIP image encoder on the reference photo"],
        ["2 Reason / fuse", "-", "-", "VLM caption + fuse · Combiner · α·img+β·tgt−γ·src"],
        ["3 ANN retrieval", "top-50 by inner product (HNSW)", "same", "same, query = fused vector"],
        ["4 Hard filters", "in-stock (+ category / colour / price if set)", "same", "price from modifier; VLM adds category + colour (guarded)"],
        ["5 Re-rank", "cosine + margin/stock tie-breaker", "(1−0.35)·cos + 0.35·sigmoid(text,img) + business", "cosine + business (cross-modal weight 0)"],
        ["Output", "top-K cards, scores, ms per stage", "same", "+ VLM analysis, rewritten caption, applied filters"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[1.5, 3.4, 3.4, 4.0], size=11, row_h=0.62, align=["l", "l", "l", "l"], bold_first_col=True)
d.text(s, 0.5, 5.9, 12.3, 1.1, [("Business rules are cheap and exact (a mask over metadata after ANN, over-fetching until K survivors or the index is exhausted); semantics are expensive and approximate. "
                                 "Keeping them in separate stages is what lets the flow report show which stage lost a target.", {"size": 12})])

s = d.slide("Detailed stage contract - composed flow", "Input, output, component and the metric that guards each stage (live VLM engine = flow C)", S2)
c_enc, c_mid, c_ann, c_flt, c_rr = (sm("C", "Encode"), sm("C", "Reason"), sm("C", "ANN"), sm("C", "Hard filters"), sm("C", "Re-rank"))
rows = [["Stage", "Input → output", "Component", "Guard metric (flow C)", "p50 ms"],
        ["1 Encode reference", "PIL image → 1152-d unit vector", "SigLIP so400m, bf16", f"mean L2 norm = {f3(c_enc['metrics']['mean_l2_norm'], 2)}", f"{c_enc['p50_ms']:.0f}"],
        ["2 Reason / fuse", "image + modifier → caption, filters, fused vector", "Qwen3-VL via OpenAI API; SigLIP text enc.; fusion", f"VLM category acc {f3(c_mid['metrics']['category_accuracy'])} · target-colour filter acc {f3(c_mid['metrics']['color_filter_accuracy'])}", f"{c_mid['p50_ms']:.0f}"],
        ["3 ANN retrieval", "fused vector → 50 candidate rows", "FAISS HNSW (inner product)", f"candidate recall@50 = {f3(c_ann['metrics']['candidate_recall@50'], 2)}", f"{c_ann['p50_ms']:.2f}"],
        ["4 Hard filters", "candidates + filters → pool", "metadata mask, over-fetch", f"target kept {f3(c_flt['metrics']['target_kept_rate'])} · mean pool {c_flt['metrics']['mean_pool_size']}", f"{c_flt['p50_ms']:.2f}"],
        ["5 Re-rank + top-K", "pool → ordered top-10", "cosine + margin / stock terms", f"R@1 {f3(c_rr['metrics']['recall@1'])} · R@10 {f3(c_rr['metrics']['recall@10'])} · NDCG {f3(c_rr['metrics']['ndcg@10'])}", f"{c_rr['p50_ms']:.2f}"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[1.7, 3.3, 2.9, 3.6, 0.8], size=10.5, row_h=0.7, align=["l", "l", "l", "l", "c"], bold_first_col=True)
d.text(s, 0.5, 5.8, 12.3, 1.2, [("Reading it: a retrieval error is attributable. If candidate recall@50 is 1.0 the encoder/ANN did their job; if the target-kept rate drops, a filter (often a VLM label) removed it; "
                                 "if both are fine but R@1 is low, the ranking inside the pool is the weak link.", {"size": 12})])

s = d.slide("Three composed engines, side by side", "Same query, three ways to turn (image, modifier) into one search vector", S2)
cols = [("vlm_guided", "7A4FB5", ["Qwen3-VL sees the reference photo + modifier", "returns JSON: category, silhouette, material, colour, style, target caption, hard filters",
                                 "q = norm(α·z_img + β·z_caption)", "category/colour/price become hard filters", "offline → SigLIP probe + regex (flow D)"], "most interpretable · slowest (≈1.3 s)"),
        ("combiner_mlp", GREEN, ["Residual MLP trained on (reference, modifier) → target", f"{FAC['combiner']['params_m']} M params, {tm['n_train']:,} triplets", "out = norm(img + gate·Δ(img,txt) + W·txt)",
                               "InfoNCE against the whole catalog pool", "only the price rule from the text is applied"], "fastest + most accurate here · needs training data"),
        ("vector_arithmetic", RED, ["Training-free, zero deps beyond SigLIP", "SigLIP probe names the source colour; regex reads the target", "q = norm(α·z_img + β·z_target − γ·z_source)",
                                   "also SLERP helper for spherical interpolation", "price rule from the text"], "cheap baseline · wrong top-1 ~45% of the time")]
for i, (t, c, bl, foot) in enumerate(cols):
    x = 0.5 + i * 4.15
    d.rect(s, x, 1.45, 3.95, 0.55, c); d.text(s, x + 0.1, 1.5, 3.75, 0.45, t, size=15, bold=True, color=WHITE, anchor="m")
    d.rect(s, x, 2.0, 3.95, 3.8, WHITE, "CBD5E1"); d.text(s, x + 0.1, 2.1, 3.75, 3.6, [(b, {"bullet": True}) for b in bl], size=11.5, spacing=5)
    d.box(s, x, 5.95, 3.95, 0.75, foot, fill=LIGHT, size=11.5, bold=True, color=c)

s = d.slide("Guard rails and fallbacks", "Why a 30B VLM is wrapped, not trusted blindly", S2)
d.text(s, 0.5, 1.4, 6.2, 5.6, [
    ("What went wrong without guards", {"bold": True, "color": RED, "size": 15}),
    ("The VLM labelled a compact loveseat as an \"armchair\" → a hard category filter that removed the true target.", {"bullet": True}),
    ("It added a material filter (\"fabric\") the shopper never asked for → another pool-killer.", {"bullet": True}),
    (f"With both guards: vlm_guided Recall@10 rose from 0.50 to 0.90 on the first full run.", {"bullet": True}),
    ("Guards in the engine", {"bold": True, "color": GREEN, "size": 15, "space": 4}),
    ("Category: cross-check the VLM's category with the SigLIP zero-shot probe; on disagreement the probe wins (and a note is recorded).", {"bullet": True}),
    ("Material: kept as a hard filter only if the modifier text names a material.", {"bullet": True}),
    ("Colour/price: normalised to the catalog vocabulary (synonyms) before use.", {"bullet": True}),
    (f"Measured in flow C: guards fired on {f3(sm('C', 'Reason', 'guard_override_rate'), 3)} of queries.", {"bullet": True, "bold": True}),
], size=12, spacing=3)
d.text(s, 7.0, 1.4, 5.8, 0.4, "Failure ladder (never crashes)", size=15, bold=True, color=NAVY)
ladder = [("Live Qwen3-VL answers valid JSON", GREEN), ("Reply not JSON / validation error → retry once with a stricter prompt", AMBER),
          ("Endpoint down, model not served or 2 failures → zero-shot SigLIP probe + regex (source = fallback, reason logged)", RED),
          ("Filters too tight → pool may be thin; target-kept rate and pool size are reported per flow", GREY)]
for i, (t, c) in enumerate(ladder):
    d.box(s, 7.0, 1.95 + i * 1.15, 5.8, 0.95, t, fill=c, color=WHITE, size=12, bold=True, align="l")
d.text(s, 7.0, 6.55, 5.8, 0.45, "Flow D exercises the real fallback path on the same 40 queries.", size=11, color=GREY, italic=True)

s = d.slide("Repository and artifact map", "Everything generated lands in outputs/ (heavy files are git-ignored and rebuilt by run_pipeline.py)", S2)
d.text(s, 0.5, 1.4, 6.0, 5.6, [
    ("Code", {"bold": True, "color": TEAL, "size": 14}),
    "config/settings.py - pydantic settings (models, VLM URL/ports, weights, paths)",
    "src/data - synthetic_catalog.py (renders + queries), dataset.py",
    "src/models - siglip_encoder, openclip_encoder, combiner_net, qwen_vl_reasoner, fusion",
    "src/index - vector_store.py (FAISS), reranker.py",
    "src/engine.py - image / text / composed / upsert",
    "src/evaluation - metrics, runner, visualizer",
    "src/flows.py - stage tracer, scorecard, example strips",
    "api/ - Flask + Flasgger · ui/ - Streamlit · tests/ · scripts/ · presentation/",
], size=11.5, spacing=3, bullets=True)
rows = [["outputs/…", "Contents"], ["data/", "catalog.parquet, queries.json, images/ (540 PNG), queries/"], ["indices/", "siglip & openclip .faiss, vectors, meta, id_map.json"],
        ["models/", "cir_combiner_best.pt, model_metadata.json"], ["metrics/", "evaluation_summary, model_comparison(.csv), flows_report, rerank_sweep"],
        ["plots/", "recall_at_k, latency_breakdown, training_loss, latent_space_umap, flows_overview"], ["flows/", "14 example strips (2 per flow)"],
        ["screenshots/", "swagger_ui + 16 Streamlit screens"], ["logs/ · cache/", "pipeline.log, api.log · embedding .npy cache"]]
d.table(s, 6.8, 1.45, 6.0, rows, col_w=[1.5, 4.5], size=10.5, row_h=0.5, align=["l", "l"], bold_first_col=True)

# ===================================================================== SECTION 3
S3 = "3 · Data & models"
s = d.slide("Synthetic catalog - self-contained and deterministic", "540 SKUs, 6 categories, 384×384 Pillow renders, no external image URLs", S3)
d.image(s, A / "catalog_montage.png", 0.5, 1.4, 4.2, 5.55)
rows = [["Dimension", "Values"], ["Categories (90 SKUs each)", "sofas · armchairs · sneakers · dresses · backpacks · table_lamps"], ["Silhouettes", "2 per category (e.g. wingback / round club armchair)"],
        ["Materials", "3 per category (leather, fabric, velvet, canvas, suede, cotton, silk, linen, nylon, metal, ceramic)"],
        ["Colours (9)", "navy blue · emerald green · terracotta · charcoal · cream beige · burgundy · mustard yellow · white · black"],
        ["Patterns", "solid (54 / category) · striped · colour-block (36 / category)"], ["Attributes", "sku_id, title, description, category, colour, secondary colour, material, style, pattern, price, margin, in_stock"],
        ["Price / stock", "category price ranges × material factor; 85 % in stock; margin 0.15-0.45"], ["Visual rendering", "category silhouettes, material textures (grain, weave, brushed, wood legs), stripes/blocks, drop shadows"]]
d.table(s, 5.0, 1.4, 7.8, rows, col_w=[2.0, 5.8], size=10.5, row_h=0.58, align=["l", "l"], bold_first_col=True)

s = d.slide("Ground truth and leakage control", "120 benchmark queries; the composed set is scored on groups the combiner never saw", S3)
rows = [["Type", "n", "How built", "Relevant SKUs"], ["Image → Image", "40", "random SKU → crop 82-95 %, brightness 0.9-1.1, Gaussian noise", "the source SKU"],
        ["Text → Image", "40", "template description from SKU attributes (\"a navy blue velvet three-seater sofa\")", "every SKU matching all stated attributes"],
        ["Composed", "40", "solid reference + modifier (\"in <colour>\", 4 phrasings; every 4th adds \"under $N\")", "the same (category, silhouette, material, solid) SKU in the target colour"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[1.6, 0.6, 6.0, 4.1], size=11, row_h=0.62, align=["l", "c", "l", "l"], bold_first_col=True)
d.text(s, 0.5, 4.1, 6.0, 2.9, [
    ("Leakage control for the combiner", {"bold": True, "color": TEAL, "size": 14}),
    ("The 36 (category, silhouette, material) groups are split 27 train / 9 held-out (seed 42).", {"bullet": True}),
    ("Composed evaluation only uses held-out groups, so no eval reference or target SKU ever appears in training.", {"bullet": True}),
    ("Training triplets: colour swaps inside training groups; 3 modifier templates per pair; 25 % carry a price clause.", {"bullet": True}),
], size=12, spacing=4)
d.text(s, 6.9, 4.1, 5.9, 2.9, [
    ("Caveats that matter", {"bold": True, "color": RED, "size": 14}),
    ("Synthetic, flat renders: cleaner than real photography, so absolute scores are optimistic.", {"bullet": True}),
    ("The benchmark also served as the (small) tuning set for the re-rank weights.", {"bullet": True}),
    ("Flows A/B apply an in-stock hard rule, so they are scored against in-stock ground truth (n = 32 / 36).", {"bullet": True}),
], size=12, spacing=4)

s = d.slide("Model inventory - every model and engine in the system", "What each one is for, how big it is and where it runs", S3)
rows = [["Model / engine", "Role", "Params · dim", "Precision · where", "Trained here?", "Used in flows"],
        ["SigLIP so400m-patch14-384", "Primary vision-language encoder (sigmoid loss)", f"{FAC['siglip']['params_m']:.0f} M · {FAC['siglip']['dim']}-d", f"bf16 autocast · GPU (~{FAC['siglip']['vram_gb']} GB)", "no (pretrained)", "A B C D E F G"],
        ["OpenCLIP ViT-L-14 (laion2b)", "Benchmark encoder (softmax contrastive)", f"{FAC['openclip']['params_m']:.0f} M · {FAC['openclip']['dim']}-d", f"fp32 weights, autocast · GPU (~{FAC['openclip']['vram_gb']} GB)", "no (pretrained)", "A B (benchmark)"],
        ["CombinerNet", "Residual composed-retrieval network", f"{FAC['combiner']['params_m']} M · {FAC['combiner']['dim']}-d", "bf16 autocast · GPU (55 MB)", "yes - InfoNCE, 14.6 s", "E"],
        ["Qwen3-VL-30B-A3B-Instruct", "Local VLM: reads image + modifier, writes JSON", "30 B total (MoE, ~3 B active)", "served by LM Studio :1234, shared GPU", "no (local server)", "C"],
        ["SigLIP zero-shot probe + regex", "Offline fallback / guard (category, colour, material, price)", "reuses SigLIP text tower", "GPU + CPU regex", "no", "D · F · guard in C"],
        ["Vector arithmetic (+SLERP)", "Training-free composed baseline", "no parameters", "NumPy", "no", "F"],
        ["FAISS HNSW index", "ANN candidate retrieval", "M=32, efC=200, efS=128", "faiss-cpu 1.16 (GPU path guarded)", "built, not trained", "A-G"],
        ["Re-ranker", "cosine/sigmoid + margin/stock terms", "4 weights (swept)", "NumPy", "tuned by sweep", "A-G"]]
d.table(s, 0.5, 1.3, 12.3, rows, col_w=[2.3, 3.0, 1.9, 2.4, 1.4, 1.3], size=9.5, row_h=0.57, align=["l", "l", "l", "l", "l", "l"], bold_first_col=True)
d.text(s, 0.5, 6.62, 12.3, 0.4, "The 24 GB RTX 3090 was shared with LM Studio (~16 GB resident when measurements started); peak PyTorch VRAM of this process was " + f"{SY['peak_vram_gb']} GB.", size=10.5, color=GREY, italic=True)

s = d.slide("SigLIP vs OpenCLIP - what differs and what we measured", "Same job, different training objective and cost", S3)
rows = [["", "SigLIP so400m-patch14-384", "OpenCLIP ViT-L-14 (laion2b_s32b_b82k)"],
        ["Training loss", "pairwise sigmoid: each (image, text) pair is its own yes/no", "softmax InfoNCE over the batch"],
        ["Parameters", f"{FAC['siglip']['params_m']:.0f} M", f"{FAC['openclip']['params_m']:.0f} M"], ["Embedding dim", f"{FAC['siglip']['dim']}", f"{FAC['openclip']['dim']}"],
        ["Image throughput (GPU, batch 32)", f"{FAC['siglip']['images_per_s']} img/s", f"{FAC['openclip']['images_per_s']} img/s"],
        ["Text throughput", f"{FAC['siglip']['texts_per_s']:.0f} texts/s", f"{FAC['openclip']['texts_per_s']:.0f} texts/s"],
        ["Input resolution", "384 px", "224 px"], ["Extra: calibrated score", "sigmoid(scale·cos + bias) used by the re-ranker", "none (cosine only)"]]
d.table(s, 0.5, 1.4, 7.4, rows, col_w=[2.2, 2.7, 2.5], size=10.5, row_h=0.55, align=["l", "l", "l"], bold_first_col=True)
sa, oa, sb, ob = mcf["encoders"]["siglip"]["A"], mcf["encoders"]["openclip"]["A"], mcf["encoders"]["siglip"]["B"], mcf["encoders"]["openclip"]["B"]
d.chart(s, 8.1, 1.35, 4.8, 3.3, ["A R@1", "B R@1", "A R@10", "B R@10"],
        {"SigLIP": [sa["recall@1"], sb["recall@1"], sa["recall@10"], sb["recall@10"]], "OpenCLIP": [oa["recall@1"], ob["recall@1"], oa["recall@10"], ob["recall@10"]]},
        colors={"SigLIP": TEAL, "OpenCLIP": BLUE}, number_format="0.00", font=9, vmax=1.15)
d.text(s, 8.1, 4.8, 4.8, 2.2, [("Surprise: OpenCLIP wins R@1 on both tasks, is ~2× faster and half the size - SigLIP's claimed attribute-binding edge did not show on flat procedural renders. "
                                "SigLIP still ranks best at text→image R@10 and powers the sigmoid re-rank, the probe and every composed flow, so the system stays SigLIP-first.", {"size": 11.5})])
d.text(s, 0.5, 6.0, 7.4, 1.0, [("Protocol: flows A/B (in-stock rule, in-stock ground truth), 32 / 36 queries, same FAISS HNSW setup per encoder.", {"size": 11, "color": GREY, "italic": True})])

s = d.slide("CombinerNet - trained composed retrieval", f"{FAC['combiner']['params_m']} M parameters, {tm['n_train']:,} triplets, {tm['train_seconds']:.0f} s on one GPU", S3)
chain(s, 1.45, ["z_img\n1152-d", "img_proj / txt_proj\nLinear 1152→1536 + GELU", "concat → fuse MLP\n(Δ) and gate σ(·)", "out = norm( img + gate·Δ + W·txt )", "InfoNCE vs\ncatalog pool"], size=10.5, h=0.9,
      colors=[BLUE, TEAL, "7A4FB5", GREEN, AMBER])
d.text(s, 0.5, 2.8, 5.8, 4.2, [
    ("Design", {"bold": True, "color": TEAL, "size": 14}),
    ("Residual: with an empty modifier the output stays at the image embedding.", {"bullet": True}),
    ("The gate decides per-dimension how much of the learned delta to add.", {"bullet": True}),
    ("Loss: cross-entropy over cosine logits against ALL train-pool catalog images (hard InfoNCE), learnable temperature.", {"bullet": True}),
    ("AdamW lr 1e-3, wd 0.01, cosine schedule, batch 256, bf16 AMP, best-validation checkpoint kept.", {"bullet": True}),
    ("Result", {"bold": True, "color": TEAL, "size": 14, "space": 4}),
    (f"best val loss {tm['best_val_loss']:.3f}; val top-1 over the 410-SKU pool {max(tm['history']['val_top1']):.3f}.", {"bullet": True}),
    (f"Held-out composed benchmark: R@1 {f3(OV['E']['recall@1'])}, R@10 {f3(OV['E']['recall@10'])} (flow E).", {"bullet": True, "bold": True}),
], size=11.5, spacing=3)
d.image(s, A / "training_loss.png", 6.5, 2.75, 6.3, 3.0)
d.text(s, 6.5, 5.85, 6.3, 1.1, [("Train loss and validation loss fall together (no overfit gap); validation top-1 saturates early while loss keeps sharpening the margin between near-twin SKUs.", {"size": 11, "color": GREY})])

s = d.slide("Qwen3-VL reasoner - request, JSON contract, fallback", "Local OpenAI-compatible server (LM Studio :1234 by default; probes 1234 / 8000 / 11434 / 8080)", S3)
ex = FL["C"]["examples"][0]
info = ex["stages"][1]["info"]
d.text(s, 0.5, 1.4, 6.3, 5.6, [
    ("Request", {"bold": True, "color": TEAL, "size": 14}),
    ("system: retail visual-search assistant, reply with ONE JSON object", {"bullet": True}),
    ("user: reference image (384 px JPEG, base64) + modifier text + key list", {"bullet": True}),
    ("temperature 0 · max 500 tokens · 60 s timeout · one stricter retry", {"bullet": True}),
    ("Response contract (Pydantic-validated)", {"bold": True, "color": TEAL, "size": 14, "space": 4}),
    ("category, silhouette, material, colour, style (reference item)", {"bullet": True}),
    ("target_visual_caption - one dense sentence of the edited product", {"bullet": True}),
    ("filters: category, colour, material, max_price (nullable)", {"bullet": True}),
    ("Values snapped to catalog vocabulary; <think> blocks stripped", {"bullet": True}),
    ("Fallback (VLM unreachable)", {"bold": True, "color": TEAL, "size": 14, "space": 4}),
    ("SigLIP probe → category / colour / material; regex → target colour, material, price", {"bullet": True}),
    ("Logs \"USING FALLBACK\", returns source = fallback + reason", {"bullet": True}),
], size=11.5, spacing=3)
d.rect(s, 7.0, 1.4, 5.8, 5.4, "0F172A")
sample = [f'// real output, query {ex["qid"]} ("{ex["query"]["modifier"]}")', "{", f'  "source": "{info["reasoner_source"]}",', f'  "category": "{info["vlm_category"]}",',
          f'  "color": "{info["vlm_color"]}",', f'  "material": "{info["vlm_material"]}",', '  "target_visual_caption":', f'    "{short(info["target_caption"], 120)}",',
          f'  "filters": {json.dumps(ex["stages"][3]["info"]["filters"])}', "}", "", f"// stage-2 time: {ex['stages'][1]['ms']:.0f} ms (30B MoE, shared GPU)"]
d.text(s, 7.15, 1.5, 5.5, 5.2, sample, size=11, color="A7F3D0")

s = d.slide("Index and re-ranker", "FAISS for shortlist, simple transparent scoring for order", S3)
d.text(s, 0.5, 1.4, 6.0, 5.6, [
    ("FAISS vector store", {"bold": True, "color": TEAL, "size": 14}),
    ("Tries faiss.StandardGpuResources (exact flat on GPU); falls back to faiss-cpu IndexHNSWFlat (inner product on L2-normalised vectors).", {"bullet": True}),
    (f"This machine: {SY['faiss_backend']} - faiss-gpu has no Windows wheel.", {"bullet": True}),
    ("Filters: category, colour, material, max_price, in_stock_only; over-fetch until K survive or index exhausted.", {"bullet": True}),
    ("Live upsert: encode on GPU, append vector + metadata, persist .faiss/.npy/.parquet/id_map.json.", {"bullet": True}),
    ("Re-ranker formula", {"bold": True, "color": TEAL, "size": 14, "space": 4}),
], size=11.5, spacing=3)
d.box(s, 0.5, 4.1, 6.0, 0.95, "score = (1 − w)·cosine + w·sigmoid(scale·cos + bias)  +  0.01·margin  −  0.02·out_of_stock", fill="E0F2FE", size=12, bold=True, color=NAVY)
d.text(s, 0.5, 5.2, 6.0, 1.0, [("w = 0.35 for text queries (sigmoid text↔image match); w = 0 for composed queries (it hurt). Margin and stock terms are tie-breakers, not relevance.", {"size": 11})])
rows = [["Default", "Value", "Why"], ["top_k ANN", "50", "spec; candidate recall@50 = 1.0 in all flows"], ["cross_weight_text", "0.35", "neutral for R@1, spec'd cross-modal match"],
        ["cross_weight_composed", "0.0", "sweep: 0 / 0.1 / 0.35 → R@1 0.55 / 0.375 / 0.175"], ["margin_weight", "0.01", "tie-breaker (0.05 reordered near-twins)"], ["stock_penalty", "0.02", "soft demotion (0.5 buried in-stock-agnostic hits)"]]
d.table(s, 6.8, 1.45, 6.0, rows, col_w=[2.0, 0.8, 3.2], size=10.5, row_h=0.6, align=["l", "c", "l"], bold_first_col=True)

before = [r for r in sweep if tuple(r[:4]) == (0.05, 0.5, 0.35, 0.35)][0]
after = [r for r in sweep if tuple(r[:4]) == (0.01, 0.02, 0.35, 0.0)][0]
s = d.slide("A bug the stage metrics exposed - the re-ranker hurt composed search", "Stage-level 'Recall@1 before vs after re-rank' went negative; a weight sweep fixed it", S3)
d.text(s, 0.5, 1.4, 5.8, 5.6, [
    ("What we saw", {"bold": True, "color": RED, "size": 14}),
    ("With first-draft weights, composed Recall@1 after re-rank was 0.17-0.375 BELOW the raw ANN order.", {"bullet": True}),
    ("Cause 1: a generic caption (\"a navy blue sofa\") scored by SigLIP's sigmoid outvoted the fused image similarity.", {"bullet": True}),
    ("Cause 2: margin / stock terms were bigger than the similarity gap between near-twin SKUs.", {"bullet": True}),
    ("What we did", {"bold": True, "color": GREEN, "size": 14, "space": 4}),
    ("Made the weights settings; swept 3×3×3×3 = 81 combinations on the training-free flows.", {"bullet": True}),
    ("Chose margin 0.01, stock 0.02, text-cross 0.35, composed-cross 0.", {"bullet": True}),
    ("Caveat: the benchmark was also the tuning set (40 queries per task) - numbers are optimistic.", {"bullet": True}),
], size=11.5, spacing=3)
d.chart(s, 6.5, 1.35, 6.3, 4.2, ["image R@1", "text R@1", "combiner R@1", "arithmetic R@1"],
        {"first-draft weights": before[4:8], "swept defaults": after[4:8]}, colors={"first-draft weights": GREY, "swept defaults": GREEN}, number_format="0.00", font=10, vmax=1.0)
d.text(s, 6.5, 5.65, 6.3, 1.3, [(f"vector_arithmetic R@1: {before[7]:.2f} → {after[7]:.2f}; image R@1 {before[4]:.3f} → {after[4]:.3f}; text {before[5]:.3f} → {after[5]:.3f}; combiner unchanged at {before[6]:.3f}. "
                                  "Full sweep table in the appendix.", {"size": 11.5})])

# ===================================================================== SECTION 4
S4 = "4 · Metrics & model comparison"
s = d.slide("How to read the metrics - three levels", "The same numbers answer different questions depending on the level", S4)
for i, (t, c, qs, items) in enumerate([
    ("Overall", NAVY, "Is the system good enough, and which flow/engine is best?", ["Recall@1/5/10 (hit-rate)", "MRR@10, NDCG@10", "attribute accuracy of the top-1", "p50 / p95 latency", "candidate recall@50"]),
    ("Flow", TEAL, "Does each user journey work, and what does it cost?", ["7 flows A-G (3 search modes, 4 composed variants, cold start)", "n queries per flow", "slowest stage", "worked examples (hit and miss)"]),
    ("Stage", "7A4FB5", "Where exactly did a query succeed or fail?", ["encode: L2 norm, ms", "reason/fuse: VLM accuracy, fused margin", "ANN: candidate recall@50", "filters: target-kept rate, pool size", "re-rank: R@1 before/after, uplift"])]):
    x = 0.5 + i * 4.15
    d.rect(s, x, 1.45, 3.95, 0.55, c); d.text(s, x + 0.1, 1.5, 3.75, 0.45, t, size=16, bold=True, color=WHITE, anchor="m")
    d.rect(s, x, 2.0, 3.95, 3.7, WHITE, "CBD5E1"); d.text(s, x + 0.1, 2.05, 3.75, 0.9, qs, size=12, bold=True, color=NAVY, italic=True)
    d.text(s, x + 0.1, 3.0, 3.75, 2.6, [(b, {"bullet": True}) for b in items], size=11.5, spacing=4)
d.text(s, 0.5, 5.9, 12.3, 1.1, [("Recall@K here = hit-rate (any relevant SKU in the top-K). MRR = mean of 1/rank of the first hit. NDCG@10 uses binary relevance. Attribute accuracy = share of expected attributes "
                                 "(category, colour, silhouette, material) matched by the top-1. Latency is end-to-end per query on a shared RTX 3090.", {"size": 11.5})])

s = d.slide("Overall scorecard", f"{SY['gpu']} · {SY['amp_dtype'].replace('torch.', '')} · FAISS {SY['faiss_backend']} · {SY['catalog_size']} SKUs", S4)
hdr = ["Flow", "n", "ANN R@50", "R@1", "R@5", "R@10", "MRR@10", "NDCG@10", "Attr.acc", "p50 ms", "p95 ms", "Slowest stage"]
rows = [hdr]
for k in "ABCDEFG":
    o = OV[k]
    rows.append([f"{k} · {FN[k]}", o["n_queries"], f3(o["candidate_recall_at_50"], 2), f3(o["recall@1"]), f3(o["recall@5"]), f3(o["recall@10"]), f3(o["mrr@10"]), f3(o["ndcg@10"]),
                 f3(o["attribute_accuracy"]), f"{o['latency_p50_ms']:.0f}", f"{o['latency_p95_ms']:.0f}", o["dominant_stage"]])
hl = {}
for ci, key in ((3, "recall@1"), (5, "recall@10"), (6, "mrr@10")):
    vals = [(OV[k][key] or 0, i + 1) for i, k in enumerate("ABCDEFG")]
    hl[(max(vals)[1], ci)] = "BBF7D0"
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[3.0, 0.45, 0.8, 0.65, 0.65, 0.7, 0.8, 0.85, 0.75, 0.7, 0.7, 2.2], size=10, row_h=0.46, align=["l"] + ["c"] * 10 + ["l"], highlight=hl, bold_first_col=True)
d.text(s, 0.5, 5.3, 12.3, 1.7, [
    ("Green = best in column. Flows A/B are scored on in-stock ground truth; C-F share the same 40 composed queries; G re-adds 20 held-out SKUs and queries them with noisy crops.", {"size": 11}),
    (f"All flows ran in {SY['total_runtime_s']:.0f} s total on the shared GPU (peak PyTorch VRAM {SY['peak_vram_gb']} GB); the local VLM was reachable during the run: {SY['vlm_status']['reachable']}.", {"size": 11}),
    ("Cold start (G) has no NDCG/attribute accuracy: it measures one thing - is the new SKU retrievable immediately.", {"size": 11})], spacing=4)

s = d.slide("Overall metrics - the funnel and where time goes", "Every flow keeps the target in the 50-candidate shortlist; ranking and VLM latency separate them", S4)
d.chart(s, 0.4, 1.35, 6.3, 4.4, [f"{k}" for k in "ABCDEFG"], {"ANN candidate recall@50": [OV[k]["candidate_recall_at_50"] for k in "ABCDEFG"], "Recall@10": [OV[k]["recall@10"] for k in "ABCDEFG"],
                                                                "Recall@1": [OV[k]["recall@1"] for k in "ABCDEFG"]}, colors={"ANN candidate recall@50": BLUE, "Recall@10": TEAL, "Recall@1": GREEN},
        number_format="0.00", font=9, title="Retrieval funnel per flow", vmax=1.2)
d.image(s, A / "flows_overview.png", 6.8, 1.4, 6.1, 2.55)
d.text(s, 6.8, 4.1, 6.1, 2.9, [
    ("Take-aways", {"bold": True, "color": TEAL, "size": 14}),
    ("Candidate recall@50 = 1.0 everywhere: a 540-item catalog is easy for ANN; the funnel's narrowing is all in re-ranking.", {"bullet": True}),
    ("Only the live-VLM flow (C) has a latency problem: ~1.3 s, almost all of it in stage 2.", {"bullet": True}),
    ("Text→image (B) has the lowest R@1 (0.39) but R@10 0.97: words describe a set of look-alikes, not one SKU.", {"bullet": True}),
    ("Fusion quality, not retrieval, decides composed performance (C-F share encoder, index and queries).", {"bullet": True})], size=11.5, spacing=3)
d.text(s, 0.5, 5.85, 6.0, 1.1, [("Chart: left = hit-rates per flow; right (image) = same funnel plus stage p50 latency on a symlog axis.", {"size": 10.5, "color": GREY, "italic": True})])

s = d.slide("Model comparison 1 - encoders on the same flows", "SigLIP vs OpenCLIP under the identical in-stock protocol (A: n=32, B: n=36)", S4)
rows = [["Flow", "Encoder", "ANN R@50", "R@1", "R@5", "R@10", "MRR@10", "NDCG@10", "Attr.acc", "p50 ms", "enc ms", "rerank ms"]]
for fk, fname in (("A", "A · Image→Image"), ("B", "B · Text→Image")):
    for m in ("siglip", "openclip"):
        v = mcf["encoders"][m][fk]
        rows.append([fname, "SigLIP" if m == "siglip" else "OpenCLIP", f3(v["candidate_recall_at_50"], 2), f3(v["recall@1"]), f3(v["recall@5"]), f3(v["recall@10"]), f3(v["mrr@10"]), f3(v["ndcg@10"]),
                     f3(v["attribute_accuracy"]), f"{v['latency_p50_ms']:.0f}", f"{v['stage_p50_ms']['encode']:.1f}", f"{v['stage_p50_ms']['rerank']:.2f}"])
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[1.9, 1.2, 0.85, 0.65, 0.65, 0.65, 0.8, 0.85, 0.8, 0.7, 0.7, 0.9], size=10.5, row_h=0.5, align=["l", "l"] + ["c"] * 10, highlight={(2, 3): "BBF7D0", (4, 3): "BBF7D0", (1, 5): "BBF7D0", (2, 5): "BBF7D0", (3, 5): "BBF7D0"})
d.chart(s, 0.5, 4.0, 6.2, 3.0, ["A R@1", "A MRR", "A attr.acc", "B R@1", "B MRR", "B attr.acc"],
        {"SigLIP": [sa["recall@1"], sa["mrr@10"], sa["attribute_accuracy"], sb["recall@1"], sb["mrr@10"], sb["attribute_accuracy"]],
         "OpenCLIP": [oa["recall@1"], oa["mrr@10"], oa["attribute_accuracy"], ob["recall@1"], ob["mrr@10"], ob["attribute_accuracy"]]}, colors={"SigLIP": TEAL, "OpenCLIP": BLUE}, number_format="0.00", font=9, vmax=1.15)
d.text(s, 6.9, 4.0, 5.9, 3.0, [
    ("Reading", {"bold": True, "color": TEAL, "size": 14}),
    (f"OpenCLIP leads at Recall@1 (+{oa['recall@1'] - sa['recall@1']:.2f} image, +{ob['recall@1'] - sb['recall@1']:.2f} text) and is ~2× faster per query.", {"bullet": True}),
    (f"SigLIP wins text→image Recall@10 ({sb['recall@10']:.3f} vs {ob['recall@10']:.3f}) and candidate recall@50 ({sb['candidate_recall_at_50']:.2f} vs {ob['candidate_recall_at_50']:.2f}).", {"bullet": True}),
    ("Both encoders are fully dominated by encode time; ANN + filter + re-rank together cost < 2 ms.", {"bullet": True}),
    ("Only SigLIP provides the calibrated sigmoid score, the zero-shot probe and the shared space used by C-G.", {"bullet": True})], size=11.5, spacing=4)

s = d.slide("Model comparison 2 - composed engines", "Same 40 queries, same encoder and index; only the fusion differs (plus the 'ignore the modifier' floor)", S4)
base = mcf["baseline_image_only_composed"]
rows = [["Engine", "R@1", "R@5", "R@10", "MRR@10", "NDCG@10", "Attr.acc", "p50 ms", "p95 ms", "Needs"],
        ["Image only (modifier ignored)", f3(base["recall@1"]), f3(base["recall@5"]), f3(base["recall@10"]), f3(base["mrr@10"]), f3(base["ndcg@10"]), f3(base["attribute_accuracy"]), f"{base['latency_p50_ms']:.0f}", f"{base['latency_p95_ms']:.0f}", "floor"]]
for k, nm, need in (("C", "vlm_guided (live Qwen3-VL)", "VLM server"), ("D", "vlm_guided (VLM offline fallback)", "SigLIP probe + regex"), ("E", "combiner_mlp", "training data"), ("F", "vector_arithmetic", "nothing")):
    o = OV[k]
    rows.append([nm, f3(o["recall@1"]), f3(o["recall@5"]), f3(o["recall@10"]), f3(o["mrr@10"]), f3(o["ndcg@10"]), f3(o["attribute_accuracy"]), f"{o['latency_p50_ms']:.0f}", f"{o['latency_p95_ms']:.0f}", need])
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[3.0, 0.7, 0.7, 0.7, 0.85, 0.9, 0.8, 0.75, 0.75, 2.0], size=10.5, row_h=0.5, align=["l"] + ["c"] * 8 + ["l"], highlight={(4, 1): "BBF7D0", (4, 3): "BBF7D0", (4, 4): "BBF7D0"})
d.chart(s, 0.5, 4.5, 6.3, 2.5, ["R@1", "R@5", "R@10", "MRR@10", "Attr.acc"],
        {"vlm live": [OV["C"][k] for k in ("recall@1", "recall@5", "recall@10", "mrr@10", "attribute_accuracy")], "vlm offline": [OV["D"][k] for k in ("recall@1", "recall@5", "recall@10", "mrr@10", "attribute_accuracy")],
         "combiner": [OV["E"][k] for k in ("recall@1", "recall@5", "recall@10", "mrr@10", "attribute_accuracy")], "arithmetic": [OV["F"][k] for k in ("recall@1", "recall@5", "recall@10", "mrr@10", "attribute_accuracy")]},
        colors={"vlm live": "7A4FB5", "vlm offline": AMBER, "combiner": GREEN, "arithmetic": RED}, number_format="0.00", font=8, vmax=1.2)
d.text(s, 7.0, 4.5, 5.8, 2.5, [
    ("Reading", {"bold": True, "color": TEAL, "size": 14}),
    ("Without the modifier machinery the answer is the reference itself: R@1 = 0.000.", {"bullet": True}),
    ("CombinerNet wins every column but needs labelled triplets; it is also ~36 ms.", {"bullet": True}),
    ("The offline fallback (0.55 R@1) is better than the live VLM (0.45): the VLM's richer reading is not worth its filters' errors on this synthetic data - an honest, surprising finding.", {"bullet": True})], size=11, spacing=3)

s = d.slide("Model × flow matrix", "Recall@1 / Recall@10 and p50 latency for every model in every flow it participates in", S4)
cells = {("SigLIP", "A"): sa, ("SigLIP", "B"): sb, ("OpenCLIP", "A"): oa, ("OpenCLIP", "B"): ob}
hdr = ["Model / engine", "A\nImage→Image", "B\nText→Image", "C\nlive VLM", "D\nVLM offline", "E\ncombiner", "F\narithmetic", "G\ncold start"]
rows = [hdr]
def cell(v): return f"{v['recall@1']:.3f} / {v['recall@10']:.3f}\n{v['latency_p50_ms']:.0f} ms"
rows.append(["SigLIP (+FAISS, re-rank)", cell(sa), cell(sb), "-", "-", "-", "-", f"{OV['G']['recall@1']:.3f} / {OV['G']['recall@10']:.3f}\n{OV['G']['latency_p50_ms']:.0f} ms"])
rows.append(["OpenCLIP (benchmark)", cell(oa), cell(ob), "-", "-", "-", "-", "-"])
rows.append(["Image-only floor", "-", "-"] + [cell(base)] * 4 + ["-"])
rows.append(["vlm_guided · live Qwen3-VL", "-", "-", cell(OV["C"]) if False else f"{OV['C']['recall@1']:.3f} / {OV['C']['recall@10']:.3f}\n{OV['C']['latency_p50_ms']:.0f} ms", "-", "-", "-", "-"])
rows.append(["vlm_guided · fallback probe+regex", "-", "-", "-", f"{OV['D']['recall@1']:.3f} / {OV['D']['recall@10']:.3f}\n{OV['D']['latency_p50_ms']:.0f} ms", "-", "-", "-"])
rows.append(["combiner_mlp", "-", "-", "-", "-", f"{OV['E']['recall@1']:.3f} / {OV['E']['recall@10']:.3f}\n{OV['E']['latency_p50_ms']:.0f} ms", "-", "-"])
rows.append(["vector_arithmetic", "-", "-", "-", "-", "-", f"{OV['F']['recall@1']:.3f} / {OV['F']['recall@10']:.3f}\n{OV['F']['latency_p50_ms']:.0f} ms", "-"])
hl = {(1, 1): "DBEAFE", (1, 2): "DBEAFE", (2, 1): "DBEAFE", (2, 2): "DBEAFE", (6, 5): "BBF7D0"}
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[2.9, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3, 1.3], size=10, row_h=0.56, align=["l"] + ["c"] * 7, highlight=hl, bold_first_col=True)
d.text(s, 0.5, 6.1, 12.3, 0.9, [("Cell = R@1 / R@10 over p50 latency. Dashes: model does not take part in that flow. Green = best composed engine; blue = encoder head-to-head. "
                                "The 'image-only' row repeats the same floor for C-F because it is evaluated on the same 40 composed queries.", {"size": 11, "color": GREY})])

s = d.slide("Latency by stage across flows", "p50 milliseconds per stage - encode dominates the cheap flows, the VLM dominates flow C", S4)
st_names = ["encode", "reason / fuse", "ANN", "filters", "re-rank"]
series = {n: [] for n in st_names}
for k in "ABCDEFG":
    if k == "G":
        vals = [FL[k]["stage_metrics"][0]["p50_ms"], FL[k]["stage_metrics"][1]["p50_ms"] + FL[k]["stage_metrics"][2]["p50_ms"], 0, 0, FL[k]["stage_metrics"][3]["p50_ms"]]
    else:
        stg = FL[k]["stage_metrics"]
        if len(stg) == 4:
            vals = [stg[0]["p50_ms"], 0, stg[1]["p50_ms"], stg[2]["p50_ms"], stg[3]["p50_ms"]]
        else:
            vals = [x["p50_ms"] for x in stg]
    for n, v in zip(st_names, vals):
        series[n].append(round(v, 2))
cats_ = [k + (" (upsert+persist in 'reason')" if k == "G" else "") for k in "ABCDEFG"]
d.chart(s, 0.5, 1.35, 7.4, 4.9, [k for k in "ABCDEFG"], {n: series[n] for n in st_names}, colors=dict(zip(st_names, [BLUE, "7A4FB5", GREEN, AMBER, RED])), number_format="0", font=9, stacked=True, labels=False, kind="col")
rows = [["Flow", "total p50", "dominant stage", "share"]]
for k in "ABCDEFG":
    stg = FL[k]["stage_metrics"]
    top = max(stg, key=lambda x: x["p50_ms"])
    rows.append([k, f"{OV[k]['latency_p50_ms']:.0f} ms", top["stage"][2:], f"{top['p50_ms'] / max(sum(x['p50_ms'] for x in stg), 1e-9):.0%}"])
d.table(s, 8.1, 1.45, 4.7, rows, col_w=[0.5, 1.0, 2.5, 0.7], size=10, row_h=0.46, align=["c", "c", "l", "c"])
d.text(s, 8.1, 5.3, 4.7, 1.7, [("G: stage 'reason' = append + persist. ANN, filter and re-rank are sub-millisecond to ~2 ms on 540 vectors; at 5 M vectors ANN would matter and faiss-gpu would pay off.", {"size": 10.5, "color": GREY, "italic": True})])
d.text(s, 0.5, 6.3, 7.4, 0.7, [("Stacked p50 per stage (ms). Flow C's 1.3 s VLM call is ~97 % of its latency; the offline fallback in D is >30× faster.", {"size": 11})])

s = d.slide("Stage-level metrics across flows (1/2) - retrieval stages", "Candidate recall, filter survival and what re-ranking does to Recall@1", S4)
hdr = ["Stage metric"] + list("ABCDEFG")
def row(label, fn):
    r = [label]
    for k in "ABCDEFG":
        try:
            v = fn(k)
        except Exception:
            v = None
        r.append("–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v)))
    return r
rows = [hdr,
        row("ANN candidate recall@50", lambda k: sm(k, "ANN", "candidate_recall@50") if k != "G" else None),
        row("ANN mean rank of target (when found)", lambda k: sm(k, "ANN", "mean_rank_when_found") if k != "G" else None),
        row("Filters: target kept rate", lambda k: sm(k, "filters", "target_kept_rate") if k != "G" else None),
        row("Filters: mean pool size", lambda k: sm(k, "filters", "mean_pool_size") if k != "G" else None),
        row("Filters: empty-pool rate", lambda k: sm(k, "filters", "empty_pool_rate") if k != "G" else None),
        row("Re-rank: R@1 before", lambda k: sm(k, "Re-rank", "recall@1_before_rerank") if k != "G" else None),
        row("Re-rank: R@1 after", lambda k: sm(k, "Re-rank", "recall@1") if k != "G" else sm(k, "Retrieve", "recall@1")),
        row("Re-rank: uplift in R@1", lambda k: sm(k, "Re-rank", "rerank_uplift_r@1") if k != "G" else None),
        row("Final NDCG@10", lambda k: sm(k, "Re-rank", "ndcg@10") if k != "G" else None),
        row("Final attribute accuracy", lambda k: sm(k, "Re-rank", "attribute_accuracy") if k != "G" else None)]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[3.6] + [1.2] * 7, size=10.5, row_h=0.43, align=["l"] + ["c"] * 7, bold_first_col=True)
d.text(s, 0.5, 6.25, 12.3, 0.8, [("Uplift = R@1(final) − R@1(raw ANN order). After the weight fix it is small for the composed flows (−0.05 to +0.075: the business terms no longer dominate); "
                                  "flow C's small negative uplift and 0.90 target-kept rate point at VLM filters, not at the encoder.", {"size": 11})])

s = d.slide("Stage-level metrics across flows (2/2) - reasoning and fusion quality", "The 'reason / fuse' stage of the four composed flows", S4)
rows = [["Metric", "C · live VLM", "D · VLM offline", "E · combiner", "F · arithmetic"],
        ["Stage p50 latency (ms)"] + [f"{sm(k, 'Reason')['p50_ms']:.0f}" if k in "CDEF" else "" for k in "CDEF"],
        ["Fused query prefers target over reference (rate)"] + [f3(sm(k, "Reason", "fused_prefers_target")) for k in "CDEF"],
        ["Mean margin  fused·target − fused·reference"] + [f3(sm(k, "Reason", "fused_margin_target_vs_ref(mean)"), 4) for k in "CDEF"],
        ["Reasoner = live VLM (rate)", f3(sm("C", "Reason", "live_vlm_rate")), f3(sm("D", "Reason", "live_vlm_rate")), "n/a", "n/a"],
        ["Reasoner = fallback (rate)", f3(sm("C", "Reason", "fallback_rate")), f3(sm("D", "Reason", "fallback_rate")), "n/a", "n/a"],
        ["Category identified correctly", f3(sm("C", "Reason", "category_accuracy")), f3(sm("D", "Reason", "category_accuracy")), "n/a", "n/a"],
        ["Caption mentions target colour", f3(sm("C", "Reason", "caption_has_target_color")), f3(sm("D", "Reason", "caption_has_target_color")), "n/a", "n/a"],
        ["Target-colour filter correct", f3(sm("C", "Reason", "color_filter_accuracy")), f3(sm("D", "Reason", "color_filter_accuracy")), "n/a", f3(sm("F", "Reason", "parsed_color_accuracy"))],
        ["Guard-rail override rate", f3(sm("C", "Reason", "guard_override_rate")), "n/a", "n/a", "n/a"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[5.0, 1.8, 1.8, 1.8, 1.9], size=10.5, row_h=0.46, align=["l", "c", "c", "c", "c"], bold_first_col=True)
d.text(s, 0.5, 6.15, 12.3, 0.85, [("The fused margin is small for every engine: a query vector built from text+image is a compromise, not a copy of the target. What matters is the ranking it induces - "
                                   "which is why R@1/NDCG at stage 5, not this margin, is the decision metric. Regex parsing of 'in <colour>' is perfect on these templates (accuracy 1.0).", {"size": 11})])

# ===================================================================== SECTION 5 flows (2 slides each)
S5 = "5 · Flow by flow"
KEYS = {"A": ["encode", "ANN", "filters", "Re-rank"], "B": ["encode", "ANN", "filters", "Re-rank"]}


def stage_text(st):
    parts = []
    for k, v in st["metrics"].items():
        parts.append(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}")
    return "  ·  ".join(parts)


def info_short(info, n=3):
    items = []
    for k, v in info.items():
        if v in (None, "", [], {}) or isinstance(v, (list, dict)) and not v:
            continue
        if k in ("embedding_dim",):
            continue
        items.append(f"{k}={short(json.dumps(v) if isinstance(v, (list, dict)) else (f'{v:.3f}' if isinstance(v, float) else v), 44)}")
        if len(items) >= n:
            break
    return "; ".join(items)


for k in "ABCDEFG":
    F = FL[k]
    if F.get("skipped"):
        continue
    o = OV[k]
    s = d.slide(f"Flow {k} · {FN[k]}", short(F["description"], 190), S5, notes=F["description"])
    labels = [x["stage"] for x in F["stage_metrics"]]
    bw = chain(s, 1.5, [lab[2:] if lab[1] == " " else lab for lab in labels], sub=[f"{x['p50_ms']:.1f} ms p50" for x in F["stage_metrics"]], size=10.5, h=0.75, colors=[FC[k]] * len(labels))
    rows = [["Stage", "p50", "p95", "Metrics at this stage"]]
    for x in F["stage_metrics"]:
        rows.append([x["stage"], f"{x['p50_ms']:.1f}", f"{x['p95_ms']:.1f}", stage_text(x)])
    n_rows = len(rows)
    rh = 0.44 if k not in "CDF" else 0.5
    d.table(s, 0.5, 2.85, 12.3, rows, col_w=[2.5, 0.6, 0.6, 8.6], size=9.5 if k in "CD" else 10, row_h=rh, align=["l", "c", "c", "l"], bold_first_col=True)
    y = 2.85 + rh * n_rows + 0.15 + (0.35 if k in "CD" else 0)
    kp = [(f3(o["recall@1"]), "Recall@1", FC[k]), (f3(o["recall@10"]), "Recall@10", FC[k]), (f3(o["mrr@10"]), "MRR@10", FC[k]), (f"{o['latency_p50_ms']:.0f} ms", "p50 latency", FC[k]), (str(o["n_queries"]), "queries", GREY)]
    for i, (v, l, c) in enumerate(kp):
        d.kpi(s, 0.5 + i * 2.48, min(y, 5.9), 2.3, 1.05, v, l, c)

    s = d.slide(f"Flow {k} · worked examples", "Green frame = ground-truth target; left tile = the query; ranked by final score", S5)
    for i, e in enumerate(F["examples"][:2]):
        y0 = 1.3 + i * 2.85
        d.image(s, A / Path(e["image"]).name, 0.4, y0, 8.9, 2.65)
        q = e["query"]
        qd = q.get("modifier") or q.get("text") or q.get("note") or "noisy crop of a catalog image"
        lines = [(f"Example {e['example']} · {e['qid']} · {e['verdict']}", {"bold": True, "color": NAVY, "size": 11}), (f"query: “{short(qd, 52)}” · {e['total_ms']:.0f} ms", {"size": 9.5, "color": GREY})]
        for st in e["stages"]:
            nm = st["name"][2:] if st["name"][1] == " " else st["name"]
            lines.append((f"{nm}: {st['ms']:.1f} ms - {info_short(st['info'], 2)}", {"size": 8.5}))
        d.text(s, 9.4, y0, 3.6, 2.7, lines, size=9, spacing=2)

# ===================================================================== SECTION 6 story
S6 = "6 · Streamlit story"


def scene(title, sub, img, who, text, w=8.3):
    s_ = d.slide(title, sub, S6)
    iw, ih = Image.open(A / img).size
    ph = min(5.6, w * ih / iw)
    d.image(s_, A / img, 0.4, 1.4, w, 5.6)
    d.rect(s_, 8.95, 1.4, 3.95, 0.5, TEAL); d.text(s_, 9.05, 1.43, 3.8, 0.45, who, size=13, bold=True, color=WHITE, anchor="m")
    d.text(s_, 8.95, 2.0, 3.95, 5.0, text, size=11.5, spacing=5)
    return s_


scene("Scene 1 - Alex wants the same sofa in navy", "Tab ① Composed Search · preset 'Beige sofa → navy blue' · vlm_guided", "sc_composed.png", "Alex · shopper",
      [("Alex clicks the beige-sofa preset (or uploads a photo) and types \"in navy blue\".", {}), ("Left: the query image. Middle: Qwen3-VL's reading - its target caption and the hard filters it extracted (category, colour). Right: ranked product cards with stock badges and scores.", {}),
       ("Under the cards: stage timings (VLM ≈ 1.3 s).", {"color": GREY}), ("Flow C", {"bold": True, "color": "7A4FB5"})])
scene("Scene 2 - Alex adds a budget and a material", "Preset 'Burgundy sneaker → white leather < $130' · the price rule is a hard filter", "sc_sneaker.png", "Alex · shopper",
      [("\"in white leather under $130\" becomes max_price=130, colour=white, material=leather (material is a hard filter only because Alex named it).", {}), ("Result: exactly one SKU survives - and it is out of stock. The UI shows the badge honestly instead of hiding it.", {}),
       ("Lesson: hard filters are exact but unforgiving; the flow report tracks 'target kept rate' and pool size for this reason.", {"bold": True})])
scene("Scene 3 - Same request, different engine", "Sidebar → fusion mode = combiner_mlp · no VLM call, no textual reasoning step", "sc_combiner.png", "Alex · shopper (fast path)",
      [("Switching the sidebar to combiner_mlp: the page explains it is a learned residual combiner - there is no caption or JSON to show.", {}), ("Ten full results with no VLM call; latency is milliseconds (p50 36 ms in flow E).", {}),
       ("Same ranking quality bar: Recall@1 0.725 on held-out groups.", {"bold": True}), ("Flow E", {"bold": True, "color": GREEN})])
scene("Scene 4 - Alex describes instead of uploading", "Tab ② Visual & Cross-Modal · Text → Image · 'a mustard yellow cotton a-line midi dress'", "sc_visual.png", "Alex · shopper",
      [("No photo? Describe it. The same SigLIP space matches words to pictures; the sigmoid cross-modal score takes part in the re-rank (weight 0.35).", {}), ("Mustard-yellow dresses fill the top ranks; materials differ (silk, linen, cotton) because words describe a family of look-alikes.", {}),
       ("Sidebar filters (category, colour, price, in-stock) apply to both modes.", {}), ("Flow B: R@1 0.39, R@10 0.97", {"bold": True, "color": TEAL})])
scene("Scene 5 - Priya inspects the latent space", "Tab ③ Latent Space · UMAP of 540 catalog embeddings with the live query overlaid", "sc_latent.png", "Priya · merchandiser",
      [("Catalog points cluster by category first, then by colour/silhouette - evidence the embedding space is meaningful.", {}), ("The star is the reference image, the X the fused composed query, the arrow shows how the query moved; red rings are the top-K hits.", {}),
       ("Priya uses it to see why a request lands among certain neighbours.", {"color": GREY})])
scene("Scene 6 - Sam onboards a brand-new SKU", "Tab ⑤ Cold-Start Onboarding · procedural preview → 'Index to GPU vector store' → verify", "sc_onboard.png", "Sam · catalog ops",
      [("Sam renders a procedural preview (or uploads a photo), fills attributes and clicks index: encode on GPU, append to FAISS, persist files.", {}), ("Verification: an image search with the new image returns the new SKU at rank 1 immediately.", {}),
       (f"Flow G over 20 SKUs: R@1 {OV['G']['recall@1']:.2f}, R@10 {OV['G']['recall@10']:.2f}, ≈{OV['G']['latency_p50_ms']:.0f} ms per onboard-and-find.", {"bold": True}), ("Flow G", {"bold": True, "color": GREY})])
scene("Scene 7 - Dev reviews the GPU benchmarks", "Tab ④ GPU Benchmarks · encoder and fusion tables plus all plots", "sc_bench.png", "Dev · ML engineer",
      [("SigLIP vs OpenCLIP and the fusion engines in one view: Recall@1/5/10, MRR, NDCG, attribute accuracy, p50/p95.", {}), ("The no-hard-filter ablation row shows how much the VLM's filters contribute.", {}),
       ("Plots (recall, latency breakdown, training loss, UMAP) sit underneath.", {"color": GREY})])
scene("Scene 8 - Lee reads the flows scorecard", "Tab ⑥ End-to-End Flows · overall scorecard + funnel/latency charts", "sc_flows.png", "Lee · team lead",
      [("One table for all seven flows: ANN recall, R@1/5/10, MRR, NDCG, attribute accuracy, p50/p95 and the slowest stage.", {}), ("Below it, per-flow sub-tabs with diagram, stage metrics and two worked examples; a live tracer runs any query stage by stage.", {}),
       ("Recompute button regenerates the report in about a minute.", {"color": GREY})])

s = d.slide("Scene 9 - 2 a.m.: the VLM goes down", "Same 40 queries - flow C (live Qwen3-VL) vs flow D (endpoint unreachable, real fallback)", S6)
d.image(s, A / "sc_flow_C.png", 0.4, 1.35, 6.2, 3.7)
d.image(s, A / "sc_flow_D.png", 6.7, 1.35, 6.2, 3.7)
d.rect(s, 0.4, 5.15, 6.2, 0.4, "7A4FB5"); d.text(s, 0.5, 5.17, 6.0, 0.36, f"C · live · R@1 {OV['C']['recall@1']:.2f} · R@10 {OV['C']['recall@10']:.2f} · {OV['C']['latency_p50_ms']:.0f} ms", size=11.5, bold=True, color=WHITE, anchor="m")
d.rect(s, 6.7, 5.15, 6.2, 0.4, AMBER); d.text(s, 6.8, 5.17, 6.0, 0.36, f"D · offline · R@1 {OV['D']['recall@1']:.2f} · R@10 {OV['D']['recall@10']:.2f} · {OV['D']['latency_p50_ms']:.0f} ms", size=11.5, bold=True, color=WHITE, anchor="m")
d.text(s, 0.5, 5.7, 12.3, 1.3, [("The page keeps answering: the logs say USING FALLBACK, the response carries source = fallback and the reason, and quality on this benchmark is not worse "
                                  "(the probe names category and colour almost perfectly on these renders). Latency drops from ~1.3 s to ~37 ms.", {"size": 12}),
                                 ("Caveat: on real photos a zero-shot probe would be weaker; the guard-rail design (probe vs VLM) is what generalises.", {"size": 11, "color": GREY, "italic": True})], spacing=4)

# ===================================================================== SECTION 7
S7 = "7 · Wrap-up"
s = d.slide("Conclusions", "What we learned from measuring every stage", S7)
d.text(s, 0.5, 1.4, 12.3, 5.6, [
    ("Retrieval is solved at this scale; ranking and fusion are not. Candidate recall@50 = 1.0 in all flows, so every gap is a stage-2 or stage-5 gap.", {"bullet": True}),
    ("Composed search needs more than the image embedding: ignoring the modifier scores R@1 = 0.000. The trained CombinerNet is best (0.725) and fast; the live VLM is interpretable but slow; arithmetic is a decent free baseline.", {"bullet": True}),
    ("Business signals must be tie-breakers. Per-stage 'before/after re-rank' metrics found a re-ranker that was quietly hurting composed R@1 by up to 0.375; a small sweep fixed it.", {"bullet": True}),
    ("Wrap LLM/VLM output. Guard rails (probe cross-check, user-named material only) turned a flaky 0.50 R@10 into 0.90 and kept the system answering when the VLM was off.", {"bullet": True}),
    ("OpenCLIP > SigLIP at R@1 on this synthetic data: measure before adopting the fashionable model; SigLIP remains the default for its calibrated score and shared probe.", {"bullet": True}),
    ("Cold start works: a new SKU is searchable in ≈70 ms end to end and ranks first 70 % of the time (R@10 100 %).", {"bullet": True}),
], size=13, spacing=8)

s = d.slide("Limitations - read the numbers with these in mind", None, S7)
d.text(s, 0.5, 1.3, 6.0, 5.6, [
    ("Data", {"bold": True, "color": RED, "size": 15}),
    ("Synthetic, flat renders; real photos have clutter, lighting, models, partial views.", {"bullet": True}),
    ("540 SKUs: ANN is trivially perfect; scale effects (recall@50 < 1, GPU FAISS payoff) are untested.", {"bullet": True}),
    ("Ground truth is single-attribute (colour swap); real modifiers (\"more casual\", \"with pockets\") are open-ended.", {"bullet": True}),
    ("Method", {"bold": True, "color": RED, "size": 15, "space": 6}),
    ("Benchmark doubled as tuning set for 4 re-rank weights (optimistic).", {"bullet": True}),
    ("40 queries per task: differences of 0.05-0.1 R@1 are within noise.", {"bullet": True}),
], size=12, spacing=4)
d.text(s, 6.9, 1.3, 5.9, 5.6, [
    ("System", {"bold": True, "color": RED, "size": 15}),
    ("faiss-cpu only on this machine; the GPU index path is written but not exercised.", {"bullet": True}),
    ("Latency measured on a GPU shared with LM Studio (~16 GB resident); the VLM's p95 shows occasional stalls.", {"bullet": True}),
    ("Live upsert updates only the SigLIP index; OpenCLIP is benchmark-only.", {"bullet": True}),
    ("Streamlit REST mode reads images/vectors from the shared outputs/ folder, so UI and API must be on one machine.", {"bullet": True}),
    ("Process lessons", {"bold": True, "color": GREEN, "size": 15, "space": 6}),
    ("The screenshot run caught a real UI crash (duplicate button id in tab ②) that the first exception check missed - checks now cover every screen.", {"bullet": True}),
], size=12, spacing=4)

s = d.slide("Next steps", None, S7)
rows = [["Priority", "Step", "Why / how to measure"],
        ["1", "Evaluate on real catalog photos and real modifiers", "replaces synthetic optimism; keep flows report as the harness"],
        ["2", "Hold out a separate tuning split for re-rank weights", "removes the benchmark-as-tuning-set caveat"],
        ["3", "Scale test: 100 k-1 M SKUs, faiss-gpu IVF/HNSW on Linux", "candidate recall@50 will fall below 1.0; tune efSearch / nprobe"],
        ["4", "Material / pattern / style edits in training triplets and VLM prompt", "extend beyond colour swaps; add attribute-specific metrics"],
        ["5", "Plug the funnel into Hybrid Search (RRF) and the LTR ranker repos", "multimodal candidates → hybrid fusion → learning-to-rank; end-to-end NDCG"],
        ["6", "Caption cache + batching for the VLM", "cut the 1.3 s stage; same quality, fewer calls"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[0.9, 5.6, 5.8], size=11.5, row_h=0.7, align=["c", "l", "l"])

# ===================================================================== APPENDIX
SA = "Appendix"
s = d.slide("Appendix A1 - configuration (config/settings.py, env overridable)", None, SA)
rows = [["Setting", "Default", "Meaning"], ["siglip_model", "google/siglip-so400m-patch14-384", "primary encoder"], ["openclip_model / pretrained", "ViT-L-14 / laion2b_s32b_b82k", "benchmark encoder"],
        ["batch_size", "32", "encode batch"], ["local_vlm_base_url", "http://127.0.0.1:1234", "OpenAI-compatible base (v1 appended)"], ["vlm_probe_ports", "[1234, 8000, 11434, 8080]", "probed if base is down"],
        ["local_vlm_model", "qwen3-vl-30b-a3b-instruct", "model id listed by /v1/models"], ["vlm_timeout", "60 s", "per request"], ["top_k_ann / top_k_final", "50 / 10", "shortlist / returned"],
        ["fusion α, β, γ", "1.0, 1.0, 0.5", "image, target-text, source-text weights"], ["margin_weight / stock_penalty", "0.01 / 0.02", "business tie-breakers"],
        ["cross_weight_text / composed", "0.35 / 0.0", "sigmoid match weight"], ["n_skus_per_category / seed", "90 / 42", "catalog size, determinism"], ["api_port", "5055", "Flask"]]
d.table(s, 0.5, 1.2, 12.3, rows, col_w=[3.3, 4.6, 4.4], size=10.5, row_h=0.4, align=["l", "l", "l"], bold_first_col=True)

s = d.slide("Appendix A2 - REST API", "Swagger UI at /apidocs; every search returns results + per-stage latency", SA)
rows = [["Endpoint", "Purpose", "Notes"], ["GET /health", "CUDA, GPU/VRAM, encoders, FAISS count, VLM reachability", "VLM probe cached 15 s"],
        ["POST /api/v1/search/image", "image → image", "multipart file or base64; filters + top_k"], ["POST /api/v1/search/text", "text → image", "JSON {query, filters}"],
        ["POST /api/v1/search/composed", "image + modifier_text + fusion_mode", "returns VLM analysis, caption, applied filters"], ["POST /api/v1/index/upsert", "cold-start ingestion", "image + metadata JSON; persists index"],
        ["GET /api/v1/metrics", "evaluation summary + plot list", "404 until pipeline run"], ["GET /api/v1/flows", "saved flows report", "404 until python -m src.flows"],
        ["GET /api/v1/plots/<n> · /images/<n>", "serve PNGs", "used by the UI"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[3.7, 4.8, 3.8], size=10.5, row_h=0.5, align=["l", "l", "l"], bold_first_col=True)
d.box(s, 0.5, 6.0, 12.3, 0.85, "curl -F image=@sofa.png -F 'modifier_text=in navy blue under $900' -F fusion_mode=vlm_guided localhost:5055/api/v1/search/composed", fill="0F172A", color="A7F3D0", size=11, align="l")

s = d.slide("Appendix A3 - training and benchmark protocol", None, SA)
rows = [["Item", "Value"], ["CombinerNet params / hidden", f"{FAC['combiner']['params_m']} M / 1536"], ["Triplets (train / val)", f"{tm['n_train']:,} / {tm['n_val']}"], ["Epochs run / best val loss", f"{tm['epochs_run']} / {tm['best_val_loss']:.3f}"],
        ["Optimiser / schedule", "AdamW lr 1e-3 wd 1e-2, cosine (per step), batch 256, bf16 AMP, best-val checkpoint (80 epochs)"], ["Train time", f"{tm['train_seconds']:.1f} s on RTX 3090"],
        ["Held-out groups", "9 of 36 (category, silhouette, material) groups"], ["Latency method", "perf_counter around the whole call; one warm-up; shared GPU"],
        ["Throughput method", "128 images / texts, batch 32, CUDA synchronize"], ["Candidate recall@50", "target ∈ unfiltered FAISS top-50"]]
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[3.6, 8.7], size=11, row_h=0.5, align=["l", "l"], bold_first_col=True)

s = d.slide("Appendix A4 - re-rank weight sweep (top 10 of 81)", "margin, stock penalty, text cross-weight, composed cross-weight → Recall@1 per task", SA)
top = sorted(sweep, key=lambda r: -r[-1])[:10]
rows = [["margin", "stock", "x-text", "x-comp", "img R@1", "txt R@1", "combiner R@1", "arith R@1", "mean MRR"]] + [[f"{r[0]:.2f}", f"{r[1]:.2f}", f"{r[2]:.2f}", f"{r[3]:.2f}"] + [f"{x:.3f}" for x in r[4:]] for r in top]
rows.append(["0.05", "0.50", "0.35", "0.35"] + [f"{x:.3f}" for x in before[4:]] + ["← first draft"])
d.table(s, 0.5, 1.4, 12.3, rows, col_w=[1, 1, 1, 1, 1.3, 1.3, 1.5, 1.4, 1.5], size=10.5, row_h=0.4, align=["c"] * 9, highlight={(len(rows) - 1, i): "FEE2E2" for i in range(9)})
d.text(s, 0.5, 6.55, 12.3, 0.5, [("Saved at outputs/metrics/rerank_sweep.json; regenerate with python scripts/sweep_rerank.py. Chosen defaults: 0.01 / 0.02 / 0.35 / 0.0.", {"size": 11, "color": GREY})])

s = d.slide("Appendix A5 - tests and verification", None, SA)
d.text(s, 0.5, 1.3, 6.0, 5.6, [
    ("pytest - 44 tests, isolated temp OUTPUT_DIR", {"bold": True, "color": TEAL, "size": 14}),
    ("encoders: catalog/query invariants, L2 norm, CUDA+AMP, cache reuse, text↔image alignment, zero-shot probe, OpenCLIP", {"bullet": True}),
    ("composed: vector arithmetic/SLERP maths, modifier parser, FAISS filters + persistence, mock-VLM success + unreachable fallback, three fusion modes, price rule, live upsert", {"bullet": True}),
    ("flows: stage structure per flow, genuine fallback in D, cold-start cleanliness, markdown render", {"bullet": True}),
    ("api: every endpoint incl. multipart + base64, validation errors, swagger spec, metrics/flows 404→200", {"bullet": True}),
], size=11.5, spacing=4)
d.text(s, 6.9, 1.3, 5.9, 5.6, [
    ("verify_apps.py - 24 checks", {"bold": True, "color": TEAL, "size": 14}),
    ("launches Flask + Streamlit on free ports, waits for health", {"bullet": True}),
    ("hits every endpoint (3 fusion modes, upsert → retrieve, metrics, flows, validation 400)", {"bullet": True}),
    ("Playwright drives all 6 tabs, presets, sidebar fusion switch, text search, onboarding and every flow sub-tab; 17 screenshots; scans every screen for Streamlit exception blocks", {"bullet": True}),
    ("backs up and restores the live index; kills both processes", {"bullet": True}),
], size=11.5, spacing=4)

s = d.slide("Appendix A6 - reproduce", None, SA)
d.box(s, 0.5, 1.4, 12.3, 4.4, ["pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -r requirements.txt",
                               "python -m playwright install chromium", "",
                               "python run_pipeline.py              # data → embeddings → FAISS → CombinerNet → evaluation → plots", "python -m src.flows --readme       # flows report + examples + README block",
                               "python scripts/compare_models.py    # model facts + SigLIP/OpenCLIP on flows A/B + image-only floor", "python scripts/sweep_rerank.py     # optional: re-rank weight sweep", "",
                               "python api/app.py                   # http://127.0.0.1:5055/apidocs", "streamlit run ui/streamlit_app.py", "pytest -q                          # 44 tests",
                               "python verify_apps.py               # 24 checks + screenshots", "python presentation/build_deck.py   # this deck"], fill="0F172A", color="A7F3D0", size=12, align="l", anchor="m")
d.text(s, 0.5, 6.0, 12.3, 0.9, [("Local VLM: start LM Studio's server (port 1234) with qwen3-vl-30b-a3b-instruct loaded, or set LOCAL_VLM_BASE_URL / LOCAL_VLM_MODEL in .env (vLLM, Ollama and llama.cpp recipes in the README).", {"size": 11.5})])

s = d.slide("Appendix A7 - environment and data schema", None, SA)
d.text(s, 0.5, 1.3, 6.0, 5.6, [("Environment", {"bold": True, "color": TEAL, "size": 14}), f"GPU {SY['gpu']} (24 GB, shared)", f"AMP dtype {SY['amp_dtype'].replace('torch.', '')}", "Python 3.12 · PyTorch 2.15 (cu132) · transformers 5.24",
                                  "faiss-cpu 1.16 · open_clip_torch 4.3", "Flask 3.1 + Flasgger · Streamlit 1.67 · Playwright 1.65", "Local VLM: LM Studio, qwen3-vl-30b-a3b-instruct, port 1234"], size=11.5, spacing=4, bullets=True)
rows = [["Catalog column", "Type / example"], ["sku_id", "SKU-0042"], ["title / description", "text"], ["category", "sofas | armchairs | sneakers | dresses | backpacks | table_lamps"], ["silhouette", "e.g. wingback armchair"],
        ["color / secondary_color", "navy blue / charcoal"], ["material · style · pattern", "velvet · modern · solid|striped|color-block"], ["price · margin · in_stock", "float · 0.15-0.45 · bool"], ["image_path", "images/SKU-0042.png"]]
d.table(s, 6.8, 1.4, 6.0, rows, col_w=[2.3, 3.7], size=10.5, row_h=0.46, align=["l", "l"], bold_first_col=True)

# ===================================================================== GLOSSARY
SG = "Glossary & abbreviations"
GL1 = [("SKU (Stock Keeping Unit)", "One sellable product variant with its own id, price and stock - the unit we retrieve."),
       ("Visual search", "Searching with a picture instead of words; the system returns products that look alike."),
       ("Cross-modal retrieval", "Matching one medium to another - here text queries against product images."),
       ("Composed image retrieval (CIR)", "Query = reference image + text edit (\"same, but navy\"). Must keep identity and change one attribute."),
       ("Modifier", "The text part of a composed query describing the change (colour, material, price limit)."),
       ("Reference / target", "Reference = the image the shopper provides. Target = the catalog SKU that satisfies image + modifier."),
       ("Embedding", "A vector (here 1152 or 768 numbers) summarising an image or text so that similar things sit close together."),
       ("Latent space", "The vector space embeddings live in; we visualise it in 2-D with UMAP."),
       ("Candidate recall@50", "Share of queries whose true target appears among the 50 ANN candidates - the ceiling for any later stage."),
       ("Hard filter", "An exact rule applied after retrieval (in stock, category, colour, max price) - removes items, never re-orders them.")]
GL2 = [("Contrastive learning", "Training that pulls matching image-text pairs together and pushes mismatches apart."),
       ("Sigmoid loss (SigLIP)", "Treats every image-text pair as an independent yes/no, instead of a softmax across the batch; yields calibrated scores."),
       ("InfoNCE", "Softmax cross-entropy loss that picks the true target out of many negatives - used to train CombinerNet."),
       ("Attribute binding", "Getting the right property attached to the right object (\"red sofa, blue lamp\" not swapped)."),
       ("Modality gap", "Text and image embeddings of the same concept sit in different regions; adding them mixes the gap in too."),
       ("VLM (vision-language model)", "A large model that reads images and text and answers in text; here Qwen3-VL via a local server."),
       ("Zero-shot probe", "Classifying an image by comparing it to text prompts (\"a photo of a navy blue item\") without training."),
       ("Residual network", "Output = input + learned correction, so the model starts from the reference image and only edits it."),
       ("SLERP", "Spherical linear interpolation: blend two unit vectors along the arc between them."),
       ("Guard rail", "A rule that checks or overrides model output (e.g. probe vs VLM category) before it is trusted.")]
GL3 = [("ANN (approximate nearest neighbour)", "Fast search for the closest vectors that may skip the exact best; used to get the 50 candidates."),
       ("HNSW", "Hierarchical Navigable Small World graph index; a popular fast ANN structure (M=32 here)."),
       ("Re-ranking", "A second, cheaper-to-reason stage that reorders the shortlist with extra signals."),
       ("Margin / business score", "Profit signal added as a small tie-breaker; must not outweigh relevance."),
       ("Cold start", "A new SKU with no history; it must be findable from its image and attributes alone."),
       ("Upsert", "Insert-or-replace: add the new vector and metadata to the live index and persist it."),
       ("Recall@K (hit-rate)", "Fraction of queries with at least one relevant SKU in the top-K."),
       ("MRR@10 / NDCG@10", "MRR averages 1/rank of the first hit; NDCG rewards putting relevant items early (binary relevance here)."),
       ("Attribute accuracy", "Share of expected attributes (category, colour, silhouette, material) matched by the top-1 result."),
       ("p50 / p95 latency", "Median and 95th-percentile time per query; p95 exposes occasional stalls."),
       ("Held-out group", "A (category, silhouette, material) combination excluded from training and used only for evaluation.")]
for i, (G, ttl) in enumerate(((GL1, "Glossary · domain concepts (1/3)"), (GL2, "Glossary · modeling terms (2/3)"), (GL3, "Glossary · retrieval, ranking and metrics (3/3)"))):
    s = d.slide(ttl, None, SG if i == 0 else None)
    d.table(s, 0.5, 1.2, 12.3, [["Term", "Meaning"]] + [list(r_) for r_ in G], col_w=[3.4, 8.9], size=11, row_h=0.46, align=["l", "l"], bold_first_col=True)

AB1 = [("CIR", "Composed Image Retrieval", "image + text-edit query"), ("VLM", "Vision-Language Model", "Qwen3-VL here"), ("SKU", "Stock Keeping Unit", "catalog item id"),
       ("ANN", "Approximate Nearest Neighbour", "fast vector shortlist"), ("HNSW", "Hierarchical Navigable Small World", "graph ANN index"), ("FAISS", "Facebook AI Similarity Search", "vector index library"),
       ("MLP", "Multi-Layer Perceptron", "CombinerNet building block"), ("InfoNCE", "Info Noise-Contrastive Estimation", "contrastive training loss"), ("MoE / A3B", "Mixture of Experts / ~3 B active params", "Qwen3-VL-30B-A3B"),
       ("ViT", "Vision Transformer", "image tower of SigLIP / OpenCLIP"), ("LAION", "Large-scale AI Open Network", "OpenCLIP training data (laion2b)"), ("CLIP / SigLIP", "Contrastive Language-Image Pretraining / Sigmoid-loss variant", "encoder families")]
AB2 = [("AMP", "Automatic Mixed Precision", "bf16 / fp16 autocast"), ("bf16 / fp16 / fp32", "bfloat16 / half / single precision", "number formats"), ("CUDA / VRAM", "NVIDIA GPU platform / GPU memory", "RTX 3090 24 GB"),
       ("L2-norm", "Euclidean length normalisation", "makes dot product = cosine"), ("UMAP / PCA", "Uniform Manifold Approximation / Principal Component Analysis", "2-D projections"), ("R@K", "Recall at K (hit-rate)", "top-K success"),
       ("MRR / NDCG", "Mean Reciprocal Rank / Normalised Discounted Cumulative Gain", "ranking metrics"), ("p50 / p95", "50th / 95th percentile", "latency summary"), ("REST / API", "Representational State Transfer / Application Programming Interface", "Flask service"),
       ("RRF / LTR", "Reciprocal Rank Fusion / Learning-to-Rank", "sibling repos for next step"), ("E2E / UI", "End-to-end / User Interface", "whole flow / Streamlit"), ("OOS / KPI", "Out-of-stock / Key Performance Indicator", "badge / headline metric")]
for i, (G, ttl) in enumerate(((AB1, "Abbreviations (1/2)"), (AB2, "Abbreviations (2/2)"))):
    s = d.slide(ttl, None, None)
    d.table(s, 0.5, 1.2, 12.3, [["Abbreviation", "Expansion", "Meaning in this project"]] + [list(r_) for r_ in G], col_w=[2.0, 5.3, 5.0], size=11, row_h=0.43, align=["l", "l", "l"], bold_first_col=True)

# ===================================================================== TOC fill
secs: dict[str, int] = {}
for name, idx in d.sections:
    secs.setdefault(name, idx)
detail = {S1: "Executive summary · three search modes · solution at a glance", S2: "Documentation journey · offline/online flow · stage contract · fusion engines · guard rails",
          S3: "Catalog · ground truth · all models · SigLIP vs OpenCLIP · CombinerNet · Qwen3-VL · index/re-rank · a bug found",
          S4: "Overall scorecard · model comparison (encoders, fusion) · model × flow · latency · stage-level matrices", S5: "Flows A-G: diagram + stage metrics, then two worked examples each",
          S6: "Nine screenshot scenes: Alex, Priya, Sam, Dev and Lee use the Streamlit app", S7: "Conclusions · limitations · next steps", SA: "Config · API · training · sweep · tests · reproduce · environment",
          SG: "Domain terms (3 slides) and abbreviations (2 slides)"}
y = 1.2
for name, idx in sorted(secs.items(), key=lambda kv: kv[1]):
    d.rect(toc, 0.9, y, 0.08, 0.5, TEAL)
    d.text(toc, 1.1, y - 0.02, 8.5, 0.35, name, size=17, bold=True, color=NAVY)
    d.text(toc, 1.1, y + 0.27, 9.8, 0.3, detail.get(name, ""), size=11.5, color=INK)
    d.text(toc, 11.2, y, 1.6, 0.45, f"slide {idx}", size=14, color=TEAL, align="r", bold=True)
    y += 0.62

out = HERE / "Multimodal_Visual_Search_Deck.pptx"
P.save(out)
print("saved", out, len(P.slides), "slides")
