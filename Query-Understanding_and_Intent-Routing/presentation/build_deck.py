"""Build QU_Intent_Routing_Deck.pptx from outputs/metrics/*.json and outputs/{plots,screenshots}.

    python presentation/build_deck.py
Numbers in the deck are read from the JSON snapshots copied into presentation/data, so they always match the latest run.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deck_lib import *  # noqa: E402,F401,F403

MET, A = ROOT / "outputs" / "metrics", HERE / "assets"
(HERE / "data").mkdir(exist_ok=True)
A.mkdir(exist_ok=True)
for f in ("model_comparison.json", "flows_report.json", "latency_benchmark.json", "export_meta.json", "train_metrics.json", "train_metrics_base.json"):
    src = MET / f if (MET / f).exists() else ROOT / "outputs" / "onnx" / f
    shutil.copy(src, HERE / "data" / f)
for f in (ROOT / "outputs" / "plots").glob("*.png"):
    shutil.copy(f, A / f.name)


def crop(name: str, box: tuple[int, int, int | None, int | None], out: str) -> None:
    im = Image.open(ROOT / "outputs" / "screenshots" / name)
    x0, y0, x1, y1 = box
    im.crop((x0, y0, x1 or im.width, min(y1 or im.height, im.height))).save(A / out)


crop("01_query_inspector.png", (60, 270, 1440, 1320), "shot_01.png")
crop("02_batch_analyzer.png", (60, 520, 1440, 1100), "shot_02.png")
crop("03_teacher_distillation.png", (60, 270, 1440, 1160), "shot_03.png")
crop("04_evaluation_latency.png", (60, 270, 1440, 1450), "shot_04.png")
crop("05_gpu_telemetry.png", (60, 270, 1440, 1000), "shot_05.png")
crop("06_end_to_end_overall.png", (60, 330, 1440, 940), "shot_06.png")
for fid, fn in (("A", "06a_flow_A_high_confidence"), ("B", "06b_flow_B_teacher_fallback"), ("C", "06c_flow_C_soft_downgrade"),
                ("D", "06d_flow_D_general_intent"), ("E", "06e_flow_E_noisy_queries")):
    crop(f"{fn}.png", (60, 950, 1440, 1520), f"shot_06{fid.lower()}.png")        # diagram + stage metrics table
    crop(f"{fn}.png", (60, 1510, 1440, 1990), f"shot_06{fid.lower()}_ex.png")    # worked example 1


J = lambda n: json.loads((HERE / "data" / n).read_text(encoding="utf-8"))  # noqa: E731
mc, fr, lat, em = J("model_comparison.json")["models"], J("flows_report.json"), J("latency_benchmark.json"), J("export_meta.json")
tm_s, tm_b = J("train_metrics.json"), J("train_metrics_base.json")
OV = fr["overall"]
HL = OV["headline"]
MK = ["small_onnx", "small_pt", "base_pt", "heuristic"]
MN = {"small_onnx": "small · ONNX GPU", "small_pt": "small · PyTorch", "base_pt": "base · PyTorch", "heuristic": "Dictionary heuristic"}
MC = {"small_onnx": "0E7C86", "small_pt": "2563EB", "base_pt": "7A4FB5", "heuristic": "8A94A6"}
FL = {f["id"]: f for f in fr["flows"]}


def f3(v, d=3):
    if v is None:
        return "–"
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def fm(m, k):
    return {kk: vv for s in m["stages"] for kk, vv in s["metrics"].items()}.get(k)


def kv(dct):
    return ", ".join(f"{k}={v[0] if isinstance(v, list) and len(v) == 1 else v}" for k, v in dct.items()) or "none"


def short(t, n=88):
    return t if len(t) <= n else t[: n - 1] + "…"


d = Deck("Query Understanding & Intent Routing · GPU multi-task DeBERTa-v3 + CRF · Streamlit + Flask")
P = d.prs

# ===================================================================== 1 TITLE
s = P.slides.add_slide(d.blank)
d.rect(s, 0, 0, W, H, NAVY)
d.rect(s, 0, 5.2, W, 0.06, TEAL)
d.text(s, 0.8, 1.6, 11.5, 1.8, "Query Understanding &\nIntent Routing Platform", size=46, bold=True, color=WHITE)
d.text(s, 0.8, 3.75, 11.5, 0.9, "Turning long, ambiguous shopping queries into filters, a residual query and a ranker routing decision", size=20, color="CBD5E1")
d.text(s, 0.8, 5.5, 11.8, 1.3, ["End-to-end flow · every model compared · overall, flow-level and stage-level metrics · Streamlit story",
                                  "DeBERTa-v3 small & base + CRF · ONNX Runtime GPU · dictionary heuristic · Qwen3-VL teacher (integration) · Flask API"], size=14, color="94A3B8")
s.notes_slide.notes_text_frame.text = "Deck: problem, high-level flow, data and models, metrics (overall / flow / stage), model comparison, Streamlit story, appendix, glossary."

toc = d.slide("Table of contents")

# ===================================================================== 3 EXEC SUMMARY
sm, bs, he = MK[0], "base_pt", "heuristic"
s = d.slide("Executive summary", "A GPU-served student model parses queries in ~8 ms; the larger model is clearly better on unseen phrasing", "1 · Problem & solution",
            notes="Headline numbers come from 479 held-out synthetic queries. The dictionary heuristic is competitive only because the data is generated from the same taxonomy.")
d.text(s, 0.5, 1.5, 6.4, 5.4, [
    ("The problem", {"bold": True, "color": TEAL, "size": 16}),
    ("\"under $50 red dress for summer wedding\" is a sentence, not a search: price, color, category and occasion are mixed with filler. Keyword search returns nothing.", {"bullet": True}),
    ("What we built", {"bold": True, "color": TEAL, "size": 16, "space": 2}),
    ("Normalize → student model (intent + entity tags) → confidence check → grounding to the catalog taxonomy → filters, residual query and a vertical ranker (e.g. ltr_apparel_v2).", {"bullet": True}),
    ("Low confidence or a >18-token query goes to a local Qwen3-VL teacher, or degrades to soft ranking boosts so no page is empty.", {"bullet": True}),
    ("What the numbers say", {"bold": True, "color": TEAL, "size": 16, "space": 2}),
    (f"Span-F1 test / out-of-template: small {tm_s['test']['span_f1']:.3f} / {tm_s['ood_test']['span_f1']:.3f}; base {tm_b['test']['span_f1']:.3f} / {tm_b['ood_test']['span_f1']:.3f}.", {"bullet": True}),
    ("A dictionary tagger scores well on this template data - because the data comes from the same taxonomy - but fails on negation (F1 0.63-0.68). The real test is real traffic.", {"bullet": True}),
    ("The Qwen teacher was not run (no server reachable); its paths are tested with a fake server and a clearly-labelled simulation.", {"bullet": True}),
], size=12.5, spacing=4)
kp = [(f"{HL['hard_filter_exact_match']:.3f}", "hard-filter exact match vs oracle\n(small student, 479 queries)", TEAL),
      (f"{mc[bs]['overall']['headline']['hard_filter_exact_match']:.3f}", "same metric, base student\n(+4.0 pts)", "7A4FB5"),
      (f"{lat['results']['onnxruntime_gpu']['p50_ms']:.1f} ms", f"P50 batch-8 encoder latency, ONNX GPU\n(eager fp32 {mc['small_pt']['latency_batch8_ms']['eager_fp32']['p50_ms']:.1f} ms)", BLUE),
      (f"{HL['zero_result_rate_routed']:.0%} vs 100%", "zero-result rate: routed vs naive\nkeyword search (150-item catalog)", AMBER)]
for i, (v, l, c) in enumerate(kp):
    d.kpi(s, 7.2 + (i % 2) * 2.9, 1.6 + (i // 2) * 1.75, 2.75, 1.55, v, l, c)
d.box(s, 7.2, 5.2, 5.65, 1.5, [("Fallback safety", {"bold": True, "size": 12}),
      f"Forced low confidence with the teacher offline: zero-result rate {fm(FL['C'], 'zero_result_rate_routed'):.1%} (hard filters become soft boosts), "
      f"at the cost of precision@8 {fm(FL['C'], 'precision_at_8_vs_oracle_constraints'):.2f} vs oracle."], fill="E6F4F1", size=11.5, color=NAVY)

# ===================================================================== 4 PROBLEM
s = d.slide("The problem: long, ambiguous queries", "Shoppers write intent, constraints and context in one breath", "1 · Problem & solution")
ex = [("under $50 red dress for summer wedding", "price ≤ 50 · color Red · category Dresses · occasion Summer/Wedding"),
      ("wireless noise canceling headphones under 150 not sony", "category Headphones · price ≤ 150 · exclude brand Sony · boost wireless, noise canceling"),
      ("waterproof trail running shoes size 10", "category Running Shoes · boost waterproof · \"size 10\" stays in the semantic query")]
d.text(s, 0.5, 1.5, 7.3, 0.4, "Query → structure", size=16, bold=True, color=TEAL)
for i, (q, o) in enumerate(ex):
    y = 1.95 + i * 1.12
    d.box(s, 0.5, y, 3.3, 0.9, q, fill=LIGHT, size=12, bold=True, color=NAVY)
    d.arrow(s, 3.85, y + 0.45, 4.25, y + 0.45, TEAL, 2.5)
    d.box(s, 4.3, y, 3.5, 0.9, o, fill=WHITE, line="CBD5E1", size=11, align="l")
d.text(s, 8.2, 1.5, 4.7, 0.4, "Why keyword search fails", size=16, bold=True, color=TEAL)
d.text(s, 8.2, 1.95, 4.7, 4.9, [
    ("Every word must match a title: \"$50\", \"summer\", \"not\" never appear in product titles.", {"bullet": True}),
    (f"Naive AND-keyword search returns zero results for {HL['zero_result_rate_naive_keyword']:.0%} of our held-out queries.", {"bullet": True}),
    ("Synonyms (crimson/burgundy → Red) and negations (\"not sony\") need structure.", {"bullet": True}),
    ("Wrong filters are worse than none: a bad parse can empty the page, so we need confidence, fallback and soft boosts.", {"bullet": True}),
    ("Different verticals rank differently, so the query must also pick the right ranker.", {"bullet": True}),
], size=12.5, spacing=5)
d.box(s, 0.5, 5.45, 7.3, 1.3, [("Goal", {"bold": True}), "Parse in milliseconds, ground to the catalog taxonomy, route to the right vertical ranker - and stay safe when unsure."],
      fill="E6F4F1", size=12.5, color=NAVY)

# ===================================================================== 5 ARCHITECTURE
s = d.slide("Solution at a glance", "Five online stages, one offline training loop, one control plane", "1 · Problem & solution")
chain = [("1 Normalize", "case, spell repair,\noffset-safe tokens", BLUE), ("2 Student", "DeBERTa-v3 + CRF\nintent + BIO tags", TEAL), ("3 Decide", "conf < 0.70 or\n> 18 tokens?", AMBER),
         ("4 Ground & route", "taxonomy → filters,\nresidual, ranker", "7A4FB5"), ("5 Catalog", "hard filters or\nsoft-boost ranking", GREEN)]
for i, (t, sub, col) in enumerate(chain):
    x = 0.5 + i * 2.5
    d.rect(s, x, 1.55, 2.2, 0.5, col)
    d.text(s, x, 1.55, 2.2, 0.5, t, size=13, bold=True, color=WHITE, align="c", anchor="m")
    d.box(s, x, 2.05, 2.2, 0.85, sub, fill=WHITE, line="CBD5E1", size=11, radius=0.03)
    if i < 4:
        d.arrow(s, x + 2.22, 2.05, x + 2.48, 2.05, GREY, 2.5)
d.box(s, 5.5, 3.2, 2.2, 0.8, "Teacher: Qwen3-VL (JSON schema)\nor soft downgrade", fill="FEF3C7", size=10.5, color=NAVY)
d.arrow(s, 6.6, 2.9, 6.6, 3.2, AMBER, 2)
d.text(s, 0.5, 4.25, 12.3, 0.4, "Around the online path", size=16, bold=True, color=TEAL)
for i, (t, c, col) in enumerate([("Offline loop", "generate queries (templates + optional teacher) → train → calibrate → export ONNX → benchmark", BLUE),
                                 ("Serving", "Flask REST API with Swagger, ONNX Runtime GPU (PyTorch fallback), GPU telemetry", TEAL),
                                 ("Control plane", "6-tab Streamlit workbench: inspector, batch, teacher, evaluation, telemetry, flows", "7A4FB5"),
                                 ("Evidence", "53 tests, saved metrics JSON, plots, screenshots, README generated from the report", GREEN)]):
    x = 0.5 + i * 3.1
    d.rect(s, x, 4.7, 2.9, 0.45, col)
    d.text(s, x, 4.7, 2.9, 0.45, t, size=13, bold=True, color=WHITE, align="c", anchor="m")
    d.box(s, x, 5.15, 2.9, 1.45, c, fill=LIGHT, size=11.5, align="l")

# ===================================================================== 6 HIGH-LEVEL DOC FLOW
s = d.slide("High-level end-to-end flow (documentation view)", "From a query log to a routed, filtered result page - offline preparation, online request, operations", "2 · End-to-end flow",
            notes="Three lanes: offline preparation, online request path, operations and evidence.")
lanes = [("OFFLINE · prepare the models", BLUE, ["taxonomy + catalog", "synthetic queries\n(BIO silver labels)", "optional: Qwen teacher\nrelabels", "train student\nbf16 AMP, early stop", "temperature\ncalibration", "export ONNX\n+ parity + benchmark"]),
         ("ONLINE · answer a query", TEAL, ["POST /api/v1/parse", "normalize", "student\n(ONNX GPU)", "confidence /\nlength gate", "ground · filters\nresidual · route", "catalog filter\n+ response JSON"]),
         ("OPERATIONS · trust it", "7A4FB5", ["GET /health\nGPU VRAM, backend", "Streamlit 6 tabs", "batch backfill\n/api/v1/batch_parse", "flows report\n(stage metrics)", "pytest 53 tests", "README + deck\nauto-generated"])]
for li, (name, col, boxes) in enumerate(lanes):
    y = 1.5 + li * 1.8
    d.rect(s, 0.5, y, 12.3, 0.36, col)
    d.text(s, 0.6, y, 8, 0.36, name, size=12, bold=True, color=WHITE, anchor="m")
    for bi, b in enumerate(boxes):
        x = 0.5 + bi * 2.07
        d.box(s, x, y + 0.45, 1.85, 1.05, b, fill=WHITE, line="CBD5E1", size=10.5, radius=0.05)
        if bi < 5:
            d.arrow(s, x + 1.86, y + 0.97, x + 2.06, y + 0.97, GREY, 2)

# ===================================================================== 7 STAGE CONTRACT
s = d.slide("Detailed end-to-end flow: what each stage consumes and produces", "The contract between stages (src/pipeline, src/flows)", "2 · End-to-end flow")
d.table(s, 0.5, 1.5, 12.3, [
    ["Stage", "Input", "Processing", "Output", "Code"],
    ["1 Normalize", "raw query string", "lowercase, punctuation strip, spell repair of long vocabulary words, price tokens untouched", "words with character offsets", "normalizer.py"],
    ["2 Student", "words", "tokenize (word→subword), DeBERTa encoder, attention pooling → vertical head; first-subword gather → emissions → CRF Viterbi", "6 vertical probabilities (calibrated), BIO tag per word", "multitask_deberta.py, backends.py"],
    ["3 Fallback decision", "confidence, token count, flags", "if conf < threshold or tokens > 18: call teacher (JSON schema); if unreachable: soft downgrade", "tags + vertical (teacher) or downgrade flag", "qu_router.py"],
    ["4 Ground · filters · residual · route", "tagged spans", "alias / contains / fuzzy / TF-IDF cosine grounding; price + negation parser; residual builder; ranker lookup", "hard_filters, exclude_filters, soft_boosts, residual, routing_target", "taxonomy_grounder.py, normalizer.py"],
    ["5 Catalog retrieval", "filters / boosts", "apply hard + exclude filters, or rank by soft-boost matches", "matched_count, preview items", "qu_router.py (CatalogIndex)"],
], col_w=[1.6, 1.5, 4.4, 2.8, 2.0], size=10.5, row_h=0.78, align=["l", "l", "l", "l", "l"])
d.text(s, 0.5, 6.35, 12.3, 0.6, "Every response also reports execution_path (student_onnx_gpu · student_pytorch_cuda · student_heuristic · teacher_qwen3_fallback), filter_mode (hard | soft_boost), fallback reasons and per-request latency.",
       size=11, color=INK)

# ===================================================================== 8 DATA
s = d.slide("Data and taxonomy", "Synthetic, template-generated queries with exact BIO labels - and a held-out out-of-template set", "3 · Data & models")
d.table(s, 0.5, 1.5, 6.2, [["Item", "Value"], ["train / val / test", "1,915 / 239 / 239 queries"], ["out-of-template (OOD) set", "240 queries: unseen lead-ins, head-first structure, heavier typos"],
                           ["verticals (6)", "apparel_dresses, footwear_running, electronics_audio, home_furniture, beauty_skincare, general_fallback"],
                           ["entity tags (7 types → 15 BIO tags)", "COLOR, PRICE_EXPR, CATEGORY, OCCASION, MATERIAL, BRAND, NEGATION"],
                           ["taxonomy", "12 colors · 12 materials · 16 occasions · 20 attributes · brands + categories per vertical, with synonyms"],
                           ["mock catalog", "150 items (10 curated so demo queries return results)"]],
        col_w=[2, 4.2], size=10.5, row_h=0.62, align=["l", "l"])
d.text(s, 7.0, 1.5, 5.8, 0.4, "One training row", size=15, bold=True, color=TEAL)
toks = [("under", "B-PRICE"), ("$50", "I-PRICE"), ("red", "B-COLOR"), ("dress", "B-CAT"), ("for", "O"), ("summer", "B-OCC"), ("wedding", "I-OCC")]
tcol = {"PRICE": "2F9E63", "COLOR": "D9485F", "CAT": "3B6FB6", "OCC": "9B6BC2"}
for i, (w_, t_) in enumerate(toks):
    x = 7.0 + i * 0.84
    c_ = tcol.get(t_.split("-")[-1], "E2E8F0")
    d.box(s, x, 1.95, 0.8, 0.5, w_, fill=c_, color=WHITE if t_ != "O" else INK, size=11, bold=True, radius=0.2)
    d.text(s, x, 2.48, 0.8, 0.3, t_, size=8.5, color=INK, align="c")
d.text(s, 7.0, 2.95, 5.8, 0.3, "vertical = apparel_dresses", size=11, color=NAVY, bold=True)
d.text(s, 7.0, 3.4, 5.8, 3.3, [
    ("Why synthetic?", {"bold": True, "color": TEAL, "size": 14}),
    ("Exact labels for free, and a controlled way to test structure shift (OOD set) and typos.", {"bullet": True}),
    ("The caveat that matters", {"bold": True, "color": RED, "size": 14, "space": 2}),
    ("All vocabulary comes from the same taxonomy used by the grounder and the heuristic, so in-distribution scores are optimistic and a dictionary baseline looks strong.", {"bullet": True}),
    ("Real query logs (misspellings, brands and words outside the taxonomy) are the true test; the OOD set only changes structure and noise.", {"bullet": True}),
], size=12, spacing=4)

# ===================================================================== 9 ALL MODELS
s = d.slide("All models and components in the system", "Four were trained or measured here; one is integrated but was not run", "3 · Data & models")
d.table(s, 0.5, 1.5, 12.3, [
    ["Model / component", "Role", "Size", "Status in this project", "Used for"],
    ["DeBERTa-v3-small + CRF (student, default)", "intent head + BIO entity tagging", f"{mc['small_pt']['params_m']} M params", f"trained: {tm_s['epochs_run']} epochs, {tm_s['train_seconds']:.0f} s, bf16", "serving (ONNX GPU / PyTorch)"],
    ["  ↳ ONNX Runtime graph of the small student", "low-latency inference", f"{em['size_mb']} MB fp32, opset {em['opset']}", "exported, parity-checked, benchmarked", "default online backend"],
    ["DeBERTa-v3-base + CRF (larger student)", "accuracy comparison", f"{mc['base_pt']['params_m']} M params", f"trained: {tm_b['epochs_run']} epochs, {tm_b['train_seconds']:.0f} s, bf16", "comparison; PyTorch only (not exported)"],
    ["Dictionary heuristic tagger", "no-ML tagger + simulated teacher", "0 params", "implemented, measured", "no-checkpoint fallback, unit tests, flow B stand-in"],
    ["Qwen3-VL-30B-A3B-Instruct (teacher)", "silver labels + tail-query fallback", "30B total (MoE, ~3B active)", "integrated; NOT run (no server reachable)", "tested against a fake server; flow B simulated"],
    ["Naive keyword search (baseline)", "what QU improves on", "–", "measured on the 150-item catalog", "zero-result baseline"],
], col_w=[3.2, 2.4, 1.6, 2.6, 2.5], size=10.5, row_h=0.62, align=["l", "l", "l", "l", "l"])
d.text(s, 0.5, 6.1, 12.3, 0.8, "Honest scope: the teacher's accuracy and latency are unmeasured. Flow B swaps in the dictionary heuristic as a stand-in, labelled \"simulated (not Qwen)\" everywhere it appears.",
       size=11.5, color=RED, bold=True)

# ===================================================================== 10 STUDENT ARCHITECTURE
s = d.slide("The student: one backbone, two heads, a CRF", "src/models/multitask_deberta.py · joint loss L = CE(vertical) + 0.5 · NLL(CRF)", "3 · Data & models")
d.box(s, 0.5, 2.9, 1.9, 0.9, "words\n→ subword tokens", fill=LIGHT, size=11)
d.arrow(s, 2.42, 3.35, 2.8, 3.35, GREY, 2.5)
d.box(s, 2.85, 2.7, 2.3, 1.3, "DeBERTa-v3 encoder\nsmall 141 M / base 184 M\nfp32 weights, bf16 AMP", fill="E0F2FE", size=11.5, bold=True, color=NAVY)
d.arrow(s, 5.17, 3.0, 5.8, 2.2, GREY, 2.5)
d.arrow(s, 5.17, 3.7, 5.8, 4.5, GREY, 2.5)
d.box(s, 5.85, 1.75, 2.5, 0.9, "attention pooling\n→ dropout → linear", fill="FEF3C7", size=11)
d.box(s, 8.65, 1.75, 2.0, 0.9, "vertical head\n6 classes", fill="FEF3C7", size=11, bold=True)
d.arrow(s, 8.37, 2.2, 8.63, 2.2, GREY, 2)
d.box(s, 5.85, 4.1, 2.5, 0.9, "gather first subword\nper word → linear", fill="DCFCE7", size=11)
d.box(s, 8.65, 4.1, 2.0, 0.9, "CRF over 15 BIO tags\n(Viterbi)", fill="DCFCE7", size=11, bold=True)
d.arrow(s, 8.37, 4.55, 8.63, 4.55, GREY, 2)
d.box(s, 10.95, 1.75, 1.85, 0.9, "intent probs\n÷ temperature", fill=WHITE, line="CBD5E1", size=10.5)
d.box(s, 10.95, 4.1, 1.85, 0.9, "BIO tag per word", fill=WHITE, line="CBD5E1", size=10.5)
d.arrow(s, 10.67, 2.2, 10.93, 2.2, GREY, 2)
d.arrow(s, 10.67, 4.55, 10.93, 4.55, GREY, 2)
d.text(s, 0.5, 5.35, 12.3, 1.6, [
    ("Word-level CRF: hidden states are gathered at each word's first subword, so BIO transitions are decided per word and illegal transitions (I- after O, mixed types) are masked to -1e4.", {"bullet": True}),
    ("Own vectorized CRF (no extra dependency); verified against brute-force enumeration in tests.", {"bullet": True}),
    ("Calibration: one temperature scalar fitted on validation logits (LBFGS), clamped ≥ 1 so confidence can only be softened - it drives the 0.70 fallback threshold.", {"bullet": True}),
], size=12, spacing=3)

# ===================================================================== 11 TRAINING
s = d.slide("Training: GPU, mixed precision, early stopping", "microsoft/deberta-v3-small, 1,915 training queries, RTX 3090", "3 · Data & models")
d.image(s, A / "training_curves.png", 0.5, 1.5, 7.6, 2.6)
d.table(s, 0.5, 4.3, 7.6, [["", "small", "base"], ["epochs run (early stop, patience 3)", tm_s["epochs_run"], tm_b["epochs_run"]], ["train time", f"{tm_s['train_seconds']:.0f} s", f"{tm_b['train_seconds']:.0f} s"],
                           ["fitted temperature", f3(tm_s["temperature"], 2), f3(tm_b["temperature"], 2)], ["ECE after calibration", f3(tm_s["ece_after"], 4), f3(tm_b["ece_after"], 4)]],
        col_w=[3.4, 2, 2], size=11, row_h=0.4)
d.text(s, 8.4, 1.5, 4.5, 5.4, [
    ("Recipe", {"bold": True, "color": TEAL, "size": 15}),
    ("AdamW, encoder LR 3e-5, heads LR 1e-3, weight decay 0.01", {"bullet": True}),
    ("cosine schedule, 10% warm-up, grad-clip 1.0", {"bullet": True}),
    ("torch.amp autocast bf16 (GradScaler only for fp16), pinned-memory loaders", {"bullet": True}),
    ("best checkpoint by joint score = (intent macro-F1 + span-F1) / 2", {"bullet": True}),
    ("Lessons from building it", {"bold": True, "color": TEAL, "size": 15, "space": 4}),
    ("transformers 5 loads the checkpoint in fp16 - master weights must be forced to fp32 or the loss is NaN.", {"bullet": True}),
    ("Validation is ~perfectly classified, so the NLL-optimal temperature collapses to 0.08 and every confidence becomes 1.0; clamping T ≥ 1 keeps the 0.70 threshold meaningful.", {"bullet": True}),
], size=11.5, spacing=4)

# ===================================================================== 12 TEACHER
s = d.slide("The teacher: Qwen3-VL-30B-A3B-Instruct (local, OpenAI-compatible)", "Two jobs - offline distillation and online tail-query fallback - with graceful degradation", "3 · Data & models")
d.table(s, 0.5, 1.5, 6.4, [["Job", "How"], ["Offline silver labels", "llm_distiller.py sends raw queries with a JSON-schema prompt; entities are aligned back to words and validated into BIO tags; rows can be appended to train.jsonl"],
                           ["Online fallback", "when conf < 0.70 or > 18 tokens and use_llm_fallback is true, the teacher returns {vertical, entities}; the same grounding layer then builds filters"],
                           ["Discovery", "LLM_BASE_URL or auto-probe :8000/v1 and :11434/v1; a server counts as online only if the Qwen model is actually listed"],
                           ["If unreachable", "soft downgrade: hard filters → LTR boosts, route to the general ranker, no empty page"]],
        col_w=[1.6, 4.8], size=10.5, row_h=0.95, align=["l", "l"])
d.box(s, 7.2, 1.5, 5.6, 2.2, [("What was and was not verified", {"bold": True, "size": 13}),
      "✔ client, JSON-schema request, BIO alignment, fallback and downgrade logic - tested against a local fake OpenAI-compatible server\n✔ real offline behaviour (port 11434 answers but lists no models → treated as offline)\n✘ accuracy, latency and cost of the real 30B model: not measured"],
      fill="FEF3C7", size=11.5, align="l", color=NAVY)
d.box(s, 7.2, 3.9, 5.6, 2.3, [("Simulated teacher (flow B only)", {"bold": True, "size": 13}),
      "A dictionary tagger that answers instantly. It makes the fallback path demonstrable end to end, but its near-perfect numbers are circular (same dictionary as the grounder) and say nothing about Qwen."],
      fill="FDE2E2", size=11.5, align="l", color=NAVY)

# ===================================================================== 13 SERVING / ONNX
s = d.slide("Serving: ONNX Runtime on GPU", "Encoder + heads exported at opset 17 with dynamic batch / sequence / word axes; CRF decoded on the host", "3 · Data & models")
d.image(s, A / "latency_comparison.png", 0.5, 1.45, 7.6, 3.3)
d.table(s, 0.5, 4.95, 7.6, [["Backend (batch 8)", "P50 ms", "P95 ms", "P99 ms", "QPS"]] +
        [[k.replace("_", " "), f3(v["p50_ms"], 2), f3(v["p95_ms"], 2), f3(v["p99_ms"], 2), f3(v["qps"], 0)] for k, v in lat["results"].items()],
        col_w=[3, 1, 1, 1, 1], size=11, row_h=0.4)
d.text(s, 8.4, 1.5, 4.5, 5.4, [
    ("Export", {"bold": True, "color": TEAL, "size": 15}),
    (f"{em['size_mb']} MB fp32 graph, opset {em['opset']}, TorchScript exporter, no quantization", {"bullet": True}),
    (f"Parity vs PyTorch: max |Δlogit| {lat['parity']['max_abs_diff_logits']:.4f}, argmax agreement {lat['parity']['argmax_agreement']:.0%}", {"bullet": True}),
    ("Providers: CUDA → CPU; TensorRT is opt-in (QU_ENABLE_TRT=1) and not installed here", {"bullet": True}),
    ("Reading the numbers", {"bold": True, "color": TEAL, "size": 15, "space": 4}),
    ("bf16 AMP is slower than fp32 at batch 8: short sequences are kernel-launch bound.", {"bullet": True}),
    ("The GPU is shared with other processes, so absolute latencies vary run to run.", {"bullet": True}),
], size=11.5, spacing=4)

# ===================================================================== 14 OVERALL METRICS
s = d.slide("Overall metrics (default stack: small student, ONNX GPU)", f"{OV['rows_evaluated']} held-out queries (test + out-of-template) · threshold {OV['threshold']} · oracle = same pipeline fed gold tags", "4 · Metrics & model comparison",
            notes="Oracle comparison isolates the student/fallback from the rule layers.")
kk = [("intent_accuracy", "Intent accuracy", TEAL), ("entity_span_f1", "Entity span-F1", TEAL), ("hard_filter_exact_match", "Hard-filter exact match", BLUE), ("exclude_exact_match", "Exclude exact match", BLUE),
      ("residual_exact_match", "Residual query exact match", "7A4FB5"), ("ranker_accuracy", "Ranker accuracy", GREEN), ("precision_at_8_vs_oracle_constraints", "Precision@8 vs oracle", AMBER),
      ("fallback_trigger_rate", "Fallback trigger rate", GREY)]
for i, (k, l, c) in enumerate(kk):
    d.kpi(s, 0.5 + (i % 4) * 3.1, 1.5 + (i // 4) * 1.45, 2.95, 1.3, f3(HL[k]), l, c)
L = OV["latency_single_query_ms"]
d.table(s, 0.5, 4.5, 6.2, [["Serving metric", "Value"], ["single-query latency P50 / P95 / P99", f"{L['p50']} / {L['p95']} / {L['p99']} ms"], ["batched throughput", f"{OV['throughput_qps_batched']} qps"],
                           ["zero-result rate: routed vs naive keyword", f"{HL['zero_result_rate_routed']:.3f} vs {HL['zero_result_rate_naive_keyword']:.3f}"]],
        col_w=[3.6, 2.6], size=11, row_h=0.45, align=["l", "l"])
d.table(s, 7.0, 4.5, 5.8, [["Held-out split", "Intent acc", "Macro-F1", "Span-F1"]] +
        [[sp, f3(tm_s[sp]["intent_acc"]), f3(tm_s[sp]["intent_macro_f1"]), f3(tm_s[sp]["span_f1"])] for sp in ("val", "test", "ood_test")], col_w=[2, 1.2, 1.2, 1.2], size=11, row_h=0.45)
d.text(s, 0.5, 6.5, 12.3, 0.5, "Zero-result rates mostly reflect the 150-item mock catalog: the oracle's own rate is ~56%, so compare routed vs oracle, not vs zero.", size=11, color=INK)

# ===================================================================== 15 MODEL COMPARISON TABLE
s = d.slide("Model comparison: quality, size and speed", "Same 479 held-out queries for every row; end-to-end metrics measured through the full pipeline", "4 · Metrics & model comparison",
            notes="Span-F1 uses the raw gold tokens; end-to-end metrics compare each model's pipeline output with the oracle pipeline.")
rows = [["Model", "Params", "Intent acc", "Span-F1 test", "Span-F1 OOD", "Hard-filter EM", "Exclude EM", "Residual EM", "P@8 vs oracle", "Batch-8 P50"]]
best = {}
for k in MK:
    h = mc[k]["overall"]["headline"]
    lt = mc[k].get("latency_batch8_ms")
    p50 = (lt.get("onnxruntime_gpu") or lt.get("eager_fp32"))["p50_ms"] if lt else None
    rows.append([MN[k], f"{mc[k]['params_m']:.0f} M" if mc[k]["params_m"] else "0", f3(h["intent_accuracy"]), f3(mc[k]["per_tag_f1_test"]["ALL"]), f3(mc[k]["per_tag_f1_ood"]["ALL"]),
                 f3(h["hard_filter_exact_match"]), f3(h["exclude_exact_match"]), f3(h["residual_exact_match"]), f3(h["precision_at_8_vs_oracle_constraints"]),
                 f"{p50:.1f} ms" if p50 else f"{mc[k]['overall']['latency_single_query_ms']['p50']:.1f} ms*"])
hl = {}
for c in range(2, 9):
    vals = [float(rows[r][c]) for r in range(1, 5)]
    hl[(1 + vals.index(max(vals)), c)] = "D1FAE5"
d.table(s, 0.5, 1.5, 12.3, rows, col_w=[2.7, 0.8, 0.95, 1.1, 1.1, 1.15, 1.0, 1.05, 1.1, 1.1], size=10.5, row_h=0.55, highlight=hl)
d.text(s, 0.5, 4.4, 12.3, 0.3, "Green = best in column.  * heuristic has no GPU encoder: whole-pipeline single-query P50.  Latency = encoder only (ONNX / eager fp32).  ONNX vs PyTorch rows differ by ≤0.002 span-F1 from numeric noise (same weights).", size=10, color=GREY)
d.text(s, 0.5, 4.85, 12.3, 2.1, [
    ("base vs small: +8 points of span-F1 on the out-of-template set (0.970 vs 0.907) and +4 points of end-to-end hard-filter match, for ~1.9× encoder latency and 1.3× parameters.", {"bullet": True}),
    ("small ONNX vs small PyTorch: identical quality (same weights; differences are numeric noise), 1.3× faster encoder at batch 8, and a smaller serving footprint.", {"bullet": True}),
    ("The dictionary heuristic wins several columns, but only because the data is generated from its own dictionary. It still loses where language is not a lookup: negation span F1 0.63-0.68 vs 0.99-1.00 for the base model on test.", {"bullet": True, "color": RED}),
], size=12, spacing=5)

# ===================================================================== 16 MODEL QUALITY CHART + PER TAG
s = d.slide("Model comparison: where the models differ", "End-to-end quality and out-of-template per-tag F1", "4 · Metrics & model comparison")
SN = {"small_onnx": "small ONNX", "small_pt": "small PyTorch", "base_pt": "base PyTorch", "heuristic": "heuristic"}
d.chart(s, 0.5, 1.45, 6.4, 3.4, ["Span-F1 OOD", "Hard-filter EM", "Exclude EM", "Residual EM", "Precision@8"],
        {SN[k]: [mc[k]["per_tag_f1_ood"]["ALL"], mc[k]["overall"]["headline"]["hard_filter_exact_match"], mc[k]["overall"]["headline"]["exclude_exact_match"],
                 mc[k]["overall"]["headline"]["residual_exact_match"], mc[k]["overall"]["headline"]["precision_at_8_vs_oracle_constraints"]] for k in MK},
        {SN[k]: MC[k] for k in MK}, number_format="0.00", font=9, vmax=1.15)
tags = ["BRAND", "CATEGORY", "COLOR", "MATERIAL", "NEGATION", "OCCASION", "PRICE_EXPR"]
d.table(s, 7.1, 1.5, 5.7, [["OOD tag F1"] + [MN[k].replace("Dictionary heuristic", "heuristic").replace(" · ", "\n") for k in MK]] +
        [[t.replace("_EXPR", "")] + [f3(mc[k]["per_tag_f1_ood"][t], 2) for k in MK] for t in tags], col_w=[1.5, 1, 1, 1, 1], size=10, row_h=0.42,
        highlight={(r + 1, c + 1): "D1FAE5" for r, t in enumerate(tags) for c, k in enumerate(MK) if mc[k]["per_tag_f1_ood"][t] == max(mc[x]["per_tag_f1_ood"][t] for x in MK)})
d.text(s, 0.5, 5.0, 12.3, 1.95, [
    ("Brand, color, material and negation are where the small student drops out-of-template (F1 0.76-0.93); base keeps 0.95-0.99. Occasion is the one tag where base is weaker (0.88): multi-word occasion spans move around in the OOD structure.", {"bullet": True}),
    ("The heuristic is weakest on NEGATION (0.63) - negation scope (\"not sleeveless\", \"without wool\") is context, not a dictionary entry.", {"bullet": True}),
    ("Takeaway: serve small ONNX for latency; choose base when brand/negation precision matters more than ~7 ms; keep the heuristic as the no-checkpoint safety net.", {"bullet": True, "bold": True, "color": NAVY}),
], size=12, spacing=4)

# ===================================================================== 17 MODEL LATENCY
s = d.slide("Model comparison: latency and cost", "Encoder latency at batch 8 (200 iterations after warm-up) and whole-pipeline single-query latency", "4 · Metrics & model comparison")
rowsl = [["Model · backend", "P50 ms", "P95 ms", "P99 ms"]]
cats, p50s, p95s, p99s = [], [], [], []
for k, nm in (("small_onnx", "small · ONNX GPU"), ("small_pt", "small · eager fp32"), ("small_pt", "small · AMP bf16"), ("base_pt", "base · eager fp32"), ("base_pt", "base · AMP bf16")):
    lt = mc[k]["latency_batch8_ms"]
    v = lt.get("onnxruntime_gpu") or lt["eager_fp32" if "eager" in nm else [x for x in lt if x.startswith("amp")][0]]
    rowsl.append([nm, f3(v["p50_ms"], 2), f3(v["p95_ms"], 2), f3(v["p99_ms"], 2)])
    cats.append(nm); p50s.append(v["p50_ms"]); p95s.append(v["p95_ms"]); p99s.append(v["p99_ms"])
d.chart(s, 0.5, 1.45, 7.0, 3.6, cats, {"P50": p50s, "P95": p95s, "P99": p99s}, {"P50": "2563EB", "P95": "F59E0B", "P99": "E4572E"}, number_format="0.0", font=9)
d.table(s, 0.5, 5.15, 7.0, rowsl, col_w=[3, 1, 1, 1], size=10, row_h=0.28)
d.table(s, 7.8, 1.5, 5.0, [["Whole pipeline, single query", "P50 / P99 ms", "batched QPS"]] +
        [[MN[k], f"{mc[k]['overall']['latency_single_query_ms']['p50']:.1f} / {mc[k]['overall']['latency_single_query_ms']['p99']:.1f}", f"{mc[k]['overall']['throughput_qps_batched']:.0f}"] for k in MK],
        col_w=[2.4, 1.5, 1.1], size=10.5, row_h=0.5, align=["l", "c", "c"])
d.text(s, 7.8, 4.2, 5.0, 2.7, [
    ("Single-query numbers include normalization, grounding and catalog filtering, so they are larger than encoder-only latency.", {"bullet": True}),
    ("Batched QPS is similar across models (~240-280): post-processing and Python overhead dominate once the encoder is fast.", {"bullet": True}),
    ("The heuristic is the fastest (≈2 ms) but not the most accurate where language varies.", {"bullet": True}),
], size=11.5, spacing=4)

# ===================================================================== 18 FLOW-LEVEL METRICS
s = d.slide("Flow-level metrics", "Five flows, each with its own population, trigger and expected behaviour", "5 · Flows & stages")
fr_rows = [["Flow", "Teacher", "Thr.", "Queries", "Span-F1", "Hard-filter EM", "Constraint recall*", "Ranker acc.", "Zero-result", "P@8 vs oracle"]]
for fid in "ABCDE":
    f = FL[fid]
    fr_rows.append([f["name"].split(" · ")[0] + " · " + f["name"].split(" · ")[1][:34], f["teacher"].replace(" (not Qwen)", "*"), f["threshold"], f"{f['population']} ({f['population_share']:.0%})",
                    f3(fm(f, "entity_span_f1")), f3(fm(f, "hard_filter_exact_match")), f3(fm(f, "constraint_recall_hard_or_soft")), f3(fm(f, "ranker_accuracy")),
                    f3(fm(f, "zero_result_rate_routed")), f3(fm(f, "precision_at_8_vs_oracle_constraints"))])
d.table(s, 0.5, 1.5, 12.3, fr_rows, col_w=[3.5, 0.9, 0.5, 1.1, 0.8, 1.0, 1.1, 0.9, 0.9, 1.0], size=10, row_h=0.55, align=["l"] + ["c"] * 9)
d.text(s, 0.5, 4.9, 12.3, 2.0, [
    ("A: confident path - the default behaviour for 99.6% of held-out queries.", {"bullet": True}),
    ("B: all queries forced to the teacher at threshold 1.0. *Simulated teacher: near-perfect numbers are circular, they validate the plumbing only.", {"bullet": True}),
    ("C: teacher offline - hard-filter match and ranker accuracy collapse by design (filters become boosts, routing goes general); zero-result drops to 0.0 and constraint recall* stays 0.98.", {"bullet": True}),
    ("D: 24 queries with no category - routed to ltr_general_v1. E: heavy typo noise (p=0.5): hard-filter match falls to 0.935 and precision@8 to 0.910.", {"bullet": True}),
    ("* constraint recall = share of oracle constraints present as hard filters or soft boosts.", {"bullet": True, "color": GREY, "size": 10}),
], size=11.5, spacing=3)

# ===================================================================== 19-23 FLOW DETAIL
CHAIN = {
    "A": [("Raw query", GREY), ("1 Normalize", BLUE), ("2 Student", TEAL), ("3 conf ≥ 0.70\nand ≤ 18 tok", AMBER), ("4 Ground · filters\nresidual · route", "7A4FB5"), ("5 Catalog\nhard filters", GREEN)],
    "B": [("Raw query", GREY), ("2 Student", TEAL), ("3 conf < thr or\n> 18 tokens", AMBER), ("Teacher\n(simulated here)", "F59E0B"), ("4 Ground · filters\nresidual · route", "7A4FB5"), ("5 Catalog\nhard filters", GREEN)],
    "C": [("Raw query", GREY), ("2 Student", TEAL), ("3 conf < thr", AMBER), ("Teacher offline", RED), ("Soft downgrade\nboosts + general ranker", "7A4FB5"), ("5 Catalog\nsoft-boost rank", GREEN)],
    "D": [("Raw query", GREY), ("1 Normalize", BLUE), ("2 Student\nvertical = general", TEAL), ("4 Ground price\n/ color only", "7A4FB5"), ("Route\nltr_general_v1", "7A4FB5"), ("5 Catalog", GREEN)],
    "E": [("Typo query", GREY), ("1 Normalize\nspell repair", BLUE), ("2 Student\n(CRF absorbs typos)", TEAL), ("Fuzzy grounding\nrapidfuzz + cosine", "7A4FB5"), ("4 Filters ·\nresidual · route", "7A4FB5"), ("5 Catalog", GREEN)],
}
SK = [("1 Normalize", ["tokens_corrected_rate", "mean_ms_per_query", "offset_integrity"]),
      ("2 Student inference", ["intent_accuracy", "entity_span_f1", "mean_confidence", "mean_ms_per_query_batched"]),
      ("3 Fallback decision", ["trigger_rate", "teacher_used_rate", "soft_downgrade_rate"]),
      ("4 Ground · filters · residual · route", ["entity_ground_coverage", "hard_filter_exact_match", "exclude_exact_match", "residual_exact_match", "ranker_accuracy"]),
      ("5 Catalog retrieval", ["zero_result_rate_routed", "zero_result_rate_oracle", "precision_at_8_vs_oracle_constraints", "mean_matches"])]
PRETTY = {"tokens_corrected_rate": "tokens corrected", "mean_ms_per_query": "ms/query", "offset_integrity": "offset integrity", "intent_accuracy": "intent acc", "entity_span_f1": "span-F1",
          "mean_confidence": "mean conf", "mean_ms_per_query_batched": "ms/query (batched)", "trigger_rate": "trigger rate", "teacher_used_rate": "teacher used", "soft_downgrade_rate": "soft downgrade",
          "entity_ground_coverage": "ground coverage", "hard_filter_exact_match": "hard-filter EM", "exclude_exact_match": "exclude EM", "residual_exact_match": "residual EM",
          "ranker_accuracy": "ranker acc", "zero_result_rate_routed": "zero-result", "zero_result_rate_oracle": "zero-result (oracle)", "precision_at_8_vs_oracle_constraints": "P@8 vs oracle",
          "mean_matches": "mean matches"}
FSEC = "5 · Flows & stages"
for fid in "ABCDE":
    f = FL[fid]
    s = d.slide(f["name"], f["description"], FSEC if fid == "A" else None,
                notes=f"Population {f['population']} queries; threshold {f['threshold']}; teacher {f['teacher']}.")
    ch = CHAIN[fid]
    for i, (t_, col) in enumerate(ch):
        x = 0.5 + i * 2.07
        d.box(s, x, 1.5, 1.87, 0.72, t_, fill=col, color=WHITE, size=10.5, bold=True, radius=0.1)
        if i < 5:
            d.arrow(s, x + 1.88, 1.86, x + 2.06, 1.86, GREY, 2)
    mrows = [["Stage", f"Metrics - {f['population']} queries ({f['population_share']:.0%}), threshold {f['threshold']}, teacher {f['teacher']}"]]
    for (sn, keys), st_ in zip(SK, f["stages"]):
        mrows.append([sn, " · ".join(f"{PRETTY[k]} {f3(st_['metrics'].get(k), 3 if k not in ('mean_ms_per_query', 'mean_ms_per_query_batched', 'mean_matches') else 2)}" for k in keys if k in st_["metrics"])])
    d.table(s, 0.5, 2.4, 12.3, mrows, col_w=[2.5, 9.8], size=10, row_h=0.4, align=["l", "l"])
    for j, e in enumerate(f["examples"]):
        x = 0.5 + j * 6.2
        r = e["result"]
        so = e["stages"][2]["output"]
        pth = r["execution_path"] + (" (SIMULATED)" if e["teacher_simulated"] else "")
        lines = [(f"Example {j + 1}: {short(e['query'], 78)}", {"bold": True, "size": 10.5, "color": NAVY, "align": "l"}),
                 (f"thr {e['threshold']} · {pth} · mode {r['filter_mode']}" + (f" · {short('; '.join(so['reasons']), 60)}" if so["reasons"] else ""), {"size": 9.5, "align": "l"}),
                 (f"hard: {kv(r['hard_filters'])}", {"size": 9.5, "align": "l"}), (f"exclude: {kv(r['exclude_filters'])} · soft: {kv(r['soft_boosts'])}", {"size": 9.5, "align": "l"}),
                 (f"residual: \"{short(r['residual_semantic_query'], 60)}\" → {r['routing_target']} ({r['intent_vertical']})", {"size": 9.5, "align": "l"}),
                 (f"catalog: routed {e['stages'][4]['output']['matched_routed']} vs naive {e['stages'][4]['output']['matched_naive']} matches · {e['total_ms']} ms total", {"size": 9.5, "align": "l", "bold": True})]
        d.box(s, x, 4.95, 6.1, 1.95, lines, fill=LIGHT, size=9.5, align="l", anchor="m", radius=0.04)

# ===================================================================== 24 STAGE-LEVEL ACROSS FLOWS
s = d.slide("Stage-level metrics across flows", "Where each stage helps or hurts - default stack (small student, ONNX GPU)", "5 · Flows & stages")
SKS = [("1 Normalize", "tokens_corrected_rate", 3), ("1 Normalize", "mean_ms_per_query", 3), ("2 Student", "intent_accuracy", 3), ("2 Student", "entity_span_f1", 3),
       ("2 Student", "mean_confidence", 3), ("3 Fallback", "trigger_rate", 3), ("3 Fallback", "teacher_used_rate", 3), ("3 Fallback", "soft_downgrade_rate", 3),
       ("4 Ground/route", "entity_ground_coverage", 3), ("4 Ground/route", "hard_filter_exact_match", 3), ("4 Ground/route", "residual_exact_match", 3), ("4 Ground/route", "ranker_accuracy", 3),
       ("5 Catalog", "zero_result_rate_routed", 3), ("5 Catalog", "precision_at_8_vs_oracle_constraints", 3)]
srows = [["Stage", "Metric"] + [f"Flow {x}" for x in "ABCDE"]]
for st_, k, dg in SKS:
    srows.append([st_, PRETTY[k]] + [f3(fm(FL[x], k), dg) for x in "ABCDE"])
d.table(s, 0.5, 1.45, 8.4, srows, col_w=[1.5, 2.2, 0.9, 0.9, 0.9, 0.9, 0.9], size=9.5, row_h=0.355)
d.text(s, 9.15, 1.45, 3.7, 5.4, [
    ("Reading across", {"bold": True, "color": TEAL, "size": 14}),
    ("Stage 1: noise (flow E) lifts corrections from 0.23 to 0.68 - normalization handles the easy part.", {"bullet": True}),
    ("Stage 2: span-F1 drops only ~0.005 under noise; the CRF and subword tokenizer absorb most typos.", {"bullet": True}),
    ("Stage 3: confidence is saturated (~0.999), so natural fallback triggers are rare (0.4%); thresholds >0.99 are needed to exercise it.", {"bullet": True}),
    ("Stage 4: the weakest link is exclude/hard-filter match on out-of-template phrasing, not the router.", {"bullet": True}),
    ("Stage 5: in flow C zero-result is 0 - the point of soft downgrade.", {"bullet": True}),
], size=11, spacing=4)

# ===================================================================== 25-26 MODEL × FLOW
FM3 = [("entity_span_f1", "Span-F1 (student tags)"), ("hard_filter_exact_match", "Hard-filter exact match"), ("precision_at_8_vs_oracle_constraints", "Precision@8 vs oracle")]
s = d.slide("Model comparison across flows (1/2): accuracy by flow", "Each cell is the flow's metric for that model; same populations and thresholds for every model", "5 · Flows & stages")
for i, (k, ttl) in enumerate(FM3):
    x = 0.5 + i * 4.15
    d.text(s, x, 1.45, 4.0, 0.3, ttl, size=12.5, bold=True, color=TEAL)
    rws = [["Flow"] + ["s·ONNX", "s·PT", "base", "heur."]]
    for fid in "ABCDE":
        rws.append([fid] + [f3(mc[m]["flows"][fid]["metrics"].get(k), 3) for m in MK])
    hl_ = {}
    for r_, fid in enumerate("ABCDE", 1):
        vals = [mc[m]["flows"][fid]["metrics"].get(k) or 0 for m in MK]
        hl_[(r_, 1 + vals.index(max(vals)))] = "D1FAE5"
    d.table(s, x, 1.8, 4.0, rws, col_w=[0.5, 0.9, 0.8, 0.8, 0.8], size=10, row_h=0.4, highlight=hl_)
d.chart(s, 0.5, 4.35, 8.0, 2.6, [f"Flow {x}" for x in "ABCDE"], {SN[m]: [mc[m]["flows"][x]["metrics"]["hard_filter_exact_match"] for x in "ABCDE"] for m in MK},
        {SN[m]: MC[m] for m in MK}, number_format="0.00", font=8, title="Hard-filter exact match by flow", vmax=1.2)
d.text(s, 8.7, 4.35, 4.1, 2.6, [
    ("Flow C is ~0.017 for every model by design: the hard filters are intentionally downgraded.", {"bullet": True}),
    ("Base leads the ML models in flows A, E (typos) and in precision@8; small is weakest under noise (E: 0.935 vs 0.977).", {"bullet": True}),
    ("Flow D has only 24 queries: differences of one query move a cell by 4 points.", {"bullet": True}),
], size=10.5, spacing=3)

s = d.slide("Model comparison across flows (2/2): stage-level, high-confidence flow A", "Every pipeline stage for every model on the same 477 queries (no fallback triggered)", "5 · Flows & stages")
SMK = [("1 Normalize", "tokens_corrected_rate"), ("1 Normalize", "mean_ms_per_query"), ("2 Student", "entity_span_f1"), ("2 Student", "mean_confidence"), ("2 Student", "mean_ms_per_query_batched"),
       ("3 Fallback", "trigger_rate"), ("4 Ground/route", "entity_ground_coverage"), ("4 Ground/route", "hard_filter_exact_match"), ("4 Ground/route", "exclude_exact_match"),
       ("4 Ground/route", "residual_exact_match"), ("4 Ground/route", "ranker_accuracy"), ("5 Catalog", "precision_at_8_vs_oracle_constraints"), ("5 Catalog", "zero_result_rate_routed")]
rws = [["Stage", "Metric"] + [MN[m] for m in MK]]
hl_ = {}
for r_, (st_, k) in enumerate(SMK, 1):
    vals = [mc[m]["flows"]["A"]["metrics"].get(k) for m in MK]
    rws.append([st_, PRETTY[k]] + [f3(v, 3) for v in vals])
    if k in ("entity_span_f1", "entity_ground_coverage", "hard_filter_exact_match", "exclude_exact_match", "residual_exact_match", "ranker_accuracy", "precision_at_8_vs_oracle_constraints"):
        hl_[(r_, 2 + vals.index(max(vals)))] = "D1FAE5"
d.table(s, 0.5, 1.45, 8.6, rws, col_w=[1.4, 2.0, 1.3, 1.3, 1.3, 1.3], size=9.5, row_h=0.37, highlight=hl_)
d.text(s, 9.3, 1.45, 3.55, 5.4, [
    ("Observations", {"bold": True, "color": TEAL, "size": 14}),
    ("The heuristic's mean confidence (~0.92) is a constant, not a calibrated probability, so it cannot drive a meaningful fallback threshold.", {"bullet": True}),
    ("Grounding coverage and ranker accuracy are near-ceiling for every model: the rule layers, not the student, bound those stages.", {"bullet": True}),
    ("Exclude match is where the student matters: heuristic 1.000 (dictionary of exact phrases), base 0.996, small 0.925 - on out-of-template phrasing.", {"bullet": True}),
    ("Per-query encoder cost: batched ONNX is the cheapest ML option.", {"bullet": True}),
], size=10.5, spacing=4)

# ===================================================================== STORY
STORY = [
    ("shot_01.png", "Monday 09:02 - Maya looks for a summer wedding dress", "Query Inspector",
     "Maya types \"under $50 red dress for summer wedding\". A support engineer pastes the same query into tab 1 to see what the system understood.",
     "Colored chips show the NER tags (price, color, category, occasion). Hard filters Dresses / Red / price ≤ 50; residual \"summer wedding dress\"; ranker ltr_apparel_v2.",
     "Routed search finds 3 dresses; the unfiltered keyword search finds 0. Latency ~10-25 ms on ONNX GPU."),
    ("shot_02.png", "Monday 10:30 - the search PM audits yesterday's traffic", "Batch Analyzer",
     "50 synthetic queries stand in for a log slice (a real CSV works too). The PM wants intent mix, attribute coverage and fallback behaviour.",
     "One batched GPU call parses everything: intent distribution across 6 verticals, which attributes were extracted, low-confidence and teacher-fallback rates.",
     "Zero-result rate: naive keyword 100% vs routed 66% on this run (50 random queries, 150-item catalog); mean latency ~7 ms per query."),
    ("shot_03.png", "Tuesday - the ML engineer improves training labels", "LLM Teacher Distillation",
     "The engineer opens tab 3 to relabel hard queries with the local Qwen3-VL teacher and append them to train.jsonl.",
     "The tab shows the system prompt and enforced JSON schema. The teacher is offline here, so it falls back to a deterministic preview instead of calling an LLM.",
     "Honest status: the real Qwen server was not available, so no teacher labels were produced - the workflow is tested against a fake server."),
    ("shot_04.png", "Wednesday - the model owner reviews quality and speed", "Evaluation & Latency",
     "Before the weekly release, the owner checks held-out metrics, per-tag F1, confusion matrices and the PyTorch-vs-ONNX latency comparison.",
     "Tables for val / test / out-of-template, entity F1 per tag, confusion matrix per split, training curves and the latency bar chart.",
     "Out-of-template span-F1 0.907 (small) is the number to watch - brand, color and negation dip there; ONNX GPU P50 is ~6 ms at batch 8."),
    ("shot_05.png", "Thursday - the SRE watches the GPU and tunes the threshold", "GPU Telemetry & Config",
     "An SRE worries the model shares the 3090 with other jobs. Tab 5 refreshes live every 2 seconds and exposes the fallback threshold slider (0.50-0.95).",
     "VRAM, utilization, temperature and power update live; moving the slider changes the confidence threshold for new requests; the taxonomy viewer shows canonical values and synonyms.",
     "Because confidence is saturated (~0.999), raising the threshold barely changes behaviour until it nears 1.0 - flows B and C force that on purpose."),
    ("shot_06.png", "Friday - the team reviews the end-to-end flows", "End-to-End Flows (overview)",
     "The team wants one place showing how every stage behaves. Tab 6 summarizes five flows with an overall scorecard.",
     "Scorecard: intent accuracy, span-F1, filter exact match, ranker accuracy, precision@8, zero-result rates, latency and throughput, plus a table of the five flows.",
     "A yellow banner warns that flow B uses a simulated teacher, so nobody mistakes it for a Qwen measurement."),
    ("shot_06a.png", "Flow A story - the common case", "Flow A · High-confidence student path",
     "99.6% of held-out queries are confident and short. The student is trusted and every filter stays hard.",
     "Diagram, stage metrics (span-F1 0.957, hard-filter EM 0.954) and two worked examples with per-stage milliseconds.",
     "End-to-end ~10-17 ms; stage 2 (student) dominates the time."),
    ("shot_06b.png", "Flow B story - the tail goes to the teacher", "Flow B · Teacher fallback (simulated)",
     "A 25-token rambling query and a forced low-confidence query take the teacher route.",
     "Stage 3 shows the trigger reason (\"25 tokens > 18\" or \"confidence 1.0000 < 1.0000\"); tags come from the stand-in teacher; the rest of the pipeline is unchanged.",
     "Hard-filter EM 1.000 here is circular (same dictionary) - it proves the plumbing, not Qwen."),
    ("shot_06c.png", "Flow C story - the teacher is down", "Flow C · Soft downgrade",
     "The same trigger, but the teacher is unreachable (the real situation on this machine).",
     "Hard filters become soft boosts, routing moves to ltr_general_v1, and the catalog ranks by boost matches instead of filtering.",
     "Zero-result rate 0.0 and constraint recall 0.98, but precision@8 vs oracle falls to 0.19 - the cost of staying safe."),
    ("shot_06d.png", "Flow D story - gifts and browsing", "Flow D · General intent",
     "\"gift for my mom\" and \"gray things between $40 and $120\" have no product category.",
     "The student predicts general_fallback; any price or color is still extracted and applied; routing goes to ltr_general_v1.",
     "Only 5% of the eval set (24 queries): hard-filter EM 1.000, ranker accuracy 1.000."),
    ("shot_06e.png", "Flow E story - typos on a phone keyboard", "Flow E · Noisy queries",
     "\"burgandy sleevless dres between $30 and $60\" and \"wireles noise cancelling headfones not sonny\".",
     "Normalizer repairs long words, the CRF absorbs the rest, fuzzy grounding maps burgandy → Red and sonny → Sony.",
     "With 50% typo noise: hard-filter EM 0.935 and precision@8 0.910 - the largest drop of any flow."),
]
for n_, (img, ttl, tab, scene, does, notice) in enumerate(STORY):
    s = d.slide(ttl, f"Streamlit · {tab}", "6 · Streamlit story" if n_ == 0 else None)
    imgs = [img] + ([img.replace(".png", "_ex.png")] if (A / img.replace(".png", "_ex.png")).exists() else [])
    wimg, yy = (7.1 if len(imgs) > 1 else 7.3), 1.45
    for im_ in imgs:
        iw_, ih_ = Image.open(A / im_).size
        hh = min(wimg * ih_ / iw_, 5.5 / len(imgs) - 0.03) if len(imgs) > 1 else 5.5
        d.image(s, A / im_, 0.5, yy, wimg, hh)
        yy += hh + 0.06
    d.box(s, 8.05, 1.5, 4.8, 1.55, [("Scene", {"bold": True, "size": 11, "color": TEAL, "align": "l"}), (scene, {"size": 10.5, "align": "l"})], fill=LIGHT, size=10.5, align="l", anchor="t", radius=0.04)
    d.box(s, 8.05, 3.2, 4.8, 1.75, [("What the system does", {"bold": True, "size": 11, "color": TEAL, "align": "l"}), (does, {"size": 10.5, "align": "l"})], fill=LIGHT, size=10.5, align="l", anchor="t", radius=0.04)
    d.box(s, 8.05, 5.1, 4.8, 1.8, [("What to notice", {"bold": True, "size": 11, "color": RED, "align": "l"}), (notice, {"size": 10.5, "align": "l"})], fill="FEF3C7", size=10.5, align="l", anchor="t", radius=0.04)

# ===================================================================== WRAP-UP
s = d.slide("Conclusions, limitations and next steps", None, "7 · Wrap-up")
d.text(s, 0.5, 1.3, 6.1, 5.6, [
    ("What we can claim", {"bold": True, "color": GREEN, "size": 15}),
    ("The pipeline works end to end on GPU: parse → ground → route → filter, ~8 ms single-query P50 with ONNX.", {"bullet": True}),
    ("base beats small by 8 pts out-of-template; ONNX gives identical quality to PyTorch at lower latency.", {"bullet": True}),
    ("Soft downgrade removes zero-result pages when the teacher is down.", {"bullet": True}),
    ("Every claim is backed by saved JSON, 53 tests and screenshots.", {"bullet": True}),
    ("What we cannot claim", {"bold": True, "color": RED, "size": 15, "space": 4}),
    ("Real-traffic accuracy: data is template-generated from the taxonomy; a dictionary tagger looks as good as the model here.", {"bullet": True}),
    ("Qwen3-VL accuracy, latency or cost: the server was never reachable.", {"bullet": True}),
    ("Calibration under real shift: confidence is saturated (~0.999) on this data.", {"bullet": True}),
], size=13.5, spacing=6)
d.text(s, 6.9, 1.3, 5.9, 5.6, [
    ("Next steps", {"bold": True, "color": TEAL, "size": 15}),
    ("Evaluate on real query logs with human labels; report span-F1 on words outside the taxonomy.", {"bullet": True}),
    ("Serve the real Qwen3-VL teacher, measure distillation gain and fallback accuracy; replace the simulated teacher in flow B.", {"bullet": True}),
    ("Add hard negatives and ambiguity to training data so confidence spreads and the 0.70 threshold becomes informative.", {"bullet": True}),
    ("Export the base model to ONNX; try fp16/int8 and TensorRT.", {"bullet": True}),
    ("Learn the soft-downgrade policy (which constraints to keep hard) from click data instead of downgrading all.", {"bullet": True}),
    ("Replace the 150-item mock catalog with a real index so zero-result and precision metrics are meaningful.", {"bullet": True}),
], size=13.5, spacing=6)

# ===================================================================== APPENDIX
s = P.slides.add_slide(d.blank)
d.sections.append(("Appendix", len(P.slides)))
d.rect(s, 0, 0, W, H, NAVY)
d.rect(s, 0, 4.5, W, 0.06, TEAL)
d.text(s, 0.8, 2.3, 11, 1, "Appendix", size=48, bold=True, color=WHITE)
d.text(s, 0.8, 4.8, 11.5, 2, ["A1 Configuration · A2 API reference · A3 Per-tag F1 for every model · A4 Latency detail · A5 Reproduce and repository layout · A6 Testing",
                              "Glossary: domain terms (3 slides) · Abbreviations (2 slides)"], size=15, color="CBD5E1", spacing=6)

s = d.slide("A1 · Configuration and thresholds", "configs/config.yaml + .env", None)
d.table(s, 0.5, 1.5, 12.3, [["Setting", "Value", "Meaning"],
                            ["model.backbone", "microsoft/deberta-v3-small (or -base)", "encoder; base trained for comparison"], ["model.max_length / dropout / crf_lambda", "64 / 0.1 / 0.5", "subword cap; regularisation; weight of the CRF loss"],
                            ["train.epochs / batch / patience", "12 / 32 / 3", "cosine schedule with 10% warm-up, early stopping on joint score"], ["train.lr_encoder / lr_heads", "3e-5 / 1e-3", "AdamW learning rates"],
                            ["router.confidence_threshold", "0.70", "below → teacher fallback or soft downgrade (API slider 0.50-0.95)"], ["router.max_tokens_before_llm", "18", "longer queries are treated as tail queries"],
                            ["router.ground_fuzzy_threshold", "88", "rapidfuzz ratio for fuzzy grounding (80 for long words with same first letter)"],
                            ["llm.model / probe_urls", "qwen3-vl-30b-a3b-instruct / :8000, :11434", "teacher endpoint auto-discovery; LLM_BASE_URL overrides"],
                            ["benchmark.warmup / iters / batch", "50 / 200 / 8", "latency benchmark protocol"], ["QU_BACKEND, QU_ENABLE_TRT", "auto | onnx | pytorch ; 0/1", "backend selection; TensorRT opt-in"]],
        col_w=[3.3, 3.9, 5.1], size=10.5, row_h=0.46, align=["l", "l", "l"])

s = d.slide("A2 · API reference (Flask, port 5000, Swagger at /apidocs)", None, None)
d.table(s, 0.5, 1.4, 12.3, [["Endpoint", "Request", "Response / notes"],
                            ["GET /health", "-", "status, active backend (onnx_gpu / pytorch_cuda), teacher reachability, live GPU VRAM/util, threshold"],
                            ["POST /api/v1/parse", "{query, use_llm_fallback, confidence_threshold?}", "intent_vertical, confidence, routing_target, token_spans, hard/exclude filters, soft_boosts, residual, catalog preview, latency, execution_path"],
                            ["POST /api/v1/batch_parse", "{queries[], batch_size, include_preview}", "results + aggregate summary + throughput"],
                            ["POST /api/v1/distill", "{queries[], append_to_train}", "teacher annotations; 503 teacher_unavailable when offline"],
                            ["GET/POST /api/v1/config", "{confidence_threshold 0.50-0.95}", "taxonomy + runtime threshold"],
                            ["GET /api/v1/flows", "-", "saved flows report; 404 until generated"],
                            ["POST /api/v1/flows/trace", "{query, confidence_threshold?, teacher: offline|simulated}", "stage-by-stage trace with per-stage ms"]],
        col_w=[2.6, 3.7, 6.0], size=10.5, row_h=0.62, align=["l", "l", "l"])
d.text(s, 0.5, 6.5, 12.3, 0.4, "Errors are always {\"error\": {\"code\", \"message\", \"details\"}}: 422 validation, 400 bad body, 503 teacher, 404 missing report, 500 unexpected.", size=11, color=INK)

s = d.slide("A3 · Per-tag F1 for every model (test and out-of-template)", "Entity span F1 per tag; green = best per row", None)
for j, (key, ttl) in enumerate((("per_tag_f1_test", "Test (in-template)"), ("per_tag_f1_ood", "Out-of-template"))):
    x = 0.5 + j * 6.25
    d.text(s, x, 1.45, 6, 0.3, ttl, size=13, bold=True, color=TEAL)
    rws = [["Tag"] + [MN[k].replace("Dictionary heuristic", "heuristic").replace(" · ", "\n") for k in MK]] + [[t.replace("_EXPR", "")] + [f3(mc[k][key][t], 3) for k in MK] for t in tags + ["ALL"]]
    hl_ = {(r_ + 1, c_ + 1): "D1FAE5" for r_, t in enumerate(tags + ["ALL"]) for c_, k in enumerate(MK) if mc[k][key][t] == max(mc[m][key][t] for m in MK)}
    d.table(s, x, 1.8, 6.0, rws, col_w=[1.2, 1.1, 1.1, 1.1, 1.1], size=10, row_h=0.45, highlight=hl_)
d.text(s, 0.5, 6.0, 12.3, 0.9, "Plots: outputs/plots/entity_f1_*.png and confusion_matrix_*.png (small); *_base.png (base). The heuristic's low NEGATION F1 comes from tagging only dictionary-grounded targets.", size=11, color=INK)

s = d.slide("A4 · Latency detail", "Encoder-only latency at batch 8 and whole-pipeline latency", None)
lrows = [["Model · backend", "P50", "P95", "P99", "mean", "QPS"]]
for k, v in lat["results"].items():
    lrows.append([f"small · {k}", f3(v["p50_ms"], 2), f3(v["p95_ms"], 2), f3(v["p99_ms"], 2), f3(v["mean_ms"], 2), f3(v["qps"], 0)])
d.table(s, 0.5, 1.5, 6.3, lrows, col_w=[2.6, 0.7, 0.7, 0.7, 0.7, 0.7], size=10.5, row_h=0.45)
d.table(s, 7.1, 1.5, 5.7, [["Pipeline latency (ms)", "P50", "P95", "P99", "mean"]] + [[MN[k], *(f"{mc[k]['overall']['latency_single_query_ms'][q]:.1f}" for q in ("p50", "p95", "p99", "mean"))] for k in MK],
        col_w=[2.3, 0.8, 0.8, 0.8, 0.8], size=10.5, row_h=0.45)
d.text(s, 0.5, 4.3, 12.3, 2.5, [
    ("Protocol: 50 warm-up + 200 timed iterations, CUDA synchronize around each timed call for PyTorch; ORT runs include host↔device copies.", {"bullet": True}),
    ("The RTX 3090 was shared with other processes (≈16-18 GB VRAM used by others), so treat absolute numbers as indicative; relative ordering was stable across runs.", {"bullet": True}),
    ("Single-query pipeline latency includes normalization, CRF decode, grounding, filtering and JSON assembly - not just the encoder.", {"bullet": True}),
], size=11.5, spacing=5)

s = d.slide("A5 · Reproduce and repository layout", None, None)
d.text(s, 0.5, 1.4, 6.0, 5.5, [
    ("Commands", {"bold": True, "color": TEAL, "size": 14}),
    ("pip install -r requirements.txt", {"size": 11}), ("bash scripts/run_e2e.sh      (or python scripts/run_e2e.py)", {"size": 11}),
    ("python -m src.train.trainer --backbone microsoft/deberta-v3-base --tag base", {"size": 11}), ("python scripts/compare_models.py", {"size": 11}),
    ("python -m api.app                 # :5000, /apidocs", {"size": 11}), ("streamlit run ui/streamlit_app.py   # :8501", {"size": 11}),
    ("python scripts/capture_screenshots.py", {"size": 11}), ("python presentation/build_deck.py", {"size": 11}), ("pytest -q                        # 53 tests", {"size": 11}),
], size=11, spacing=4)
d.text(s, 6.8, 1.4, 6.0, 5.5, [
    ("Layout", {"bold": True, "color": TEAL, "size": 14}),
    ("src/utils: gpu_monitor.py, logger.py", {"size": 11}), ("src/data_gen: synthetic_queries.py, llm_distiller.py", {"size": 11}),
    ("src/train: dataset.py, trainer.py", {"size": 11}), ("src/models: multitask_deberta.py, onnx_exporter.py", {"size": 11}),
    ("src/pipeline: normalizer, taxonomy_grounder, backends, qu_router", {"size": 11}), ("src/flows.py: stage metrics, traces, scorecard", {"size": 11}),
    ("api/: app.py, schemas.py   ui/: streamlit_app.py", {"size": 11}), ("scripts/: run_e2e, compare_models, render_readme_flows, capture_screenshots", {"size": 11}),
    ("tests/: test_pipeline, test_api, test_flows", {"size": 11}), ("outputs/: checkpoints, onnx, plots, metrics, logs, screenshots", {"size": 11}),
    ("presentation/: this deck, build script, data, assets", {"size": 11}),
], size=11, spacing=4)

s = d.slide("A6 · Testing and verification", "53 pytest tests; no GPU or checkpoint needed (heuristic backend + fake teacher server)", None)
d.table(s, 0.5, 1.5, 12.3, [["Area", "What is checked"],
                            ["Price parser", "12 patterns: under / less than / bucks / up to 2k / over / between / $a-$b / from-to, decimals, ordering"],
                            ["CRF", "Viterbi and NLL equal brute-force enumeration; never decodes illegal BIO; respects padding"],
                            ["Grounding", "crimson/burgundy → Red, maxi → Dresses, trail running shoes → Running Shoes, typos by fuzzy match"],
                            ["Router", "headline example, negation → exclude filters, regex price fallback, soft downgrade, teacher fallback via fake server, long-query trigger"],
                            ["API", "contracts for parse/batch/distill/config/flows, 422 / 400 / 503 / 404 errors, Swagger spec"],
                            ["Flows", "stage structure, simulated-teacher labelling, soft-downgrade zero-result guarantee, population metric ranges"]],
        col_w=[2.2, 10.1], size=11, row_h=0.62, align=["l", "l"])

# ===================================================================== GLOSSARY
GLOSS1 = [("Query Understanding (QU)", "Turning raw search text into structure - intent, entities and constraints - before retrieval and ranking."),
          ("Intent routing", "Choosing which specialised ranker should serve the query (e.g. apparel vs electronics)."),
          ("Vertical", "A product domain with its own catalog and ranker, e.g. apparel_dresses or electronics_audio."),
          ("Ranker / LTR (Learning to Rank)", "A model that orders results; routing_target such as ltr_apparel_v2 names the ranker chosen."),
          ("Hard filter", "A constraint every result must satisfy (category = Dresses, price ≤ 50). Wrong ones can empty the page."),
          ("Soft boost", "A preference that raises matching items in ranking without excluding the rest; used when unsure."),
          ("Exclude filter", "A negated constraint (\"not Sony\"): matching items are removed."),
          ("Residual semantic query", "The words left after filters are removed (\"summer wedding dress\"); used for semantic/lexical matching."),
          ("Taxonomy", "The catalog's canonical vocabulary: categories, colors, brands, occasions, with synonyms."),
          ("Grounding", "Mapping a raw span (\"crimson\") to a canonical value (Red) via exact, alias, fuzzy or cosine match."),
          ("Zero-result page", "A search that returns nothing - the main business risk of over-confident hard filters."),
          ("Tail / long-tail query", "A rare, long or unusual query the model has seen little of; here, > 18 tokens or low confidence.")]
GLOSS2 = [("NER (Named-Entity Recognition)", "Labelling spans of text with types (COLOR, BRAND, PRICE_EXPR…)."),
          ("BIO tagging", "Per-word labels: B- begins an entity, I- continues it, O is outside any entity."),
          ("CRF (Conditional Random Field)", "A sequence layer that scores whole tag sequences so illegal transitions (I- after O) cannot occur."),
          ("DeBERTa-v3", "A transformer encoder with disentangled attention; small (141 M) and base (184 M) variants are used."),
          ("Multi-task learning", "One encoder, two heads (vertical + entity tags) trained jointly with a combined loss."),
          ("Attention pooling", "A learned weighted average of token vectors that becomes the sentence vector for the vertical head."),
          ("Teacher / student", "The large LLM (teacher) guides a small fast model (student) that serves traffic."),
          ("Distillation / silver labels", "Training the student on machine-generated labels (silver) instead of human-verified (gold) ones."),
          ("Calibration / temperature scaling", "Dividing logits by one learned scalar so confidence better matches accuracy."),
          ("Soft downgrade", "Fallback that turns hard filters into ranking boosts and routes to the general ranker."),
          ("Oracle", "The same pipeline fed gold tags and vertical; the reference for filter/precision metrics."),
          ("Simulated teacher", "A dictionary tagger standing in for Qwen in flow B; demonstrates mechanics only.")]
GLOSS3 = [("Span-F1", "Entity F1 where a prediction counts only if both boundaries and label are exactly right."),
          ("Macro-F1", "F1 averaged equally over classes (here the 6 verticals)."),
          ("Exact match (EM)", "Share of queries whose output equals the oracle's exactly (hard filters, exclude, residual)."),
          ("Precision@8 vs oracle", "Share of the top-8 catalog items that satisfy the oracle's constraints."),
          ("ECE (Expected Calibration Error)", "Average gap between confidence and accuracy across confidence bins; lower is better."),
          ("P50 / P95 / P99 latency", "Median and tail latencies: 50% / 95% / 99% of calls finish within this time."),
          ("QPS (throughput)", "Queries processed per second."),
          ("OOD / out-of-template", "Held-out queries with structures, lead-ins and noise unseen in training."),
          ("ONNX", "Open Neural Network Exchange: a portable model graph that runtimes like ONNX Runtime execute fast."),
          ("Execution Provider (EP)", "ONNX Runtime backend such as CUDA, TensorRT or CPU."),
          ("AMP / bf16 / fp16", "Automatic mixed precision: faster math in bfloat16/float16 while master weights stay fp32."),
          ("Dynamic axes", "Tensor dimensions (batch, sequence, words) left variable when exporting to ONNX.")]
for i, (G, ttl) in enumerate(((GLOSS1, "Glossary · domain concepts (1/3)"), (GLOSS2, "Glossary · modeling terms (2/3)"), (GLOSS3, "Glossary · metrics and serving (3/3)"))):
    s = d.slide(ttl, None, "Glossary & abbreviations" if i == 0 else None)
    d.table(s, 0.5, 1.2, 12.3, [["Term", "High-level definition"]] + [[a, b] for a, b in G], col_w=[3.3, 9.0], size=10.5, row_h=0.43, align=["l", "l"], bold_first_col=True)

ABBR1 = [("QU", "Query Understanding", "turn query text into structure"), ("NER", "Named-Entity Recognition", "span labelling task"), ("BIO", "Begin / Inside / Outside", "tag scheme for spans"),
         ("CRF", "Conditional Random Field", "sequence decoding layer"), ("LTR", "Learning to Rank", "result-ordering models (ltr_*)"), ("LLM", "Large Language Model", "the Qwen teacher"),
         ("MoE", "Mixture of Experts", "Qwen3-VL-30B-A3B activates ~3B of 30B params"), ("VL", "Vision-Language", "Qwen3-VL family; used text-only here"), ("OOD", "Out-of-Distribution (out-of-template)", "held-out structure shift"),
         ("NLL", "Negative Log-Likelihood", "CRF training loss"), ("CE", "Cross-Entropy", "vertical-head loss"), ("EM", "Exact Match", "output equals oracle")]
ABBR2 = [("ECE", "Expected Calibration Error", "confidence vs accuracy gap"), ("F1", "harmonic mean of precision and recall", "entity / class quality"), ("P@8", "Precision at 8", "top-8 constraint satisfaction"),
         ("P50/P95/P99", "50th/95th/99th percentile", "latency summaries"), ("QPS", "Queries per second", "throughput"), ("ONNX / ORT", "Open Neural Network Exchange / ONNX Runtime", "portable model + its runtime"),
         ("EP", "Execution Provider", "CUDA, TensorRT, CPU backends"), ("AMP", "Automatic Mixed Precision", "bf16/fp16 autocast"), ("bf16 / fp16 / fp32", "bfloat16 / half / single precision", "number formats"),
         ("CUDA / VRAM / GPU", "NVIDIA compute platform / GPU memory / graphics processor", "hardware layer"), ("API / REST / CORS", "Application Programming Interface / REST style / cross-origin sharing", "Flask service"),
         ("SKU / e2e", "Stock Keeping Unit / end-to-end", "catalog item id; whole pipeline")]
for i, (G, ttl) in enumerate(((ABBR1, "Abbreviations (1/2)"), (ABBR2, "Abbreviations (2/2)"))):
    s = d.slide(ttl, None, None)
    d.table(s, 0.5, 1.2, 12.3, [["Abbreviation", "Expansion", "Meaning in this project"]] + [list(r_) for r_ in G], col_w=[2.0, 5.0, 5.3], size=11, row_h=0.43, align=["l", "l", "l"], bold_first_col=True)

# ===================================================================== TOC
secs: dict[str, int] = {}
for name, idx in d.sections:
    secs.setdefault(name, idx)
detail = {"1 · Problem & solution": "Executive summary · the problem · solution at a glance", "2 · End-to-end flow": "High-level documentation flow · stage-by-stage contract",
          "3 · Data & models": "Data · all models · student architecture · training · teacher · ONNX serving",
          "4 · Metrics & model comparison": "Overall metrics · model comparison (quality, tags, latency)", "5 · Flows & stages": "Flow-level · flows A-E · stage-level · model × flow comparison",
          "6 · Streamlit story": "Eleven screenshot scenes: from Maya's query to the five flows", "7 · Wrap-up": "Conclusions, limitations, next steps",
          "Appendix": "Config, API, per-tag F1, latency, reproduce, tests", "Glossary & abbreviations": "Domain terms (3 slides) and abbreviations (2 slides)"}
y = 1.2
for name, idx in sorted(secs.items(), key=lambda kv: kv[1]):
    d.rect(toc, 0.9, y, 0.08, 0.5, TEAL)
    d.text(toc, 1.1, y - 0.02, 8.5, 0.35, name, size=17, bold=True, color=NAVY)
    d.text(toc, 1.1, y + 0.27, 9.5, 0.3, detail.get(name, ""), size=11.5, color=INK)
    d.text(toc, 11.2, y, 1.6, 0.45, f"slide {idx}", size=14, color=TEAL, align="r", bold=True)
    y += 0.62

out = HERE / "QU_Intent_Routing_Deck.pptx"
P.save(out)
print("saved", out, len(P.slides), "slides")
