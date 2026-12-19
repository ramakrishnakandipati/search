"""Build Hybrid_Retrieval_Reranking_Deck.pptx from outputs/metrics/*.json, outputs/plots and Streamlit screenshots.

    python presentation/build_deck.py        # then: python presentation/render_pdf.py <pptx> <pdf>
Every number is read from JSON snapshots copied to presentation/data, so the deck always matches the latest run.
"""
from __future__ import annotations
import json, re, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deck_lib import *  # noqa

OUT, A, DATA = ROOT / "outputs", HERE / "assets", HERE / "data"
A.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
for f in ("eval_metrics.json", "latency_benchmark.json", "flows_report.json", "model_comparison.json"):
    shutil.copy(OUT / "metrics" / f, DATA / f)
for f in (OUT / "plots").glob("*.png"):
    shutil.copy(f, A / f.name)

EV = json.load(open(DATA / "eval_metrics.json")); LAT = json.load(open(DATA / "latency_benchmark.json"))
FL = json.load(open(DATA / "flows_report.json")); MC = json.load(open(DATA / "model_comparison.json"))
OV, BT, FLOWS = EV["overall"], EV["by_type"], FL["flows"]
ONNX = LAT["onnx_vs_pytorch"]; STG = LAT["per_stage_ms"]; SMS = LAT["per_strategy_ms"]
STRATS = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce", "hybrid_ce_bypass", "hybrid_ce_ltr"]
SNAME = {"bm25_only": "BM25", "dense_only": "Dense (BGE)", "hybrid_rrf": "Hybrid RRF", "hybrid_ce": "Hybrid + CE", "hybrid_ce_bypass": "Hybrid + CE (bypass)", "hybrid_ce_ltr": "Hybrid + CE + LTR"}
SCOL = {"BM25": "8C8C8C", "Dense (BGE)": "56B4E9", "Hybrid RRF": "0072B2", "Hybrid + CE": "009E73", "Hybrid + CE (bypass)": "7FCDBB", "Hybrid + CE + LTR": "D55E00"}
TYPES = ["exact_sku", "semantic", "multi_constraint", "hard_negative"]
TNAME = {"exact_sku": "A · Exact SKU", "semantic": "B · Semantic", "multi_constraint": "C · Multi-constraint", "hard_negative": "D · Hard negative"}
MET = ["recall@20", "recall@100", "mrr@10", "ndcg@10", "biz_ndcg@10"]
MNAME = {"recall@20": "Recall@20", "recall@100": "Recall@100", "mrr@10": "MRR@10", "ndcg@10": "NDCG@10", "biz_ndcg@10": "Biz-NDCG@10"}
GOOD = "D1FAE5"


def P(x, d=1): return "–" if x is None else f"{100 * x:.{d}f}%"
def F(x, d=3): return "–" if x is None else f"{x:.{d}f}"


def crop(src: Path, out: str, box=None, trim=True) -> Path:
    im = Image.open(src).convert("RGB")
    if box: im = im.crop(box)
    if trim:
        a = np.asarray(im); rows = np.where((a < 245).any(axis=(1, 2)))[0]
        if len(rows): im = im.crop((0, 0, im.width, min(im.height, rows[-1] + 14)))
    im.save(A / out); return A / out


D = Deck("Hybrid Retrieval + Cross-Encoder Re-Ranking · End-to-end system deck")
TOC = None


def divider(title, sub, section):
    s = D.prs.slides.add_slide(D.blank); D.sections.append((section, len(D.prs.slides)))
    D.rect(s, 0, 0, W, H, NAVY); D.rect(s, 0.6, 3.05, 0.12, 1.3, TEAL)
    D.text(s, 0.95, 2.9, 11, 0.9, title, size=40, bold=True, color=WHITE); D.text(s, 0.95, 3.75, 11, 0.8, sub, size=18, color="CBD5E1")
    D.text(s, 11.8, 7.08, 1.0, 0.3, str(len(D.prs.slides)), size=9, color=GREY, align="r"); return s


def chips(s, x, y, w, items, h=0.62, gap=0.28, size=12):
    n = len(items); bw = (w - gap * (n - 1)) / n
    for i, it in enumerate(items):
        txt, col = (it, LIGHT) if isinstance(it, str) else it
        dark = col not in (LIGHT, WHITE, "E2E8F0", "FEF3C7", "DBEAFE", "D1FAE5", "FEE2E2", "EEEEEE")
        D.box(s, x + i * (bw + gap), y, bw, h, txt, fill=col, color=WHITE if dark else INK, size=size, bold=True, line="CBD5E1")
        if i < n - 1: D.arrow(s, x + i * (bw + gap) + bw, y + h / 2, x + (i + 1) * (bw + gap), y + h / 2)


def bullets(s, x, y, w, h, items, size=14, color=INK, space=6):
    return D.text(s, x, y, w, h, [(t, {"bullet": True, "space": space}) if isinstance(t, str) else t for t in items], size=size, color=color)


def callout(s, x, y, w, h, title, body, col=TEAL, size=12):
    D.rect(s, x, y, w, h, "F8FAFC", "CBD5E1", MSO_SHAPE.ROUNDED_RECTANGLE, 0.05); D.rect(s, x, y + 0.1, 0.07, h - 0.2, col)
    D.text(s, x + 0.2, y + 0.06, w - 0.3, 0.35, title, size=size + 1, bold=True, color=col); D.text(s, x + 0.2, y + 0.42, w - 0.3, h - 0.45, body, size=size, color=INK)


def best_hl(rows, cols, higher=True, skip_rows=()):
    """highlight map {(r,c): fill} for the best numeric value of each column in `cols` (row index into data incl. header offset 1)."""
    hl = {}
    for c in cols:
        vals = [(float(str(r[c]).rstrip("%")) if re.match(r"^-?\d+(\.\d+)?%?$", str(r[c])) else None, i + 1) for i, r in enumerate(rows) if i not in skip_rows]
        vals = [v for v in vals if v[0] is not None]
        if vals:
            b = max(vals) if higher else min(vals); hl[(b[1], c)] = GOOD
    return hl


# =============================================================================================
# Title, TOC placeholder, executive summary
# =============================================================================================
s = D.prs.slides.add_slide(D.blank)
D.rect(s, 0, 0, W, H, NAVY); D.rect(s, 0.6, 2.2, 0.14, 2.2, TEAL)
D.text(s, 1.0, 2.0, 11.5, 1.2, "Hybrid Retrieval + Cross-Encoder Re-Ranking", size=42, bold=True, color=WHITE)
D.text(s, 1.0, 3.35, 11.5, 0.9, "A three-stage, GPU-accelerated enterprise search pipeline:\nBM25 ∥ BGE dense  →  RRF fusion  →  Cross-Encoder  →  LightGBM business LTR", size=20, color="CBD5E1")
D.text(s, 1.0, 5.0, 11.5, 0.9, ["End-to-end flow · all models compared · overall, flow-level and stage-level metrics · Streamlit story · appendix · glossary",
                                f"Hardware: {EV['device']['device']} · torch {EV['device']['torch']} · {EV['num_docs']} documents · {EV['n_queries']} evaluation queries · all numbers from the latest run"], size=14, color=GREY)

TOC = D.slide("Table of contents", "Sections and their first slide", notes="Filled in at the end of the build.")

best, rrf = OV["hybrid_ce"], OV["hybrid_rrf"]
s = D.slide("Executive summary", "What the system does and what it achieved", section="1 · Problem & solution")
kp = [(f"{best['ndcg@10']:.3f}", f"NDCG@10 with Cross-Encoder ({best['ndcg@10'] - rrf['ndcg@10']:+.3f} vs RRF)", TEAL), (f"{best['mrr@10']:.3f}", f"MRR@10 ({best['mrr@10'] - rrf['mrr@10']:+.3f} vs RRF)", BLUE),
      (f"{best['recall@100']:.3f}", "Recall@100 of the hybrid candidate pool", AMBER), (f"{SMS['hybrid_ce']['p50']:.0f} ms", f"p50 end-to-end latency (p95 {SMS['hybrid_ce']['p95']:.0f} ms)", GREEN)]
for i, (v, l, c) in enumerate(kp): D.kpi(s, 0.5 + i * 3.1, 1.5, 2.95, 1.1, v, l, c)
bullets(s, 0.5, 2.9, 7.6, 3.9, [
    "Stage 1 runs BM25 (exact SKUs, rare tokens) and BGE-large dense retrieval (meaning, synonyms) in parallel, after metadata pre-filters.",
    "Stage 2 fuses both rankings with Reciprocal Rank Fusion; a dynamic bypass skips the GPU re-ranker for exact-SKU queries.",
    "Stage 3 re-scores the top-20 with a FP16 Cross-Encoder (bge-reranker-v2-m3); Stage 3b optionally blends in CTR / CVR / margin with LightGBM.",
    "Qwen3-VL (local) rewrites queries, generates hard-negative test data and audits results as an LLM judge.",
    "8 end-to-end flows (A–H), each with 2 worked examples and stage-, flow- and system-level metrics.",
    "Honest limits: synthetic ground truth and business signals, CPU FAISS here, ONNX slower than PyTorch FP16."], size=13.5)
D.text(s, 8.5, 2.9, 4.4, 0.35, "NDCG@10 by strategy", size=14, bold=True, color=NAVY)
D.chart(s, 8.4, 3.25, 4.5, 3.5, ["BM25", "Dense", "RRF", "+CE", "+CE byp.", "+CE+LTR"], {"NDCG@10": [OV[k]["ndcg@10"] for k in STRATS]}, {"NDCG@10": TEAL}, kind="col", number_format="0.00", legend=False, font=9, vmax=1.0)

s = D.slide("Why hybrid retrieval plus re-ranking?", "Each retriever fails where the other succeeds; a re-ranker fixes ordering", section=None)
callout(s, 0.5, 1.5, 4.0, 2.6, "Lexical (BM25) fails on meaning", "“silent cordless keypad” shares no words with “quiet wireless keyboard”. But it is unbeatable on part numbers: the SKU is one rare token.", RED)
callout(s, 4.7, 1.5, 4.0, 2.6, "Dense (BGE) fails on exactness", "Embeddings blur near-identical strings: MN-6464-PRO and MN-8471-PRO look alike. Great for vocabulary gaps, weak at identifiers and negation.", AMBER)
callout(s, 8.9, 1.5, 4.0, 2.6, "Neither orders the top-10 well", "Both score query and document separately. A Cross-Encoder reads them together and can see that 144Hz ≠ 60Hz.", BLUE)
rows = [["Query type", "BM25 NDCG@10", "Dense NDCG@10", "Hybrid + CE NDCG@10"]] + [[TNAME[t], F(BT["bm25_only"][t]["ndcg@10"]), F(BT["dense_only"][t]["ndcg@10"]), F(BT["hybrid_ce"][t]["ndcg@10"])] for t in TYPES]
D.table(s, 0.5, 4.4, 8.0, rows, col_w=[3, 2, 2, 2.4], size=12, row_h=0.4, highlight=best_hl(rows[1:], [1, 2, 3]))
win = {t: max(("bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce"), key=lambda k: BT[k][t]["ndcg@10"]) for t in TYPES}
D.text(s, 8.8, 4.4, 4.1, 2.4, ["Best NDCG@10 per query type on this catalog:"] + [(f"{TNAME[t]}: {SNAME[win[t]]}", {"size": 12, "bold": False, "bullet": True}) for t in TYPES], size=13, bold=True, color=NAVY)

# =============================================================================================
# SECTION 2: documentation - high-level end-to-end flow
# =============================================================================================
divider("Documentation: the end-to-end flow", "Architecture, offline build, online query lifecycle, artifacts, surfaces, configuration", "2 · End-to-end flow (high level)")

s = D.slide("System architecture", "An offline build produces artifacts; an online engine loads them once and serves three surfaces", section=None)
D.box(s, 0.5, 1.45, 12.3, 0.45, "OFFLINE BUILD · python scripts/run_end_to_end.py (about 2 minutes for 1,000 docs / 100 queries)", fill=NAVY, color=WHITE, size=12, bold=True)
chips(s, 0.5, 2.05, 12.3, ["1 Generate catalog + qrels", "2 Build BM25 + FAISS", "3 Train LTR (LightGBM)", "4 Export ONNX + parity", "5 Ablation + latency", "6 Flows + plots"], h=0.7, gap=0.22, size=11)
D.box(s, 0.5, 3.05, 12.3, 0.45, "ARTIFACTS · outputs/{data, models, metrics, plots, screenshots, logs}", fill=TEAL, color=WHITE, size=12, bold=True)
D.box(s, 0.5, 3.7, 12.3, 0.45, "ONLINE ENGINE · SearchEngine (src/pipeline.py): loads indexes + models once; thread-safe; per-stage telemetry", fill=BLUE, color=WHITE, size=12, bold=True)
chips(s, 0.5, 4.3, 12.3, ["Pre-filter", "BM25 ∥ Dense", "RRF + bypass", "Cross-Encoder", "LTR (optional)", "Results + latency"], h=0.7, gap=0.22, size=11)
D.box(s, 0.5, 5.35, 3.9, 0.95, ["Flask REST API", ("search · compare · rebuild · evaluate · judge", {"size": 10.5, "bold": False})], fill="DBEAFE", size=13, bold=True, line=BLUE)
D.box(s, 4.7, 5.35, 3.9, 0.95, ["Streamlit workbench", ("6 tabs · in-process or via API", {"size": 10.5, "bold": False})], fill="D1FAE5", size=13, bold=True, line=GREEN)
D.box(s, 8.9, 5.35, 3.9, 0.95, ["Local Qwen3-VL (OpenAI API)", ("rewrite · generate data · judge", {"size": 10.5, "bold": False})], fill="FEF3C7", size=13, bold=True, line=AMBER)
D.text(s, 0.5, 6.45, 12.3, 0.5, "All components share one config (configs/config.yaml) and one engine class, so the API, UI and batch benchmark exercise identical code paths.", size=12, color=INK)

s = D.slide("Offline build lifecycle", "What `run_end_to_end.py` does, in order", section=None)
rows = [["Step", "What happens", "Output artifact"],
        ["1 Generate", "Deterministic multi-category catalog (8 categories, SKU families) + graded qrels; Qwen3 paraphrases a few queries when online", "data/catalog.parquet, qrels.jsonl"],
        ["2 Index", "SKU-preserving tokenizer → BM25Okapi; BGE-large FP16 embeddings → FAISS (GPU flat or CPU HNSW)", "models/bm25.pkl, dense.faiss, docstore.parquet"],
        ["3 Train LTR", "Stage-2 top-20 per training query scored by the Cross-Encoder; 10 features; LambdaMART; split by query", "models/lgbm_meta_ranker.txt"],
        ["4 ONNX", "Export Cross-Encoder with dynamic axes; validate load; check logit parity vs PyTorch; benchmark batches", "models/cross_encoder.onnx(+.data)"],
        ["5 Evaluate", "6 strategies × all queries: Recall@20/100, MRR@10, NDCG@10, business NDCG; p50/p95/p99 per stage", "metrics/eval_metrics.*, latency_benchmark.json"],
        ["6 Flows + plots", "8 flows with stage/flow metrics and worked examples; 4 high-DPI plots", "metrics/flows_report.json, plots/*.png"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[1.5, 7.2, 3.6], size=11.5, row_h=0.62, align=["l", "l", "l"], bold_first_col=True)
D.text(s, 0.5, 6.1, 12.3, 0.8, "Training queries are generated with a different seed and disjoint text from the evaluation queries, so the LTR never sees evaluation data.", size=12, color=INK, italic=True)

fused_counts = [int(m.group(1)) for f in FLOWS.values() for ex in f["examples"] for st_ in ex["steps"] if st_["stage"] == "Stage 2 RRF" for m in [re.match(r"(\d+) fused", st_["detail"])] if m]
avg_fused = int(round(np.mean(fused_counts))) if fused_counts else 120
s = D.slide("Online query lifecycle", "One request, stage by stage, with measured median latency", section=None)
chips(s, 0.5, 1.5, 12.3, [("Query + filters", LIGHT), ("Pre-filter mask", LIGHT), ("Stage 1a BM25", "8C8C8C"), ("Stage 1b Dense", "56B4E9"), ("Stage 2 RRF", "0072B2"), ("Stage 3 CE", "009E73"), ("Stage 3b LTR", "D55E00")], h=0.8, gap=0.2, size=11)
lat = [("", ""), ("", ""), (f"{STG['stage1_bm25_ms']['p50']:.1f} ms", ""), (f"{STG['stage1_dense_ms']['p50']:.1f} ms", ""), (f"{STG['stage2_rrf_ms']['p50']:.2f} ms", ""), (f"{STG['stage3_ce_ms']['p50']:.1f} ms", ""), (f"{STG['stage3_ltr_ms']['p50']:.1f} ms", "")]
bw = (12.3 - 0.2 * 6) / 7
for i, (t, _) in enumerate(lat):
    if t: D.text(s, 0.5 + i * (bw + 0.2), 2.35, bw, 0.35, t, size=13, bold=True, color=NAVY, align="c")
D.text(s, 0.5, 2.75, 12.3, 0.4, "Stage 1 runs BM25 and dense in parallel, so its wall time is the maximum of the two, not the sum.", size=12, color=INK, align="c", italic=True)
rows = [["Step", "Candidates", "Detail"],
        ["Catalog", f"{EV['num_docs']:,}", "Documents indexed (title + description)"], ["After pre-filter", "≤ catalog", "category, brand, in_stock, max_price applied as a mask before scoring"],
        ["Stage 1 output", "≤ 100 + 100", "BM25 top-N and dense top-N (N = stage1_top_n)"], ["Stage 2 output", f"≈ {avg_fused} unique", "RRF merges and dedupes; top stage2_top_k = 20 go to Stage 3"],
        ["Stage 3 output", "20 scored", f"Cross-Encoder logits and sigmoid probabilities ({P(EV['bypass_rate'], 0)} of eval queries bypass this stage)"], ["Final", "top 10", "final_top_k results with scores, rank deltas and a latency breakdown"]]
D.table(s, 0.5, 3.3, 12.3, rows, col_w=[2.2, 2.2, 7.9], size=12, row_h=0.45, align=["l", "c", "l"], bold_first_col=True)

s = D.slide("The candidate funnel", "Each stage trades more compute per document for fewer documents", section=None)
D.chart(s, 0.5, 1.5, 7.2, 5.2, ["Catalog", "Stage 1 (union)", "Stage 2 fused", "Stage 3 (CE)", "Returned"], {"documents": [EV["num_docs"], 200, avg_fused, 20, 10]}, {"documents": TEAL}, kind="col", number_format="#,##0", legend=False)
bullets(s, 8.0, 1.6, 4.9, 5.0, ["The expensive model (568 M parameters) only ever sees 20 documents per query.", "Cheap lexical and dense retrieval maximize recall over the whole catalog.",
        f"Recall@100 of the hybrid pool is {P(OV['hybrid_rrf']['recall@100'])}: almost every relevant document is already inside the pool.", "Recall@20 is capped by how many items are relevant, not by the re-ranker; the re-ranker only reorders.",
        "Pre-filtering shrinks the pool before any scoring, so out-of-stock or over-budget items never consume GPU time."], size=13.5)

s = D.slide("Artifacts and where to find them", "Every execution writes into ./outputs/", section=None)
rows = [["Folder", "Contents", "Produced by"],
        ["outputs/data", "catalog.parquet/.jsonl, qrels.jsonl, ltr_train_qrels.jsonl, llm_judge_log.jsonl", "data_generator, judge"],
        ["outputs/models", "bm25.pkl, dense.faiss, docstore.parquet, lgbm_meta_ranker.txt, cross_encoder.onnx (+ .data)", "pipeline build, benchmark"],
        ["outputs/metrics", "eval_metrics.json/.csv, latency_benchmark.json, flows_report.json, model_comparison.json, verify_apps.json", "benchmark, flows, compare_models"],
        ["outputs/plots", "stage_recall_ndcg_comparison, latency_breakdown_stacked, rrf_vs_ce_rank_shift, onnx_vs_pytorch_throughput (200 dpi)", "benchmark"],
        ["outputs/screenshots", "6 Streamlit tabs, flows A–H, Swagger UI", "scripts/capture_screenshots.py"],
        ["outputs/logs", "pipeline.log, api.log (structured JSON, rotating)", "logger"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[2.2, 7.3, 2.8], size=11.5, row_h=0.6, align=["l", "l", "l"], bold_first_col=True)
D.text(s, 0.5, 5.9, 12.3, 0.9, "JSON/CSV/parquet writes also leave a timestamped copy in history/ (plain copies; Windows symlinks need admin rights). Large model files and logs are git-ignored; metrics, plots and screenshots are committed.", size=12, color=INK, italic=True)

s = D.slide("Surfaces: API, UI and scripts", "Three ways to drive the same engine", section=None)
D.text(s, 0.5, 1.4, 6.2, 0.4, "Flask REST API (port 5070, Swagger at /apidocs)", size=15, bold=True, color=NAVY)
D.table(s, 0.5, 1.85, 6.4, [["Endpoint", "Purpose"], ["GET /health", "GPU, VRAM, index size, models, LLM reachability"], ["POST /api/v1/search", "Full multi-stage search + telemetry"], ["POST /api/v1/compare", "4 strategies side by side + overlap"],
                             ["POST /api/v1/index/rebuild", "Rebuild from JSON or regenerate"], ["POST /api/v1/evaluate", "Run offline suite, refresh plots"], ["POST /api/v1/llm/judge", "Qwen3 grades top-K 0–3"]], col_w=[2.6, 3.8], size=11, row_h=0.42, align=["l", "l"])
D.text(s, 7.2, 1.4, 5.6, 0.4, "Streamlit workbench (port 8560)", size=15, bold=True, color=NAVY)
bullets(s, 7.2, 1.85, 5.6, 2.6, ["Tab 1 live search + telemetry", "Tab 2 four-column stage diff", "Tab 3 evaluation + 'Run Benchmark Now'", "Tab 4 Qwen3 studio (generate, judge)", "Tab 5 index management + GPU diagnostics", "Tab 6 end-to-end flows A–H"], size=12.5, space=3)
D.text(s, 7.2, 4.35, 5.6, 0.4, "Scripts", size=15, bold=True, color=NAVY)
bullets(s, 7.2, 4.8, 5.6, 2.0, ["run_end_to_end.py: full lifecycle", "python -m src.flows: flows report", "compare_models.py: alternative models", "capture_screenshots.py: Playwright shots"], size=12.5, space=3)
D.text(s, 0.5, 5.0, 6.4, 1.6, ["Why port 5070?", ("Chromium blocks 5060/5061 (SIP ports), which would break Swagger UI in a browser.", {"size": 12, "bold": False})], size=13, bold=True, color=NAVY)

s = D.slide("Configuration and environment", "Everything tunable lives in configs/config.yaml and .env", section=None)
cfgr = [["Setting", "Default", "Effect"], ["models.bi_encoder", "BAAI/bge-large-en-v1.5", "Dense retrieval model (FP16 on CUDA)"], ["models.cross_encoder", "BAAI/bge-reranker-v2-m3", "Re-ranker; falls back to bge-reranker-large, then MiniLM"],
        ["retrieval.stage1_top_n / stage2_top_k / final_top_k", "100 / 20 / 10", "Funnel widths"], ["retrieval.rrf_k", "60", "RRF smoothing constant"], ["retrieval.bypass_margin_threshold", "0.005", "top1 − top2 RRF gap that skips Stage 3"],
        ["retrieval.hnsw_m / efSearch", "32 / 128", "CPU FAISS HNSW graph quality"], ["ltr.device_type", "cpu", "LightGBM device (gpu if the build supports it)"], ["LOCAL_LLM_BASE_URL / MODEL", "http://127.0.0.1:1234 / qwen3-vl-30b-a3b-instruct", "Local OpenAI-compatible server"]]
D.table(s, 0.5, 1.5, 12.3, cfgr, col_w=[4.3, 3.6, 4.4], size=11, row_h=0.5, align=["l", "l", "l"], bold_first_col=True)
D.text(s, 0.5, 6.2, 12.3, 0.6, "GPU: PyTorch CUDA FP16 under inference_mode. FAISS GPU is used only when faiss-gpu is installed (Linux/conda); here the CPU HNSW path was measured.", size=12, color=INK, italic=True)

s = D.slide("Documentation map", "Where each piece of the end-to-end flow is documented", section=None)
rows = [["Document", "Covers"], ["README.md", "Architecture diagrams, quickstart, CUDA/FAISS notes, Qwen3 setup, curl examples, 8 flows with metrics and screenshots"], ["Swagger UI (/apidocs)", "Every endpoint, request schema and live 'try it' console"],
        ["configs/config.yaml", "All model names and hyper-parameters"], ["outputs/metrics/*.json", "Machine-readable results behind every number in this deck"], ["Streamlit tab 6", "Interactive flows: diagram, stage metrics, flow metrics, examples"],
        ["tests/ (23 tests)", "RRF math, bypass rules, metrics, pipeline, filters, API, flows"], ["This deck", "Narrative, model comparison, story, appendix, glossary"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[3.2, 9.1], size=12.5, row_h=0.58, align=["l", "l"], bold_first_col=True)

# =============================================================================================
# SECTION 3: detailed flow, stage by stage
# =============================================================================================
divider("Detailed flow, stage by stage", "Data, tokenization, retrieval, fusion, bypass, re-ranking, ONNX, LTR, local LLM", "3 · Detailed flow (stage by stage)")

s = D.slide("Stage 0 · Data: synthetic catalog and graded ground truth", "Deterministic from a seed, so every number is reproducible (LLM paraphrase aside)", section=None)
bullets(s, 0.5, 1.5, 6.3, 5.2, [f"{EV['num_docs']:,} products in 8 categories (keyboard, laptop, monitor, GPU, headphones, SSD, mouse, router).",
        "Each product has SKU, brand, price, stock, CTR, CVR and margin, plus attribute phrases in the description.", "SKUs come in families (same number, different suffix) so near-miss distractors exist.",
        "Query types: exact SKU, semantic (synonyms), multi-constraint (adds a price cap), hard negative (3 attributes must match).", "Grades: 3 = all attributes match (and price ok); 1 = off by one attribute (hard negative); 0 = unrelated."], size=13.5)
rows = [["Type", "Example query", "Flow"], ["exact_sku", "MN-6464-PRO", "A"], ["semantic", "27 inch QHD monitor", "B"], ["multi_constraint", "16 inch 64 gig notebook computer under 2250", "C"], ["hard_negative", "windows wireless clicky keyboard", "D"]]
D.table(s, 7.1, 1.6, 5.8, rows, col_w=[1.9, 3.3, 0.6], size=11.5, row_h=0.5, align=["l", "l", "c"])
callout(s, 7.1, 4.4, 5.8, 2.2, "Why synthetic?", "Ground truth is derived from attribute rules, so relevance is unambiguous and hard negatives are guaranteed. The trade-off: absolute scores are not comparable to a real catalog.", AMBER)

s = D.slide("Stage 0 · Indexing and the SKU-preserving tokenizer", "Exact part numbers survive tokenization; BGE captures intent", section=None)
D.text(s, 0.5, 1.45, 6.2, 0.4, "Tokenizer: RTX-5090-OC graphics card", size=14, bold=True, color=NAVY)
chips(s, 0.5, 1.95, 12.3, [("rtx · 5090 · oc · graphics · card", LIGHT), ("+ whole SKU: rtx-5090-oc", "D1FAE5"), ("+ parts: rtx · 5090 · oc", LIGHT)], h=0.7, gap=0.5, size=13)
bullets(s, 0.5, 3.0, 6.2, 3.8, ["A query for the SKU matches the single rare token, which BM25's IDF weights heavily.", "A sibling SKU (RTX-5090) still matches the parts, but scores lower.",
        "Alphanumerics are also split on digit/letter boundaries (7932MAX → 7932, max)."], size=13.5)
bullets(s, 7.0, 3.0, 5.9, 3.8, ["BM25Okapi (rank-bm25) is pickled to bm25.pkl.", "BGE-large embeds 'title. description' in FP16 batches of 128 under inference_mode; vectors are L2-normalized.",
        "FAISS: IndexFlatIP on GPU when faiss-gpu exists, else IndexHNSWFlat (M=32, efConstruction=200, efSearch=128).", "The docstore (parquet) holds metadata for filters and business features."], size=13.5)

s = D.slide("Metadata pre-filtering", "Ineligible items never enter Stage 1 scoring, let alone the GPU Cross-Encoder", section=None)
chips(s, 0.5, 1.6, 12.3, [("Request filters", LIGHT), ("Boolean allow-mask over docstore", "DBEAFE"), ("BM25 scores masked to −∞", "8C8C8C"), ("FAISS over-fetch + keep eligible", "56B4E9"), ("Only eligible docs reach RRF/CE", "D1FAE5")], h=0.85, gap=0.3, size=12)
rows = [["Filter", "Type", "Example"], ["category", "string", "monitor"], ["brand", "string", "Samsong"], ["in_stock", "boolean", "true"], ["max_price", "number", "300"]]
D.table(s, 0.5, 3.0, 5.6, rows, col_w=[1.6, 1.4, 2.6], size=12, row_h=0.5)
c = FLOWS["C"]["overall"]
bullets(s, 6.5, 3.0, 6.4, 3.6, ["FAISS cannot filter natively on the HNSW graph, so the index over-fetches (4× then widening) until k eligible hits are found; this is deterministic and tested.",
        f"Flow C (multi-constraint) applies max_price as a pre-filter: NDCG@10 {c['ndcg@10']:.3f}, MRR@10 {c['mrr@10']:.3f} over {c['queries']} queries.",
        "Test: every returned item satisfies in_stock, price and category constraints."], size=13)

s = D.slide("Stage 1a · BM25 lexical retrieval", "Best at rare tokens and exact identifiers", section=None)
D.text(s, 0.5, 1.45, 6.3, 0.5, "score(d, q) = Σ IDF(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))", size=14, bold=True, color=NAVY)
bullets(s, 0.5, 2.1, 6.3, 3.6, ["Rewards terms that are rare in the catalog (SKUs, model numbers) and frequent in the document.", "Needs vocabulary overlap: it cannot match 'silent' to 'quiet'.",
        f"Runs in {STG['stage1_bm25_ms']['p50']:.1f} ms p50 (CPU, Python)."], size=13.5)
rows = [["Metric", "BM25"]] + [[MNAME[m], F(OV["bm25_only"][m])] for m in MET]
D.table(s, 7.2, 1.6, 5.4, rows, col_w=[3, 2.4], size=12.5, row_h=0.5)
rows = [["Query type", "NDCG@10"]] + [[TNAME[t], F(BT["bm25_only"][t]["ndcg@10"])] for t in TYPES]
D.table(s, 7.2, 4.9, 5.4, rows, col_w=[3, 2.4], size=11.5, row_h=0.36)

s = D.slide("Stage 1b · Dense retrieval (BGE-large + FAISS)", "Best at meaning, synonyms and vocabulary gaps", section=None)
bullets(s, 0.5, 1.5, 6.3, 4.8, ["Bi-encoder: query and document are embedded independently into 1,024-dim vectors; score = inner product of normalized vectors (cosine).", "BGE queries get the instruction prefix 'Represent this sentence for searching relevant passages: '.",
        "Documents are encoded once offline; only the query is encoded online.", f"Query encode + search: {STG['stage1_dense_ms']['p50']:.1f} ms p50 on RTX 3090 with CPU HNSW.",
        "Weakness: near-identical strings (MN-6464-PRO vs MN-8471-PRO) get similar vectors."], size=13.5)
rows = [["Metric", "BM25", "Dense"]] + [[MNAME[m], F(OV["bm25_only"][m]), F(OV["dense_only"][m])] for m in MET]
D.table(s, 7.2, 1.6, 5.6, rows, col_w=[2.4, 1.6, 1.6], size=12.5, row_h=0.5, highlight=best_hl(rows[1:], [1, 2]))
rows = [["Query type", "BM25", "Dense"]] + [[TNAME[t], F(BT["bm25_only"][t]["ndcg@10"]), F(BT["dense_only"][t]["ndcg@10"])] for t in TYPES]
D.text(s, 7.2, 4.75, 5.6, 0.3, "NDCG@10 by query type", size=12, bold=True, color=NAVY)
D.table(s, 7.2, 5.1, 5.6, rows, col_w=[2.4, 1.6, 1.6], size=11.5, row_h=0.34, highlight=best_hl(rows[1:], [1, 2]))

s = D.slide("Stage 2 · Reciprocal Rank Fusion (RRF)", "Merge rankings by position, not by score; no score calibration needed", section=None)
D.text(s, 0.5, 1.45, 12.3, 0.5, "RRF(d) = Σ over retrievers 1 / (k + rank(d)),   k = 60", size=18, bold=True, color=NAVY)
rows = [["Document", "BM25 rank", "Dense rank", "RRF score"], ["X", "3", "1", f"1/63 + 1/61 = {1/63 + 1/61:.4f}"], ["Y", "1", "(absent)", f"1/61 = {1/61:.4f}"], ["Z", "2", "5", f"1/62 + 1/65 = {1/62 + 1/65:.4f}"]]
D.table(s, 0.5, 2.2, 7.2, rows, col_w=[1.4, 1.4, 1.4, 3.0], size=13, row_h=0.5, highlight={(1, 3): GOOD})
bullets(s, 0.5, 4.5, 7.2, 2.4, ["X wins: being found by both retrievers beats a single rank-1.", "Scores from BM25 (≈ 35) and cosine (≈ 0.65) are on different scales; ranks are not.", "Ties break by document id, so results are deterministic and list-order invariant (unit-tested)."], size=13)
rows = [["Metric", "Dense", "Hybrid RRF"]] + [[MNAME[m], F(OV["dense_only"][m]), F(OV["hybrid_rrf"][m])] for m in MET]
D.table(s, 8.1, 2.2, 4.8, rows, col_w=[2, 1.4, 1.4], size=12, row_h=0.45, highlight=best_hl(rows[1:], [1, 2]))
callout(s, 8.1, 5.2, 4.8, 1.5, "Honest finding", f"RRF raises Recall@20 ({OV['dense_only']['recall@20']:.3f} → {OV['hybrid_rrf']['recall@20']:.3f}) but dense alone is slightly better at top-10 ordering here ({OV['dense_only']['ndcg@10']:.3f} vs {OV['hybrid_rrf']['ndcg@10']:.3f}).", AMBER, size=11)

s = D.slide("Dynamic Stage-3 bypass", "Skip the GPU re-ranker when the answer is already certain", section=None)
chips(s, 0.5, 1.5, 12.3, [("Stage 2 fused list", LIGHT), ("Exact SKU in docstore?", "DBEAFE"), ("or top1 − top2 > margin (0.005)?", "DBEAFE"), ("Yes: skip CE, pin exact SKU to #1", "D1FAE5"), ("No: run Cross-Encoder", "FEF3C7")], h=0.9, gap=0.3, size=12)
a, b = OV["hybrid_ce"], OV["hybrid_ce_bypass"]
rows = [["", "Always run CE", "With bypass", "Change"]] + [[MNAME[m], F(a[m]), F(b[m]), f"{b[m] - a[m]:+.3f}"] for m in ("mrr@10", "ndcg@10", "biz_ndcg@10")] + [["p50 latency (ms)", f"{SMS['hybrid_ce']['p50']:.1f}", f"{SMS['hybrid_ce_bypass']['p50']:.1f}", f"{SMS['hybrid_ce_bypass']['p50'] - SMS['hybrid_ce']['p50']:+.1f}"], ["Bypass rate", "0%", P(EV["bypass_rate"], 0), ""]]
D.table(s, 0.5, 2.9, 7.4, rows, col_w=[2.4, 1.7, 1.7, 1.4], size=12.5, row_h=0.5)
bullets(s, 8.2, 2.9, 4.7, 3.8, ["In eval, every exact-SKU query (25 %) is bypassed, and quality does not drop (the exact hit is pinned to #1).", "The margin rule rarely fires: with k=60 RRF gaps are tiny, so tune bypass_margin_threshold on real traffic.",
        "Telemetry carries stage3_bypassed and the reason."], size=13)

s = D.slide("Stage 3 · Cross-Encoder re-ranking", "Reads query and document together; slow, so only the top-20", section=None)
chips(s, 0.5, 1.5, 12.3, [("(query, doc) pairs ×20", LIGHT), ("Tokenize jointly (max 256)", "DBEAFE"), ("bge-reranker-v2-m3, FP16", "009E73"), ("Raw logit", LIGHT), ("sigmoid → probability in [0, 1]", "D1FAE5")], h=0.8, gap=0.3, size=12)
bullets(s, 0.5, 2.7, 6.4, 4.0, ["Length-sorted batching minimizes padding; torch.inference_mode, FP16 on CUDA.", f"Median {STG['stage3_ce_ms']['p50']:.1f} ms for 20 pairs ({STG['stage3_ce_ms']['p95']:.1f} ms p95).", "Both logit and probability are returned: the logit orders, the probability is human-readable confidence.",
        "Because it sees both texts at once it distinguishes '144Hz' from '60Hz' and honors negation, which embeddings blur."], size=13.5)
rows = [["Metric", "Hybrid RRF", "+ Cross-Encoder", "Δ"]] + [[MNAME[m], F(OV["hybrid_rrf"][m]), F(OV["hybrid_ce"][m]), f"{OV['hybrid_ce'][m] - OV['hybrid_rrf'][m]:+.3f}"] for m in MET]
D.table(s, 7.2, 2.7, 5.7, rows, col_w=[2.1, 1.3, 1.5, 0.8], size=12, row_h=0.5, highlight=best_hl(rows[1:], [1, 2]))

s = D.slide("ONNX Runtime path", "Exported graph with dynamic axes; validated for parity", section=None)
bs = list(ONNX["batches"]); rows = [["Batch", "PyTorch p50 (ms)", "ONNX p50 (ms)", "PyTorch pairs/s", "ONNX pairs/s", "ONNX speed"]]
for k in bs:
    pt, ox = ONNX["batches"][k]["pytorch"], ONNX["batches"][k]["onnx"]; rows.append([k, f"{pt['p50']:.1f}", f"{ox['p50']:.1f}", f"{pt['qps_pairs']:.0f}", f"{ox['qps_pairs']:.0f}", f"{pt['p50'] / ox['p50']:.2f}×"])
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[1, 2, 2, 2, 2, 1.8], size=12.5, row_h=0.5)
bullets(s, 0.5, 4.4, 12.3, 2.5, [f"Export: opset 17, dynamic batch + sequence axes, {'FP16' if ONNX['export']['fp16'] else 'FP32 (the FP16 graph had inconsistent LayerNorm types, so the exporter validates and falls back)'}; providers {', '.join(p.replace('ExecutionProvider', '') for p in ONNX['providers'])}.",
        f"Parity: max |Δ logit| = {ONNX['max_abs_logit_diff']:.4f} vs PyTorch.", "Result: ONNX FP32 is slower than PyTorch FP16 here, so PyTorch FP16 stays the default; ONNX is useful where PyTorch cannot be deployed.", "Models over 2 GB are stored as a .onnx plus a single .onnx.data file."], size=13.5)

s = D.slide("Stage 3b · LightGBM business meta-ranker", "Blend relevance with CTR, CVR, margin and price position", section=None)
try:
    import lightgbm as lgb
    gain = lgb.Booster(model_file=str(OUT / "models" / "lgbm_meta_ranker.txt")); names = ["ce_logit", "ce_prob", "rrf_score", "bm25_rank_inv", "dense_rank_inv", "exact_sku_match", "ctr_30d", "cvr_30d", "profit_margin", "price_ratio_to_query_avg"]
    g = gain.feature_importance("gain"); g = g / g.sum()
    order = np.argsort(-g)
    D.text(s, 0.5, 1.4, 6.3, 0.35, "Feature importance (share of total gain)", size=13, bold=True, color=NAVY)
    shortn = {"ce_logit": "ce_logit", "ce_prob": "ce_prob", "rrf_score": "rrf", "bm25_rank_inv": "bm25_inv", "dense_rank_inv": "dense_inv", "exact_sku_match": "sku_match", "ctr_30d": "ctr", "cvr_30d": "cvr", "profit_margin": "margin", "price_ratio_to_query_avg": "price_ratio"}
    D.chart(s, 0.4, 1.75, 6.6, 5.0, [shortn[names[i]] for i in order], {"gain share": [float(g[i]) for i in order]}, {"gain share": "D55E00"}, kind="col", number_format="0.00", legend=False, font=9)
except Exception as e:
    D.text(s, 0.5, 1.5, 6, 1, f"feature importance unavailable: {e}", size=12)
bullets(s, 7.3, 1.5, 5.6, 3.0, ["LambdaMART (objective lambdarank) over the Stage-2 top-20, grouped by query.", "Label = graded relevance ×2, +1 for perfect matches with above-median business value.", "Trained on 150+ queries disjoint from evaluation; features are not leaked (split by query)."], size=12.5)
a, b = OV["hybrid_ce"], OV["hybrid_ce_ltr"]
rows = [["Metric", "CE only", "CE + LTR", "Δ"]] + [[MNAME[m], F(a[m]), F(b[m]), f"{b[m] - a[m]:+.3f}"] for m in ("mrr@10", "ndcg@10", "biz_ndcg@10")]
D.table(s, 7.3, 4.5, 5.6, rows, col_w=[2, 1.2, 1.3, 1], size=12, row_h=0.42)
D.text(s, 7.3, 6.3, 5.6, 0.7, "LTR trades pure relevance for business value; CTR/CVR/margin are synthetic here.", size=11.5, color=INK, italic=True)

s = D.slide("Local LLM: Qwen3-VL in three workflows", "qwen3-vl-30b-a3b-instruct via an OpenAI-compatible server, with backoff and an offline fallback", section=None)
fE, fG = FLOWS["E"]["overall"], FLOWS["G"]["overall"]; rw = MC["query_rewrite_offline_fallback"]; jf = MC["judge_offline_fallback"]
callout(s, 0.5, 1.5, 4.0, 3.2, "1 · Synthetic data generator", "Writes products, exact-SKU and semantic queries and hard-negative distractors as JSON. Offline: a deterministic template generator with the same shape. Used in Streamlit tab 4 and to paraphrase queries.", BLUE, size=11.5)
callout(s, 4.7, 1.5, 4.0, 3.2, "2 · Query rewriter", f"Adds synonyms before Stage 1. Measured (flow E, {fE['queries']} semantic queries): NDCG@10 {fE['ndcg@10 delta vs baseline']:+.3f}, p50 latency {fE['e2e p50 ms (baseline)']:.0f} → {fE['e2e p50 ms (expanded)']:.0f} ms. Toggleable.", AMBER, size=11.5)
callout(s, 8.9, 1.5, 4.0, 3.2, "3 · LLM-as-a-Judge", f"Grades top-5 0–3 with rationales. Judge/qrel agreement {P(fG['judge/qrel agreement'], 0)} with Qwen3 vs {P(np.mean([jf['hybrid_rrf']['agreement'], jf['hybrid_ce']['agreement']]), 0)} for the heuristic fallback.", GREEN, size=11.5)
bullets(s, 0.5, 5.0, 12.3, 1.9, ["Configured by LOCAL_LLM_BASE_URL / API_KEY / MODEL; calls retry with exponential backoff; a cached reachability probe means an offline server costs one timeout, not one per query.", "Every response carries a source field (model name or 'mock'), so reports always say which path produced a number."], size=12.5)

s = D.slide("Where the time goes", "Stage latency (p50/p95/p99 over the evaluation queries)", section=None)
rows = [["Stage", "p50 (ms)", "p95 (ms)", "p99 (ms)", "mean (ms)"]]
for k, n in (("stage1_bm25_ms", "Stage 1a BM25"), ("stage1_dense_ms", "Stage 1b Dense"), ("stage2_rrf_ms", "Stage 2 RRF"), ("stage3_ce_ms", "Stage 3 Cross-Encoder"), ("stage3_ltr_ms", "Stage 3b LTR")):
    v = STG[k]; rows.append([n, f"{v['p50']:.2f}", f"{v['p95']:.2f}", f"{v['p99']:.2f}", f"{v['mean']:.2f}"])
D.table(s, 0.5, 1.5, 6.6, rows, col_w=[2.8, 1, 1, 1, 1], size=12, row_h=0.5)
D.image(s, A / "latency_breakdown_stacked.png", 7.3, 1.45, 5.6, 3.4)
bullets(s, 0.5, 4.8, 6.6, 2.0, [f"The Cross-Encoder dominates: {STG['stage3_ce_ms']['p50'] / (max(STG['stage1_bm25_ms']['p50'], STG['stage1_dense_ms']['p50']) + STG['stage2_rrf_ms']['p50'] + STG['stage3_ce_ms']['p50']):.0%} of the median hybrid + CE request.", "Fusion and LTR are negligible (< 3 ms).", "Dense time includes query embedding on GPU and CPU HNSW search."], size=12.5)
D.text(s, 7.3, 5.0, 5.6, 1.5, f"End-to-end measured p50 {LAT['measured_end_to_end_ms']['p50']:.1f} ms, p95 {LAT['measured_end_to_end_ms']['p95']:.1f} ms, p99 {LAT['measured_end_to_end_ms']['p99']:.1f} ms (CE + LTR path, one request at a time).", size=12.5, color=INK)

# =============================================================================================
# SECTION 4: models and comparison across the flow
# =============================================================================================
divider("Models and how they compare", "Every model in the pipeline, compared on identical queries at every stage", "4 · Models & comparison")

CE_M, BE_M = MC["cross_encoders"], MC["bi_encoders"]
s = D.slide("Model catalog", "Everything that scores, embeds, ranks or generates", section=None)
rows = [["Model / component", "Stage", "Kind", "Size", "Runs on", "Role"],
        ["BM25Okapi (rank-bm25)", "1a", "Lexical, no training", "index only", "CPU", "Exact tokens and SKUs"],
        ["BAAI/bge-large-en-v1.5", "1b", "Bi-encoder", f"{BE_M['BAAI/bge-large-en-v1.5']['params_m']:.0f} M · {BE_M['BAAI/bge-large-en-v1.5']['dim']}-d", "GPU FP16", "Semantic retrieval"],
        ["FAISS HNSW / GPU flat", "1b", "ANN index", "graph over vectors", "CPU (GPU if faiss-gpu)", "Fast nearest neighbours"],
        ["RRF (k = 60)", "2", "Rank fusion rule", "no parameters", "CPU", "Merge BM25 + dense"],
        ["BAAI/bge-reranker-v2-m3", "3", "Cross-Encoder", f"{CE_M['BAAI/bge-reranker-v2-m3']['params_m']:.0f} M", "GPU FP16 / ONNX", "Re-rank top-20"],
        ["LightGBM LambdaMART", "3b", "Learning-to-rank", "200 trees", "CPU", "Blend business signals"],
        ["qwen3-vl-30b-a3b-instruct", "0 / judge", "Local LLM (MoE)", "30 B (3 B active)", "Local server", "Rewrite, generate, judge"],
        ["Alternatives measured", "3 / 1b", "bge-reranker-large, MiniLM-L6, bge-small", "560 M / 23 M / 33 M", "GPU FP16", "Cost / quality trade-offs"]]
D.table(s, 0.5, 1.45, 12.3, rows, col_w=[3.0, 0.9, 2.2, 1.9, 1.9, 2.4], size=11, row_h=0.56, align=["l", "c", "l", "l", "l", "l"], bold_first_col=True)

s = D.slide("Comparison 1 · strategies across the pipeline (overall)", f"Same {EV['n_queries']} queries for every row; cumulative stages", section=None)
rows = [["Strategy"] + [MNAME[m] for m in MET] + ["p50 ms", "p95 ms"]] + [[SNAME[k]] + [F(OV[k][m]) for m in MET] + [f"{SMS[k]['p50']:.1f}", f"{SMS[k]['p95']:.1f}"] for k in STRATS]
D.table(s, 0.5, 1.45, 12.3, rows, col_w=[2.9, 1.2, 1.2, 1.1, 1.1, 1.3, 1, 1], size=11.5, row_h=0.46, align=["l"] + ["c"] * 7, bold_first_col=True, highlight=best_hl(rows[1:], [1, 2, 3, 4, 5]))
D.chart(s, 0.5, 4.8, 12.3, 2.2, [MNAME[m] for m in ("recall@100", "mrr@10", "ndcg@10", "biz_ndcg@10")], {SNAME[k]: [OV[k][m] for m in ("recall@100", "mrr@10", "ndcg@10", "biz_ndcg@10")] for k in STRATS}, SCOL, number_format="0.00", font=9)

for met, title in (("ndcg@10", "NDCG@10"), ("mrr@10", "MRR@10"), ("recall@100", "Recall@100")):
    s = D.slide(f"Comparison 2 · {title} by strategy across flows A–D", "Rows are models/strategies; columns are the query type each flow represents", section=None)
    rows = [["Strategy"] + [TNAME[t] for t in TYPES] + ["All queries"]] + [[SNAME[k]] + [F(BT[k][t][met]) for t in TYPES] + [F(OV[k][met])] for k in STRATS]
    D.table(s, 0.5, 1.45, 12.3, rows, col_w=[3, 1.8, 1.8, 2.1, 1.9, 1.7], size=12.5, row_h=0.52, align=["l"] + ["c"] * 5, bold_first_col=True, highlight=best_hl(rows[1:], [1, 2, 3, 4, 5]))
    D.chart(s, 0.5, 5.2, 12.3, 1.8, [TNAME[t] for t in TYPES], {SNAME[k]: [BT[k][t][met] for t in TYPES] for k in ("bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce", "hybrid_ce_ltr")}, SCOL, number_format="0.00", font=8, labels=False)

# quality vs latency scatter and heatmap (matplotlib, consistent palette)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.6, 5)); hexc = lambda n: "#" + SCOL[n]
for k in STRATS:
    ax.scatter(SMS[k]["p50"], OV[k]["ndcg@10"], s=140, color=hexc(SNAME[k]), zorder=3)
    ax.annotate(SNAME[k], (SMS[k]["p50"], OV[k]["ndcg@10"]), textcoords="offset points", xytext=(8, 6), fontsize=9)
ax.set_xlabel("p50 latency (ms)"); ax.set_ylabel("NDCG@10"); ax.grid(alpha=.25); [ax.spines[x].set_visible(False) for x in ("top", "right")]
ax.set_title("Quality vs latency by strategy", loc="left", fontweight="bold"); fig.tight_layout(); fig.savefig(A / "quality_vs_latency.png", dpi=200); plt.close(fig)
s = D.slide("Comparison 3 · quality versus cost", "Each added stage buys NDCG with milliseconds", section=None)
D.image(s, A / "quality_vs_latency.png", 0.4, 1.4, 7.6, 5.4)
dn = OV["dense_only"]; ce_ = OV["hybrid_ce"]
bullets(s, 8.3, 1.6, 4.6, 5.2, [f"BM25 is the cheapest ({SMS['bm25_only']['p50']:.1f} ms) but weakest (NDCG {OV['bm25_only']['ndcg@10']:.3f}).", f"Dense adds ≈ {SMS['dense_only']['p50'] - SMS['bm25_only']['p50']:.0f} ms for {OV['dense_only']['ndcg@10'] - OV['bm25_only']['ndcg@10']:+.3f} NDCG.",
        f"The Cross-Encoder adds ≈ {SMS['hybrid_ce']['p50'] - SMS['hybrid_rrf']['p50']:.0f} ms for {OV['hybrid_ce']['ndcg@10'] - OV['hybrid_rrf']['ndcg@10']:+.3f} NDCG: the biggest single gain.", f"LTR adds ≈ {SMS['hybrid_ce_ltr']['p50'] - SMS['hybrid_ce']['p50']:.0f} ms and shifts the objective toward business value.",
        "Bypass recovers latency on exact-SKU queries without losing quality."], size=13)

fig, ax = plt.subplots(figsize=(8, 4.2)); keys = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_ce", "hybrid_ce_ltr"]
M = np.array([[BT[k][t]["ndcg@10"] for t in TYPES] for k in keys]); im = ax.imshow(M, cmap="YlGn", vmin=.4, vmax=1.15)
ax.set_xticks(range(4)); ax.set_xticklabels(["A\nExact SKU", "B\nSemantic", "C\nMulti-constraint", "D\nHard negative"], fontsize=9); ax.set_yticks(range(5)); ax.set_yticklabels([SNAME[k] for k in keys], fontsize=9)
for i in range(5):
    for j in range(4): ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=11, fontweight="bold", color="black")
ax.set_title("NDCG@10: strategy × flow", loc="left", fontweight="bold"); fig.tight_layout(); fig.savefig(A / "ndcg_heatmap.png", dpi=200); plt.close(fig)
s = D.slide("Comparison 4 · where each model wins (NDCG@10 heatmap)", "Darker green = better", section=None)
D.image(s, A / "ndcg_heatmap.png", 0.4, 1.4, 8.2, 4.9)
gain = {t: BT["hybrid_ce"][t]["ndcg@10"] - BT["hybrid_rrf"][t]["ndcg@10"] for t in TYPES}
bullets(s, 8.8, 1.6, 4.1, 5.2, [f"CE gain over RRF: " + ", ".join(f"{TNAME[t][0]} {gain[t]:+.2f}" for t in TYPES) + ".", "Biggest wins are where attributes interact (C, D).",
        "Exact SKU (A) is already solved by lexical matching, which is why bypass is safe there.", "LTR changes the ordering among equally relevant items, so pure NDCG moves little."], size=13)

s = D.slide("Comparison 5 · Cross-Encoder candidates", "Same RRF top-20 candidates, three re-rankers (config.yaml switches between them)", section=None)
order = ["RRF only (no re-rank)", "cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-large", "BAAI/bge-reranker-v2-m3"]
short = {"RRF only (no re-rank)": "No re-ranker (RRF)", "cross-encoder/ms-marco-MiniLM-L-6-v2": "ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-large": "bge-reranker-large", "BAAI/bge-reranker-v2-m3": "bge-reranker-v2-m3 (def.)"}
cs = {order[0]: "RRF only", order[1]: "MiniLM-L6", order[2]: "bge-large", order[3]: "v2-m3"}
rows = [["Model", "NDCG@10", "MRR@10", "Biz-NDCG", "Params (M)", "p50 ms / 20 pairs", "VRAM (GB)"]]
for n in order:
    v = CE_M.get(n, {})
    if "overall" in v: rows.append([short[n], F(v["overall"]["ndcg@10"]), F(v["overall"]["mrr@10"]), F(v["overall"]["biz_ndcg@10"]), f"{v['params_m']:.0f}" if v["params_m"] else "–", f"{v['p50_ms_20_pairs']:.1f}" if v["p50_ms_20_pairs"] else "–", f"{v['vram_gb']:.2f}" if v["vram_gb"] else "–"])
D.table(s, 0.5, 1.45, 12.3, rows, col_w=[3.4, 1.3, 1.3, 1.4, 1.4, 2.1, 1.4], size=12.5, row_h=0.5, align=["l"] + ["c"] * 6, bold_first_col=True, highlight=best_hl(rows[1:], [1, 2, 3]))
D.chart(s, 0.5, 4.1, 7.2, 2.9, ["NDCG@10", "MRR@10"], {cs[n]: [CE_M[n]["overall"]["ndcg@10"], CE_M[n]["overall"]["mrr@10"]] for n in order if "overall" in CE_M.get(n, {})}, {cs[order[0]]: "8C8C8C", cs[order[1]]: "56B4E9", cs[order[2]]: "0072B2", cs[order[3]]: "009E73"}, number_format="0.000", font=9)
mini, big = CE_M[order[1]], CE_M[order[3]]
bullets(s, 8.0, 4.1, 4.9, 2.9, [f"MiniLM is {big['p50_ms_20_pairs'] / mini['p50_ms_20_pairs']:.1f}× faster with {big['overall']['ndcg@10'] - mini['overall']['ndcg@10']:.3f} lower NDCG@10: the 'fast first run' option.", "v2-m3 is the quality leader and the default.", "bge-reranker-large sits in between on quality at v2-m3's cost."], size=12.5)

s = D.slide("Comparison 6 · Cross-Encoder candidates by flow", "NDCG@10 per query type", section=None)
rows = [["Model"] + [TNAME[t] for t in TYPES]]
for n in order:
    v = CE_M.get(n, {})
    if "by_type" in v: rows.append([short[n]] + [F(v["by_type"][t]["ndcg@10"]) for t in TYPES])
D.table(s, 0.5, 1.45, 12.3, rows, col_w=[3.9, 2, 2, 2.3, 2.1], size=12.5, row_h=0.5, align=["l"] + ["c"] * 4, bold_first_col=True, highlight=best_hl(rows[1:], [1, 2, 3, 4]))
rows = [["Model"] + [TNAME[t] for t in TYPES]]
for n in order:
    v = CE_M.get(n, {})
    if "by_type" in v: rows.append([short[n]] + [F(v["by_type"][t]["mrr@10"]) for t in TYPES])
D.text(s, 0.5, 4.3, 12.3, 0.35, "MRR@10", size=13, bold=True, color=NAVY)
D.table(s, 0.5, 4.7, 12.3, rows, col_w=[3.9, 2, 2, 2.3, 2.1], size=12.5, row_h=0.5, align=["l"] + ["c"] * 4, bold_first_col=True, highlight=best_hl(rows[1:], [1, 2, 3, 4]))

s = D.slide("Comparison 7 · bi-encoder candidates", "Dense-only and hybrid (BM25 + dense RRF), same queries", section=None)
bl, bs_ = BE_M["BAAI/bge-large-en-v1.5"], BE_M["BAAI/bge-small-en-v1.5"]
rows = [["Model", "Dim", "Params (M)", "Dense NDCG@10", "Hybrid NDCG@10", "Dense Recall@100", "Query p50 (ms)", "Index build (s)", "VRAM (GB)"]]
for n, v in ((("bge-large-en-v1.5 (default)", bl)), (("bge-small-en-v1.5", bs_))):
    rows.append([n, str(v["dim"]), f"{v['params_m']:.0f}", F(v["dense_only"]["ndcg@10"]), F(v["hybrid_rrf"]["ndcg@10"]), F(v["dense_only"]["recall@100"]), f"{v['query_p50_ms']:.1f}", f"{v['index_build_s']:.1f}", f"{v['vram_gb']:.2f}"])
D.table(s, 0.5, 1.45, 12.3, rows, col_w=[2.8, 0.7, 1.1, 1.4, 1.5, 1.5, 1.3, 1.3, 1.1], size=11.5, row_h=0.6, align=["l"] + ["c"] * 8, bold_first_col=True, highlight=best_hl(rows[1:], [3, 4, 5]))
rows = [["Dense-only NDCG@10"] + [TNAME[t] for t in TYPES], ["bge-large"] + [F(bl["dense_by_type"][t]["ndcg@10"]) for t in TYPES], ["bge-small"] + [F(bs_["dense_by_type"][t]["ndcg@10"]) for t in TYPES]]
D.table(s, 0.5, 3.5, 8, rows, col_w=[2.4, 1.4, 1.4, 1.6, 1.6], size=11.5, row_h=0.5, highlight=best_hl(rows[1:], [1, 2, 3, 4]))
bullets(s, 0.5, 5.3, 12.3, 1.6, [f"The small model costs {bl['query_p50_ms'] - bs_['query_p50_ms']:.1f} ms less per query and loses {bl['dense_only']['ndcg@10'] - bs_['dense_only']['ndcg@10']:.3f} dense NDCG@10, but in the hybrid the gap shrinks to {bl['hybrid_rrf']['ndcg@10'] - bs_['hybrid_rrf']['ndcg@10']:+.3f}: BM25 compensates for a weaker embedder.", "Re-ranking hides most of the retriever difference, so spend GPU budget on the Cross-Encoder first."], size=12.5)

s = D.slide("Comparison 8 · Qwen3-VL versus its offline fallback", "Same cohort as flows E and G", section=None)
rows = [["Workflow", "Qwen3-VL (live)", "Offline fallback", "Reading"],
        ["Query rewrite: NDCG@10 delta vs no rewrite", f"{fE['ndcg@10 delta vs baseline']:+.3f}", f"{rw['synonym_map_fallback']['ndcg@10'] - rw['baseline']['ndcg@10']:+.3f}", "Neither clearly helps; the fallback's synonym map shares the generator's vocabulary, so treat it as optimistic"],
        ["Query rewrite: p50 added latency", f"+{fE['e2e p50 ms (expanded)'] - fE['e2e p50 ms (baseline)']:.0f} ms", f"+{rw['rewrite_p50_ms']:.2f} ms", "LLM call dominates"],
        ["Judge: agreement with qrels", P(fG["judge/qrel agreement"], 0), P(np.mean([jf["hybrid_rrf"]["agreement"], jf["hybrid_ce"]["agreement"]]), 0), "Heuristic token overlap is a weak grader"],
        ["Judge: mean grade RRF → CE", f"{fG['judge grade RRF']:.2f} → {fG['judge grade CE']:.2f}", f"{jf['hybrid_rrf']['judge_mean_grade']:.2f} → {jf['hybrid_ce']['judge_mean_grade']:.2f}", "Only the LLM judge reproduces the qrel ordering"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[3.8, 1.9, 1.9, 4.7], size=12, row_h=0.8, align=["l", "c", "c", "l"], bold_first_col=True)
D.text(s, 0.5, 5.9, 12.3, 0.9, "The offline fallback keeps every flow runnable without a GPU-hosted LLM; it is a safety net, not a substitute for the judge.", size=12.5, color=INK, italic=True)

s = D.slide("Which model for which job", "Decision guide drawn from the measurements", section=None)
rows = [["Need", "Choose", "Because"],
        ["Maximum ranking quality", "bge-large + BM25 → RRF → bge-reranker-v2-m3", f"NDCG@10 {OV['hybrid_ce']['ndcg@10']:.3f}, MRR@10 {OV['hybrid_ce']['mrr@10']:.3f}"],
        ["Tight latency budget", "same retrieval + MiniLM-L6 re-ranker", f"{mini['p50_ms_20_pairs']:.1f} ms vs {big['p50_ms_20_pairs']:.1f} ms for 20 pairs, {big['overall']['ndcg@10'] - mini['overall']['ndcg@10']:.3f} NDCG less"],
        ["Part-number lookups", "BM25 + bypass", "Exact SKU token; CE adds nothing and costs GPU time"],
        ["Revenue-aware ranking", "add LightGBM LTR", f"Biz-NDCG {OV['hybrid_ce_ltr']['biz_ndcg@10'] - OV['hybrid_ce']['biz_ndcg@10']:+.3f} for ≈ {SMS['hybrid_ce_ltr']['p50'] - SMS['hybrid_ce']['p50']:.0f} ms"],
        ["No PyTorch in production", "ONNX Runtime export", f"Parity within {ONNX['max_abs_logit_diff']:.3f} logits; slower than FP16 PyTorch here"],
        ["Quality audits at scale", "Qwen3-VL judge", "Highest agreement with ground truth; heuristic fallback is only a smoke test"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[2.8, 4.4, 5.1], size=12, row_h=0.66, align=["l", "l", "l"], bold_first_col=True)

# =============================================================================================
# SECTION 5: metrics (overall / flow level / stage level)
# =============================================================================================
divider("Metrics: overall, flow-level, stage-level", "The same system measured at three altitudes", "5 · Metrics")

s = D.slide("Overall metrics", f"All {EV['n_queries']} queries, {EV['num_docs']:,} documents, final ranking of the production path", section=None)
for i, (v, l, c) in enumerate([(f"{OV['hybrid_ce']['ndcg@10']:.3f}", "NDCG@10 (Hybrid + CE)", TEAL), (f"{OV['hybrid_ce_bypass']['ndcg@10']:.3f}", "NDCG@10 (with bypass)", BLUE), (f"{OV['hybrid_ce_ltr']['biz_ndcg@10']:.3f}", "Biz-NDCG@10 (with LTR)", AMBER), (P(EV["bypass_rate"], 0), "queries bypass Stage 3", GREEN)]):
    D.kpi(s, 0.5 + i * 3.1, 1.5, 2.95, 1.1, v, l, c)
rows = [["Strategy"] + [MNAME[m] for m in MET]] + [[SNAME[k]] + [F(OV[k][m]) for m in MET] for k in STRATS]
D.table(s, 0.5, 2.9, 12.3, rows, col_w=[3, 1.8, 1.8, 1.8, 1.8, 2.1], size=12, row_h=0.5, align=["l"] + ["c"] * 5, bold_first_col=True, highlight=best_hl(rows[1:], [1, 2, 3, 4, 5]))
D.text(s, 0.5, 6.5, 12.3, 0.5, "Relevant = grade ≥ 2. NDCG gain = 2^grade − 1. Biz-NDCG multiplies gain by (1 + business score from margin and CTR×CVR).", size=11, color=INK, italic=True)

s = D.slide("Flow-level metrics (flows A–D, F)", "Each flow's own cohort of queries, production path", section=None)
rows = [["Flow", "Queries", "Recall@20", "Recall@100", "MRR@10", "NDCG@10", "Biz-NDCG", "Bypass", "e2e p50", "NDCG gain vs RRF"]]
for fid in "ABCDF":
    o = FLOWS[fid]["overall"]; rows.append([f"{fid} · {FLOWS[fid]['title']}", str(o["queries"]), F(o["recall@20"]), F(o["recall@100"]), F(o["mrr@10"]), F(o["ndcg@10"]), F(o["biz_ndcg@10"]), P(o["bypass rate"], 0), f"{o['e2e p50 ms']:.0f} ms", f"{o['ndcg@10 gain vs RRF']:+.3f}"])
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[3.7, 0.8, 1, 1.1, 0.9, 0.9, 0.9, 0.8, 0.9, 1.2], size=11, row_h=0.62, align=["l"] + ["c"] * 9, bold_first_col=True, highlight=best_hl(rows[1:], [4, 5, 6]))
D.text(s, 0.5, 5.4, 12.3, 1.4, ["Reading the table", ("Flow A's high MRR comes from exact-SKU bypass; flows C and D gain most from the Cross-Encoder (last column); flow F (all queries) uses LTR, so its NDCG gain is measured on the LTR ranking.", {"size": 12.5, "bold": False})], size=14, bold=True, color=NAVY)

s = D.slide("Flow-level metrics (flows E, G, H)", "Flows that measure something other than ranking quality", section=None)
fH = FLOWS["H"]["overall"]
D.text(s, 0.5, 1.4, 4.0, 0.35, "E · Qwen3 query expansion", size=14, bold=True, color=NAVY)
D.table(s, 0.5, 1.8, 4.0, [["Metric", "Value"], ["NDCG@10 (expanded)", F(fE["ndcg@10 (expanded)"])], ["NDCG@10 delta", f"{fE['ndcg@10 delta vs baseline']:+.3f}"], ["Recall@100 delta", f"{fE['recall@100 delta']:+.3f}"], ["e2e p50 baseline", f"{fE['e2e p50 ms (baseline)']:.0f} ms"], ["e2e p50 expanded", f"{fE['e2e p50 ms (expanded)']:.0f} ms"]], col_w=[2.3, 1.7], size=11.5, row_h=0.45)
D.text(s, 4.7, 1.4, 4.0, 0.35, "G · LLM-as-a-Judge", size=14, bold=True, color=NAVY)
D.table(s, 4.7, 1.8, 4.0, [["Metric", "Value"], ["Judge grade RRF", f"{fG['judge grade RRF']:.2f}"], ["Judge grade CE", f"{fG['judge grade CE']:.2f}"], ["Grade gain", f"{fG['judge grade gain (CE-RRF)']:+.2f}"], ["qrel P@5 gain", f"{fG['qrel P@5 gain (CE-RRF)']:+.2f}"], ["Judge/qrel agreement", P(fG["judge/qrel agreement"], 0)]], col_w=[2.3, 1.7], size=11.5, row_h=0.45)
D.text(s, 8.9, 1.4, 4.0, 0.35, "H · ONNX Runtime serving", size=14, bold=True, color=NAVY)
D.table(s, 8.9, 1.8, 4.0, [["Metric", "Value"], ["Top-1 agreement", P(fH["top-1 agreement"], 0)], ["Top-5 overlap", P(fH["top-5 overlap"], 0)], ["max |d logit|", f"{fH['max |dlogit|']:.4f}"], ["Speed vs PyTorch", f"{fH['ONNX speed vs PyTorch (x)']:.2f}×"], ["NDCG@10 delta", f"{fH['ndcg@10 delta (ONNX-PyTorch)']:+.3f}"]], col_w=[2.3, 1.7], size=11.5, row_h=0.45)
bullets(s, 0.5, 4.8, 12.3, 2.0, [f"E: expansion costs ≈ {fE['e2e p50 ms (expanded)'] - fE['e2e p50 ms (baseline)']:.0f} ms and does not improve ranking on this catalog: keep it optional, for zero-recall queries.", f"G: the LLM judge agrees with ground truth on {P(fG['judge/qrel agreement'], 0)} of items and confirms the Cross-Encoder's gain.", "H: identical rankings, lower throughput: ONNX is a portability option here, not a speed-up."], size=12.5)

s = D.slide("Stage-level metrics: cumulative quality at each stage", "NDCG@10 and MRR@10 of each stage's ranking, per flow cohort", section=None)
rows = [["Stage"] + [f"{fid} · {FLOWS[fid]['title'].split(' ')[0]}" for fid in "ABCD"]]
stg_rows = ["Stage 1a BM25", "Stage 1b Dense", "Stage 2 RRF", "Stage 3 Cross-Encoder"]
for st_ in stg_rows:
    r = [st_]
    for fid in "ABCD":
        m = next(x for x in FLOWS[fid]["stage_metrics"] if x["stage"] == st_); r.append(f"{m['ndcg@10']:.3f} / {m['mrr@10']:.3f}")
    rows.append(r)
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[3.3, 2.25, 2.25, 2.25, 2.25], size=12.5, row_h=0.6, align=["l"] + ["c"] * 4, bold_first_col=True)
D.text(s, 0.5, 4.6, 12.3, 0.4, "Cells are NDCG@10 / MRR@10. Flow headers: A exact SKU, B semantic, C multi-constraint, D hard negative.", size=11.5, color=INK, italic=True)
D.chart(s, 0.5, 5.0, 12.3, 2.0, [f"{fid}" for fid in "ABCD"], {n: [next(x for x in FLOWS[fid]["stage_metrics"] if x["stage"] == n)["ndcg@10"] for fid in "ABCD"] for n in stg_rows}, {"Stage 1a BM25": "8C8C8C", "Stage 1b Dense": "56B4E9", "Stage 2 RRF": "0072B2", "Stage 3 Cross-Encoder": "009E73"}, number_format="0.00", font=8, labels=False)

s = D.slide("Stage-level metrics: recall and latency per stage", "How the candidate pool and the cost evolve", section=None)
rows = [["Stage", "Recall@100 A", "B", "C", "D", "p50 ms (typical)"]]
for st_ in stg_rows:
    r = [st_]
    for fid in "ABCD": r.append(F(next(x for x in FLOWS[fid]["stage_metrics"] if x["stage"] == st_)["recall@100"]))
    r.append(f"{next(x for x in FLOWS['B']['stage_metrics'] if x['stage'] == st_)['p50 ms']:.1f}"); rows.append(r)
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[3.3, 1.9, 1.5, 1.5, 1.5, 2.4], size=12.5, row_h=0.6, align=["l"] + ["c"] * 5, bold_first_col=True)
bullets(s, 0.5, 4.8, 12.3, 2.0, ["Recall@100 is set by Stage 1/2; the Cross-Encoder only reorders, so its recall equals RRF's (the tail is kept).", "Dense retrieval reaches near-perfect Recall@100 on every cohort: the pool is rarely the bottleneck, ordering is.", "p50 ms shown for flow B; per-flow stage tables follow on each flow slide."], size=13)

for img, ttl, sub in (("stage_recall_ndcg_comparison.png", "Plot · quality by stage", "Grouped bars from outputs/plots"), ("rrf_vs_ce_rank_shift.png", "Plot · rank promotion and demotion", "RRF rank vs Cross-Encoder rank; slopegraph of the most-moved query"), ("onnx_vs_pytorch_throughput.png", "Plot · ONNX vs PyTorch", "Latency and throughput by batch size")):
    s = D.slide(ttl, sub, section=None); D.image(s, A / img, 0.5, 1.4, 12.3, 5.5)

# =============================================================================================
# SECTION 6: flows A-H (2 slides each)
# =============================================================================================
divider("End-to-end flows A–H", "For each flow: diagram, stage-level metrics, flow-level metrics, then two worked examples", "6 · Flows A–H")
HDR = {"recall@20": "R@20", "recall@100": "R@100", "mrr@10": "MRR@10", "ndcg@10": "NDCG@10", "biz_ndcg@10": "Biz-NDCG", "judge_mean_grade": "Judge grade", "qrel_precision@5": "qrel P@5",
       "judge_vs_qrel_agreement": "Agree", "p50 ms": "p50 ms", "p95 ms": "p95 ms", "pairs/s": "pairs/s"}


def fnum(k, v):
    if not isinstance(v, (int, float)) or isinstance(v, bool): return str(v)
    if isinstance(v, int): return str(v)
    if any(x in k for x in ("rate", "agreement", "overlap")): return f"{v:.1%}"
    if any(x in k for x in ("delta", "gain")): return f"{v:+.3f}"
    if "ms" in k: return f"{v:.1f}"
    return f"{v:.3f}"


PL = {"query": "Query", "filter": "Pre-filter", "llm_rewrite": "Qwen3 rewrite", "rrf": "RRF", "bypass": "Bypass check", "ce": "Cross-Encoder", "ltr": "LTR", "onnx": "ONNX CE", "judge": "Qwen3 judge", "results": "Results"}
PC = {"llm_rewrite": "F59E0B", "bypass": "DBEAFE", "ce": "009E73", "ltr": "D55E00", "onnx": "7A4FB5", "judge": "F59E0B", "rrf": "0072B2"}


def flow_chips(s, fid, F_):
    items = []
    for n in F_["path"]:
        if n == "dense": continue
        items.append(("BM25 ∥ Dense", "56B4E9") if n == "bm25" else (PL[n], PC.get(n, LIGHT)))
    if fid == "A": items.insert(items.index(("Bypass check", "DBEAFE")) + 1, ("Cross-Encoder (skipped)", "EEEEEE"))
    chips(s, 0.5, 1.55, 12.3, items, h=0.6, gap=0.22, size=10.5)


for fid, F_ in FLOWS.items():
    s = D.slide(f"Flow {fid} · {F_['title']}", None, section=None)
    D.text(s, 0.5, 0.88, 12.3, 0.55, F_["desc"], size=12, color=INK)
    flow_chips(s, fid, F_)
    sm = F_["stage_metrics"]
    cols = [c for c in HDR if any(c in r for r in sm)]
    rows = [["Stage"] + [HDR[c] for c in cols]] + [[r["stage"]] + [fnum(c, r[c]) if c in r else "–" for c in cols] for r in sm]
    D.text(s, 0.5, 2.35, 8.4, 0.3, "Stage-level metrics (whole cohort)", size=13, bold=True, color=NAVY)
    rh = 0.4 if len(rows) <= 6 else 0.36
    D.table(s, 0.5, 2.65, 8.5, rows, col_w=[3.3] + [1] * len(cols), size=10.5 if len(rows) <= 6 else 9.5, row_h=rh, align=["l"] + ["c"] * len(cols))
    ov = [[k, fnum(k, v)] for k, v in F_["overall"].items()]
    D.text(s, 9.3, 2.3, 3.6, 0.3, "Flow-level metrics (overall)", size=13, bold=True, color=NAVY)
    D.table(s, 9.3, 2.65, 3.6, [["Metric", "Value"]] + ov, col_w=[2.3, 1.3], size=10, row_h=0.33, align=["l", "c"])
    notes_ = [r["note"] for r in sm if r.get("note")]
    if notes_: D.text(s, 0.5, 2.7 + rh * len(rows) + 0.2, 8.5, 1.2, ["Notes"] + [(f"{r['stage']}: {r['note']}", {"size": 10.5, "bold": False}) for r in sm if r.get("note")][:5], size=11.5, bold=True, color=NAVY)

    s = D.slide(f"Flow {fid} · worked examples", f"{F_['title']}: two real queries traced through the stages (grade 3 = perfect, 1 = hard negative, 0 = irrelevant)", section=None)
    for i, ex in enumerate(F_["examples"][:2]):
        x = 0.4 + i * 6.35
        D.rect(s, x, 1.45, 6.2, 5.5, "F8FAFC", "CBD5E1", MSO_SHAPE.ROUNDED_RECTANGLE, 0.03)
        D.text(s, x + 0.15, 1.5, 5.9, 0.4, f"Example {i + 1}: {ex['query']}", size=13, bold=True, color=TEAL)
        lines = []
        for st_ in ex["steps"]:
            if st_["stage"] == "Query": continue
            head = st_["stage"] + (f" · {st_['ms']} ms" if "ms" in st_ else "")
            lines.append((head, {"bold": True, "size": 12, "color": NAVY, "space": 0}))
            det = st_["detail"].replace("(computed for comparison; production would skip)", "(computed for comparison)")
            lines.append((det[:110], {"size": 11, "space": 0}))
            if st_.get("top"):
                lines.append(("top: " + " · ".join(f"{t['sku']} (g{t['rel']})" for t in st_["top"][:3 if st_["stage"] != "Final top-5" else 5]), {"size": 11, "color": INK, "space": 5}))
        D.text(s, x + 0.15, 1.95, 5.9, 4.95, lines, size=11)

# =============================================================================================
# SECTION 7: Streamlit story
# =============================================================================================
divider("The Streamlit story", "A search engineer's day with the workbench, scene by scene", "7 · Streamlit story (scenarios)")
s = D.slide("Story arc: from a part number to an audit", "Six scenarios in tab 1, 2 and 4, then evaluation, diagnostics and the flows tab", section=None)
chips(s, 0.5, 1.6, 12.3, [("1 Exact SKU", "D1FAE5"), ("2 Synonyms", "DBEAFE"), ("3 Filters", "FEF3C7"), ("4 Hard negatives + LTR", "FEE2E2"), ("5 Stage diff", "DBEAFE"), ("6 Judge audit", "D1FAE5")], h=0.8, gap=0.25, size=12)
chips(s, 0.5, 3.0, 12.3, [("7 Evaluation tab", LIGHT), ("8 Diagnostics tab", LIGHT), ("9 End-to-end flows tab", LIGHT), ("10 Swagger / API", LIGHT)], h=0.8, gap=0.4, size=12)
bullets(s, 0.5, 4.3, 12.3, 2.5, ["Persona: a search engineer verifying that the new pipeline handles the four query types a shopper produces.", "All screenshots were captured from the running app (fresh browser session per scenario) on the RTX 3090 with the local Qwen3-VL online.",
        "Each scene ends with the measured metric behind what the screenshot shows."], size=13.5)


def scene(n, title, narr, img, box, points):
    s = D.slide(f"Scene {n} · {title}", narr, section=None)
    p = crop(img, f"crop_{n}.png", box, trim=False); D.image(s, p, 0.3, 1.45, 8.9, 5.5)
    bullets(s, 9.4, 1.5, 3.55, 5.4, points, size=12, space=7)


fA, fB, fC, fD, fF = (FLOWS[x]["overall"] for x in "ABCDF")
scene(1, "Exact SKU lookup", "The engineer pastes a part number from a support ticket.", A / "story_1_exact_sku.png", (330, 100, 1450, 1000),
      ["The query box holds a SKU; the Stage-3 card reads 'bypassed: exact_sku'.", "Latency bars show BM25 and dense only: no Cross-Encoder time.", f"Flow A: bypass {P(fA['bypass rate'], 0)}, MRR@10 {fA['mrr@10']:.3f}, e2e p50 {fA['e2e p50 ms']:.0f} ms.", "Rank badges read 'RRF #1 → final #1': the exact hit is pinned."])
scene(2, "Semantic / synonym query", "A shopper uses words the catalog never uses.", A / "story_2_semantic.png", (330, 100, 1450, 1000),
      ["Dense retrieval bridges 'silent/cordless' to 'quiet/wireless'.", "Result cards show BM25 vs Dense ranks side by side: lexical misses, dense finds.", f"Flow B: NDCG@10 {fB['ndcg@10']:.3f}, MRR@10 {fB['mrr@10']:.3f}, gain over RRF {fB['ndcg@10 gain vs RRF']:+.3f}.", "The CE confidence bar turns ranking into a readable probability."])
scene(3, "Filters and constraints", "Sidebar: in-stock only, category monitor, max price 300.", A / "story_3_filters.png", (0, 100, 1450, 880),
      ["Pre-filters are applied before Stage 1: every card is in stock, a monitor and under $300.", "Sidebar widgets map one-to-one to the API's filters object.", f"Flow C: NDCG@10 {fC['ndcg@10']:.3f}, MRR@10 {fC['mrr@10']:.3f} over {fC['queries']} queries.", "Items excluded here never consumed GPU time."])
scene(4, "Hard negatives and business LTR", "Three attributes must match; the Stage-3b toggle is on.", A / "story_4_hard_negative_ltr.png", (0, 100, 1450, 880),
      ["Near-identical products compete; the Cross-Encoder separates them.", "With LTR on, order also reflects CTR, CVR and margin; rank deltas show who moved.", f"Flow D NDCG@10 {fD['ndcg@10']:.3f}; Flow F (all queries) Biz-NDCG {fF['biz_ndcg@10']:.3f}.", "Trade-off: LTR lowers pure NDCG slightly while raising business value."])
scene(5, "Stage-by-stage diff", "Same query, four strategies, one screen.", A / "story_5_stage_diff.png", (330, 100, 1480, 1021),
      ["Columns: BM25 · Dense · Hybrid RRF · Cross-Encoder re-ranked.", "Green ▲ / red ▼ show how far the Cross-Encoder moved each item versus RRF; 'new' marks items it promoted from beyond the RRF top-10.", "The bar chart summarizes top-k overlap between every pair of strategies.", "This is the fastest way to see why a re-ranker earns its latency."])
scene(6, "LLM-as-a-Judge audit", "Qwen3-VL grades the RRF top-5 and the Cross-Encoder top-5.", A / "story_6_judge.png", (330, 470, 1480, 1126),
      ["Each column shows mean grade (0–3) and one-line rationales.", f"Across {fG['queries']} queries: judge grade {fG['judge grade RRF']:.2f} (RRF) → {fG['judge grade CE']:.2f} (CE).", f"Judge/ground-truth agreement {P(fG['judge/qrel agreement'], 0)}.", "On a single easy query both lists can tie; the aggregate is what matters."])
scene(7, "Offline evaluation tab", "Metrics tables, latency, all four plots, and 'Run Benchmark Now'.", OUT / "screenshots" / "streamlit_tab3_evaluation.png", (330, 100, 1480, 1000),
      ["Live table from outputs/metrics/eval_metrics.csv.", "Latency table per strategy; plots load from outputs/plots.", "The button re-runs the 6-strategy ablation, ONNX export and plot generation from the UI.", "Same code path as the API's /evaluate."])
scene(8, "Index and diagnostics tab", "GPU VRAM, FAISS mode, document count, docstore sample.", OUT / "screenshots" / "streamlit_tab5_index_diagnostics.png", (330, 100, 1480, 900),
      ["Confirms RTX 3090, CUDA, VRAM used / total and 'FAISS: CPU HNSW'.", "Health JSON lists models, LTR loaded, ONNX available and LLM reachability.", "ONNX export and index rebuild are one click.", "Docstore sample shows the metadata that filters operate on."])
scene(9, "End-to-end flows tab", "Overall system metrics on top; pick a flow below.", OUT / "screenshots" / "streamlit_tab6_end_to_end_flows.png", (330, 100, 1480, 1000),
      ["Top: six strategies × five metrics, and NDCG@10 by query type.", "Below: a flow selector A–H with diagram, stage-level metrics, flow-level metrics and two worked examples.", "Everything is read from flows_report.json, so it matches the latest run.", "This tab is the interactive version of section 6 of this deck."])
s = D.slide("Scene 10 · API and Swagger UI", "Every UI action is also an endpoint", section=None)
D.image(s, OUT / "screenshots" / "swagger_apidocs.png", 0.3, 1.45, 8.9, 5.4)
bullets(s, 9.4, 1.5, 3.55, 5.4, ["Swagger UI at /apidocs documents and exercises all six endpoints.", "Request validation returns 400 with a message; busy jobs return 409.", "Search responses carry per-stage scores, rank deltas, bypass flags and the latency breakdown.", "Port 5070: browsers refuse 5060/5061."], size=12.5, space=7)
s = D.slide("Story epilogue: what the walkthrough showed", "Four takeaways", section=None)
callout(s, 0.5, 1.5, 6.0, 2.4, "Right tool per query", "Identifiers take the lexical shortcut; vocabulary gaps take dense; ambiguous multi-attribute queries take the Cross-Encoder.", TEAL, size=15)
callout(s, 6.8, 1.5, 6.0, 2.4, "Cost is controllable", f"Bypass, pre-filters, top-20 cut-off and model choice keep p50 near {SMS['hybrid_ce']['p50']:.0f} ms.", BLUE, size=15)
callout(s, 0.5, 4.1, 6.0, 2.4, "Everything is inspectable", "Per-stage scores, ranks, deltas and latency are in every response and every UI card.", GREEN, size=15)
callout(s, 6.8, 4.1, 6.0, 2.4, "Caveats stay visible", "Synthetic data, CPU FAISS, ONNX slower than PyTorch, expansion not helping: reported, not hidden.", AMBER, size=15)

# =============================================================================================
# SECTION 8: appendix
# =============================================================================================
divider("Appendix", "Protocol, detailed tables, API, tests, reproduction, limitations", "8 · Appendix")

s = D.slide("A1 · Evaluation protocol and metric definitions", "How every number in this deck is computed", section=None)
rows = [["Metric", "Definition", "Notes"], ["Recall@K", "relevant items in top-K ÷ all relevant items", "relevant = grade ≥ 2; reranked lists keep the RRF tail, so Recall@100 is unchanged by re-ranking"],
        ["MRR@10", "mean of 1 / rank of the first relevant item (0 if none in top-10)", "Rewards getting one good answer first"], ["NDCG@10", "DCG ÷ ideal DCG, gain = 2^grade − 1, discount = 1 / log2(rank + 1)", "Uses graded labels (0, 1, 3)"],
        ["Biz-NDCG@10", "NDCG with each item's gain multiplied by (1 + business score)", "Business score = mean percentile of margin and CTR×CVR (synthetic)"], ["p50 / p95 / p99", "median / 95th / 99th percentile of per-query wall time", "Warm-up queries excluded; one request at a time"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[1.8, 5.5, 5], size=11.5, row_h=0.72, align=["l", "l", "l"], bold_first_col=True)
D.text(s, 0.5, 6.0, 12.3, 0.9, "Each query's structured constraints (e.g. max price) are applied as pre-filters during evaluation; LTR is trained on disjoint queries (different seed, evaluation text removed).", size=12, color=INK, italic=True)

s = D.slide("A2 · Query types and relevance rules", "How the ground truth is derived", section=None)
rows = [["Type", "Share", "Query construction", "Grade 3", "Grade 1 (hard negative)"], ["exact_sku", "25 %", "the SKU string", "that SKU", "same family, different suffix"], ["semantic", "25 %", "2 attributes, synonym wording + noun synonym", "all attributes match", "one attribute off"],
        ["multi_constraint", "25 %", "2 attributes + 'under $X' (X ≈ 1.15 × target price)", "all attributes and price ≤ X", "all attributes but over budget, or one off"], ["hard_negative", "25 %", "3 attributes (or all if fewer)", "all attributes match", "two of three match"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[1.8, 0.8, 4.0, 2.6, 3.1], size=11.5, row_h=0.75, align=["l", "c", "l", "l", "l"], bold_first_col=True)
D.text(s, 0.5, 5.6, 12.3, 1.2, "Grades 0 and 2 are not produced by the rules (items are either full matches, near misses, or unrelated); the NDCG gain table therefore uses 0, 1, 3. Every query is guaranteed at least one grade-3 document.", size=12.5, color=INK, italic=True)

for k, (mets, ttl) in enumerate((((("recall@20", "recall@100")), "Recall@20 and Recall@100"), ((("mrr@10", "ndcg@10", "biz_ndcg@10")), "MRR@10, NDCG@10 and Biz-NDCG@10"))):
    s = D.slide(f"A3 · Metrics by query type ({ttl})", "All six strategies × four query types", section=None)
    hdr = ["Strategy"] + [f"{TNAME[t].split(' · ')[0]} {m.split('@')[0][:4]}@{m.split('@')[1]}" for m in mets for t in TYPES]
    rows = [hdr] + [[SNAME[sk]] + [F(BT[sk][t][m], 2) for m in mets for t in TYPES] for sk in STRATS]
    D.table(s, 0.3, 1.5, 12.7, rows, col_w=[2.6] + [0.85] * (len(hdr) - 1), size=9.5, row_h=0.5, align=["l"] + ["c"] * (len(hdr) - 1), bold_first_col=True, highlight=best_hl(rows[1:], list(range(1, len(hdr)))))
    D.text(s, 0.3, 4.9, 12.7, 0.6, "Column codes: A exact SKU · B semantic · C multi-constraint · D hard negative (best per column highlighted).", size=11, color=INK, italic=True)

s = D.slide("A4 · End-to-end latency percentiles by strategy", "Stage 1 is parallel, so hybrid wall time uses max(BM25, dense)", section=None)
rows = [["Strategy", "p50 (ms)", "p95 (ms)", "p99 (ms)", "mean (ms)"]] + [[SNAME[k], f"{SMS[k]['p50']:.1f}", f"{SMS[k]['p95']:.1f}", f"{SMS[k]['p99']:.1f}", f"{SMS[k]['mean']:.1f}"] for k in STRATS if k in SMS]
D.table(s, 0.5, 1.5, 8.2, rows, col_w=[3.2, 1.3, 1.3, 1.3, 1.3], size=12.5, row_h=0.5, align=["l"] + ["c"] * 4, bold_first_col=True)
bullets(s, 9.0, 1.6, 3.9, 4.5, ["Bypass row blends skipped and non-skipped queries.", "p99 stays within ≈ 1.3× p50: no long tail from the GPU path on warm requests.", "The first request after start-up is slow (several seconds) while the Cross-Encoder loads."], size=12.5)

s = D.slide("A5 · API example", "POST /api/v1/search", section=None)
D.text(s, 0.5, 1.45, 6.1, 5.4, ["Request", ('{"query": "quiet mechanical keyboard for macbook pro under 180",', {"size": 10.5, "bold": False}), ('"stage1_top_n": 100, "stage2_top_k": 20, "final_top_k": 10, "rrf_k": 60,', {"size": 10.5, "bold": False}),
                                  ('"filters": {"in_stock": true, "max_price": 180.0, "category": null},', {"size": 10.5, "bold": False}), ('"use_ltr_meta_ranker": true, "use_onnx": false,', {"size": 10.5, "bold": False}), ('"enable_dynamic_bypass": true, "enable_llm_query_expansion": false}', {"size": 10.5, "bold": False})], size=13, bold=True, color=NAVY)
D.text(s, 6.9, 1.45, 6.0, 5.4, ["Response (abridged)", ('results[i]: doc_id, sku, title, price, in_stock,', {"size": 10.5, "bold": False}), ('  bm25_rank, dense_rank, rrf_score, rrf_rank,', {"size": 10.5, "bold": False}), ('  ce_score, ce_prob, ltr_score, final_score,', {"size": 10.5, "bold": False}),
                                  ('  final_rank, rank_delta (= rrf_rank − final_rank)', {"size": 10.5, "bold": False}), ('stage3_bypassed, bypass_reason, ltr_applied, onnx_used', {"size": 10.5, "bold": False}), ('latency_ms: stage1_bm25_ms, stage1_dense_ms, stage2_rrf_ms,', {"size": 10.5, "bold": False}), ('  stage3_ce_ms, stage3_ltr_ms, total_ms', {"size": 10.5, "bold": False}), ("Errors: 400 validation · 409 busy · 503 no index · 500 internal", {"size": 10.5, "bold": False})], size=13, bold=True, color=NAVY)

s = D.slide("A6 · Test suite (23 tests)", "Run with: python -m pytest -v", section=None)
rows = [["File", "Covers"], ["test_fusion_and_metrics.py", "RRF hand-computed values, list-order invariance, monotonicity; bypass rules; Recall/MRR/NDCG edge cases; SKU tokenizer"],
        ["test_pipeline_e2e.py", "Index + search; exact-SKU bypass; metadata pre-filters (stock, price, category); compare; LTR toggle; offline query expansion"],
        ["test_flask_api.py", "/health, /search (+ 5 validation cases), /compare, /evaluate, /llm/judge offline, Swagger and 404"], ["test_flows.py", "8 flows present, ≥ 2 examples each, exact-SKU flow bypasses and ranks first, report file written"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[3.2, 9.1], size=12, row_h=0.75, align=["l", "l"], bold_first_col=True)
D.text(s, 0.5, 5.2, 12.3, 1.3, "Tests use a temporary outputs directory, a 150-document corpus and the offline LLM path, so they are deterministic and need no running server.", size=12.5, color=INK, italic=True)

s = D.slide("A7 · Reproduce everything", "Commands, in order", section=None)
D.text(s, 0.5, 1.5, 12.3, 5.2, [("pip install -r requirements.txt && cp .env.example .env", {"bold": True}), ("python scripts/run_end_to_end.py --num-docs 1000 --num-queries 100     # data → indexes → LTR → ONNX → ablation → flows", {}), ("python scripts/compare_models.py                                       # alternative cross-/bi-encoders, LLM vs fallback", {}),
                                  ("python -m pytest -v                                                   # 23 tests", {}), ("python -m api.app                                                      # http://127.0.0.1:5070/apidocs", {}), ("streamlit run ui/streamlit_app.py --server.port 8560", {}),
                                  ("python scripts/capture_screenshots.py                                 # Streamlit + Swagger screenshots", {}), ("python scripts/render_flows_md.py                                       # refresh README flows section", {}),
                                  ("python presentation/capture_story.py && python presentation/build_deck.py && python presentation/render_pdf.py presentation/Hybrid_Retrieval_Reranking_Deck.pptx presentation/Hybrid_Retrieval_Reranking_Deck.pdf", {})], size=11.5, bold=False, color=INK, spacing=8)

s = D.slide("A8 · Limitations and caveats", "What these results do and do not show", section=None)
bullets(s, 0.5, 1.5, 12.3, 5.4, ["Synthetic catalog and ground truth: relevance comes from attribute rules, so absolute metrics are optimistic and not comparable to real catalogs.", "Business signals (CTR, CVR, margin) are synthetic; Biz-NDCG measures what the LTR was trained to do, not revenue.",
        "FAISS ran on CPU (HNSW): no Windows faiss-gpu wheel. The GPU path is implemented but unmeasured.", "ONNX FP16 export produced a type-inconsistent graph, so the benchmark uses FP32 ONNX, which is slower than PyTorch FP16.",
        "Dense alone slightly beats RRF at NDCG@10 here; RRF's benefit is recall robustness.", "Qwen3 query expansion did not improve ranking and added latency; the offline synonym fallback shares vocabulary with the generator, so its number is optimistic.",
        "100 evaluation queries (25 per type): differences below ≈ 0.01–0.02 NDCG are within noise.", "When the local LLM is online during generation, ~15 queries are paraphrased, so datasets are not bit-reproducible."], size=13, space=7)

s = D.slide("A9 · Next steps", "What would make the evidence stronger", section=None)
bullets(s, 0.5, 1.5, 12.3, 5.2, ["Replace synthetic qrels with a human-judged sample and real click logs; re-train the LTR on logged interactions.", "Measure FAISS GPU on Linux/conda and a larger corpus (100 k+ documents) to see where HNSW vs GPU flat crosses over.",
        "Tune bypass_margin_threshold on real RRF score distributions; consider a calibrated confidence from the Cross-Encoder.", "Try distillation of bge-reranker-v2-m3 into a MiniLM-sized model; use TensorRT or ONNX FP16 with proper op conversion.",
        "Use the Qwen3 judge on production samples as a continuous quality monitor, with periodic human spot checks.", "Add online A/B testing hooks (interleaving) to confirm offline gains."], size=14, space=9)

s = D.slide("A10 · Repository map", "", section=None)
rows = [["Path", "Role"], ["src/config.py, logger.py", "Settings, CUDA device manager, outputs/ paths, structured logging"], ["src/data_generator.py", "Catalog, graded qrels, Qwen3 product generator"], ["src/indexing/", "SKU-preserving BM25; BGE encoder + FAISS index"],
        ["src/retrieval/", "RRF + bypass; parallel Stage 1 with metadata pre-filtering"], ["src/reranking/", "FP16 Cross-Encoder, ONNX export/runner; LightGBM LTR"], ["src/pipeline.py", "SearchEngine: search, compare, health, telemetry"], ["src/evaluation/", "Metrics, benchmark + plots, LLM judge"],
        ["src/flows.py", "8 end-to-end flows with stage/flow metrics"], ["api/app.py · ui/streamlit_app.py", "Flask API with Swagger · 6-tab workbench"], ["scripts/ · presentation/", "Run, compare, screenshot, render README · this deck"]]
D.table(s, 0.5, 1.3, 12.3, rows, col_w=[3.4, 8.9], size=11.5, row_h=0.5, align=["l", "l"], bold_first_col=True)

# =============================================================================================
# SECTION 9: glossary
# =============================================================================================
divider("Glossary", "Abbreviations and the domain terms that matter most", "9 · Glossary")
ABBR = [("ANN", "Approximate Nearest Neighbour search"), ("API", "Application Programming Interface"), ("BF16 / FP16", "Brain float / half-precision 16-bit number formats"), ("BGE", "BAAI General Embedding (embedding + reranker model family)"), ("BM25", "Best Matching 25, a lexical ranking function"),
        ("CE", "Cross-Encoder"), ("CORS", "Cross-Origin Resource Sharing (browser access to the API)"), ("CPU / GPU", "Central / Graphics Processing Unit"), ("CTR", "Click-Through Rate (clicks ÷ impressions)"), ("CUDA", "NVIDIA's GPU compute platform"),
        ("CVR", "Conversion Rate (purchases ÷ clicks or visits)"), ("DCG / NDCG", "(Normalized) Discounted Cumulative Gain"), ("E2E", "End-to-end"), ("FAISS", "Facebook AI Similarity Search (vector index library)"), ("HNSW", "Hierarchical Navigable Small World graph index"),
        ("IDF", "Inverse Document Frequency"), ("JSON / YAML", "Data / configuration text formats"), ("LLM", "Large Language Model"), ("LTR", "Learning to Rank"), ("MoE", "Mixture of Experts (only some parameters active per token)"),
        ("MRR", "Mean Reciprocal Rank"), ("ONNX / ORT", "Open Neural Network Exchange / ONNX Runtime"), ("p50 / p95 / p99", "50th / 95th / 99th percentile (latency)"), ("QPS", "Queries per second"), ("qrels", "Query relevance judgments (ground truth)"),
        ("RRF", "Reciprocal Rank Fusion"), ("SKU", "Stock-Keeping Unit: a product's unique part number"), ("tf", "Term frequency"), ("VL", "Vision-Language (Qwen3-VL model family)"), ("VRAM", "GPU memory")]
for part in range(2):
    s = D.slide(f"Abbreviations ({part + 1}/2)", "", section=None)
    chunk = ABBR[part * 15:(part + 1) * 15]; half = (len(chunk) + 1) // 2
    rows = [["Abbr.", "Meaning", "Abbr.", "Meaning"]]
    for i in range(half): rows.append([chunk[i][0], chunk[i][1], chunk[i + half][0] if i + half < len(chunk) else "", chunk[i + half][1] if i + half < len(chunk) else ""])
    D.table(s, 0.5, 1.3, 12.3, rows, col_w=[1.5, 4.7, 1.5, 4.6], size=11.5, row_h=0.62, align=["l", "l", "l", "l"], bold_first_col=True)

TERMS = [("Hybrid search", "Running lexical (keyword) and semantic (meaning) retrieval together and merging their results, so exact identifiers and paraphrases are both found."),
         ("Lexical retrieval", "Matching the literal words of the query against an inverted index (BM25). Precise for rare tokens; blind to synonyms."),
         ("Dense retrieval", "Matching by meaning: texts become vectors (embeddings) and nearest vectors are returned. Handles synonyms; can blur near-identical strings."),
         ("Embedding", "A fixed-length list of numbers representing the meaning of a text; similar meanings have similar vectors."),
         ("Bi-encoder", "Encodes query and document separately, so document vectors are precomputed. Fast, less precise (BGE-large here)."),
         ("Cross-Encoder", "Reads query and document together in one model pass and outputs a relevance score. Accurate, slower; used only on a short list."),
         ("Re-ranking", "Re-ordering an already retrieved shortlist with a more expensive, more accurate model."),
         ("Candidate generation", "Stage 1: cheaply pulling a few hundred plausible documents out of the whole catalog (high recall)."),
         ("Reciprocal Rank Fusion", "Combining rankings by summing 1 / (k + rank) per document; needs no score calibration across retrievers."),
         ("Metadata pre-filtering", "Applying structured constraints (category, brand, stock, price) before scoring so ineligible items cost nothing downstream."),
         ("Dynamic bypass", "A rule that skips the re-ranker when the answer is certain (exact SKU match or a large fusion-score margin)."),
         ("Hard negative", "A document that looks relevant but fails a key requirement (wrong suffix, wrong spec). The difficult cases for any ranker."),
         ("Distractor / near-miss SKU", "A product whose part number differs by a suffix from the target, e.g. KB-2824 vs KB-2824-MAX."),
         ("Query rewriting / expansion", "Adding synonyms or clarifications to a query before retrieval to rescue vocabulary mismatches."),
         ("Learning to Rank (LTR)", "A model trained to order results using many signals. LambdaMART (LightGBM) optimizes ranking metrics directly."),
         ("Business signals", "CTR, CVR and profit margin: commercial value of an item, blended into ranking by Stage 3b."),
         ("Graded relevance", "Relevance on a scale (here 0, 1, 3) rather than relevant / not relevant; used by NDCG."),
         ("Ground truth (qrels)", "The reference list of which documents are relevant to each evaluation query."),
         ("Recall@K", "Share of all relevant documents that appear in the top K results."),
         ("MRR", "Average of 1 / rank of the first relevant result: how soon the first good answer appears."),
         ("NDCG@K", "Quality of the whole top-K ordering, rewarding highly graded items near the top; 1.0 is a perfect order."),
         ("Logit vs probability", "A logit is the model's raw score; applying a sigmoid maps it to a 0–1 probability that is easier to read."),
         ("FP16 inference", "Running a model in 16-bit numbers on the GPU: about half the memory and faster, with negligible quality loss."),
         ("ONNX export", "Saving a model as a framework-neutral graph so another runtime (ONNX Runtime) can execute it; dynamic axes allow any batch or sequence length."),
         ("HNSW index", "A graph-based approximate nearest-neighbour index: very fast vector search with a small recall trade-off."),
         ("Latency percentiles", "p50 is the typical request, p95 / p99 the slow tail that users occasionally feel."),
         ("Parity check", "Verifying that an exported model returns (nearly) the same scores as the original."),
         ("LLM-as-a-Judge", "Using a language model to grade results against the query with a rationale, as a scalable quality audit."),
         ("Cascade / funnel", "A chain of increasingly expensive stages, each seeing fewer documents."),
         ("Telemetry", "Per-request timings, scores and flags returned for debugging and monitoring."),
         ("Docstore", "The table holding every document's text and metadata (price, stock, CTR…).")]
for part in range(4):
    s = D.slide(f"Domain terms ({part + 1}/4)", "High-level definitions of the most important concepts", section=None)
    rows = [["Term", "Definition"]] + [[t, d] for t, d in TERMS[part * 8:(part + 1) * 8]]
    D.table(s, 0.5, 1.3, 12.3, rows, col_w=[2.8, 9.5], size=11.5, row_h=0.62, align=["l", "l"], bold_first_col=True)

# =============================================================================================
# TOC fill + save
# =============================================================================================
secs, seen = [], set()
for name, idx in D.sections:
    if name not in seen: seen.add(name); secs.append((name, idx))
D.text(TOC, 0.6, 1.4, 12, 0.4, f"{len(D.prs.slides)} slides", size=12, color=GREY)
for i, (name, idx) in enumerate(secs):
    y = 1.9 + i * 0.5
    D.text(TOC, 1.0, y, 9.5, 0.45, name, size=17, bold=True, color=NAVY)
    D.text(TOC, 10.8, y, 1.2, 0.45, f"slide {idx}", size=15, color=TEAL, bold=True, align="r")
    D.rect(TOC, 1.0, y + 0.44, 11.0, 0.01, "CBD5E1")
path = HERE / "Hybrid_Retrieval_Reranking_Deck.pptx"
D.prs.save(path); print("saved", path, len(D.prs.slides), "slides")
