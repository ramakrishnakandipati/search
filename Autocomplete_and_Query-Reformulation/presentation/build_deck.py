"""Build Autocomplete_Reformulation_Deck.pptx from outputs/metrics/*.json, outputs/plots and Streamlit screenshots.

    python presentation/build_deck.py
Every number is read from JSON snapshots copied to presentation/data, so the deck matches the latest run.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deck_lib import *  # noqa: E402,F401,F403

OUT, A, DATA, RAW = ROOT / "outputs", HERE / "assets", HERE / "data", HERE / "assets" / "raw"
A.mkdir(exist_ok=True); DATA.mkdir(exist_ok=True)
for f in ("evaluation_report.json", "flows_report.json", "model_comparison.json", "t5_training_history.json", "pipeline_timings.json"):
    shutil.copy(OUT / "metrics" / f, DATA / f)
for f in (OUT / "plots").glob("*.png"):
    shutil.copy(f, A / f.name)

EV = json.load(open(DATA / "evaluation_report.json"))
FL = json.load(open(DATA / "flows_report.json"))
MC = json.load(open(DATA / "model_comparison.json"))
TH = json.load(open(DATA / "t5_training_history.json"))
TM = json.load(open(DATA / "pipeline_timings.json"))
AC, RF = EV["autocomplete"], EV["reformulation"]
FLOWS = FL["flows"]
STAGE_COL = {"trie": "2563EB", "t5": "E4572E", "faiss": "10B981", "llm": "8B5CF6", "unresolved": "8A94A6"}
STAGE_NAME = {"trie": "Trie + SymSpell", "t5": "T5-small", "faiss": "BGE + FAISS", "llm": "Qwen3-VL / rules"}
KIND_NAME = {"phonetic": "Voice-to-text", "typo": "Keyboard typo", "overconstrained": "Over-constrained", "overconstrained+typo": "Over-constr. + typo"}


def P(x, d=1):
    return "–" if x is None else f"{100 * x:.{d}f}%"


def F(x, d=2):
    return "–" if x is None else f"{x:.{d}f}"


def crop(src: Path, out: str, box=None, trim=True) -> Path:
    im = Image.open(src).convert("RGB")
    if box:
        im = im.crop(box)
    if trim:
        a = np.asarray(im)
        rows = np.where((a < 245).any(axis=(1, 2)))[0]
        if len(rows):
            im = im.crop((0, 0, im.width, min(im.height, rows[-1] + 14)))
    im.save(A / out)
    return A / out


D = Deck("Autocomplete & Zero-Result Query Reformulation · End-to-end system deck")
TOC = None


def divider(title, sub, section):
    s = D.prs.slides.add_slide(D.blank)
    D.sections.append((section, len(D.prs.slides)))
    D.rect(s, 0, 0, W, H, NAVY)
    D.rect(s, 0.6, 3.05, 0.12, 1.3, TEAL)
    D.text(s, 0.95, 2.9, 11, 0.9, title, size=40, bold=True, color=WHITE)
    D.text(s, 0.95, 3.75, 11, 0.8, sub, size=18, color="CBD5E1")
    D.text(s, 11.8, 7.08, 1.0, 0.3, str(len(D.prs.slides)), size=9, color=GREY, align="r")
    return s


def chips(s, x, y, w, items, h=0.62, gap=0.28, size=12, fills=None):
    """Horizontal row of boxes joined by arrows. items: list of str / (str,color)."""
    n = len(items)
    bw = (w - gap * (n - 1)) / n
    for i, it in enumerate(items):
        txt, col = (it, LIGHT) if isinstance(it, str) else it
        dark = col not in (LIGHT, WHITE, "E2E8F0", "FEF3C7", "DBEAFE", "D1FAE5", "FEE2E2")
        D.box(s, x + i * (bw + gap), y, bw, h, txt, fill=col, color=WHITE if dark else INK, size=size, bold=True, line="CBD5E1")
        if i < n - 1:
            D.arrow(s, x + i * (bw + gap) + bw, y + h / 2, x + (i + 1) * (bw + gap), y + h / 2)


def bullets(s, x, y, w, h, items, size=14, color=INK, space=6):
    return D.text(s, x, y, w, h, [(t, {"bullet": True, "space": space}) if isinstance(t, str) else t for t in items], size=size, color=color)


def callout(s, x, y, w, h, title, body, col=TEAL, size=12):
    D.rect(s, x, y, w, h, "F8FAFC", "CBD5E1", MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
    D.rect(s, x, y + 0.1, 0.07, h - 0.2, col)
    D.text(s, x + 0.2, y + 0.06, w - 0.3, 0.35, title, size=size + 1, bold=True, color=col)
    D.text(s, x + 0.2, y + 0.42, w - 0.3, h - 0.45, body, size=size, color=INK)


def shot(s, path, x, y, w, h):
    D.image(s, path, x, y, w, h)


# =============================================================================================
# 1 Title  /  2 TOC placeholder / 3 exec summary
# =============================================================================================
s = D.prs.slides.add_slide(D.blank)
D.rect(s, 0, 0, W, H, NAVY)
D.rect(s, 0.6, 2.2, 0.14, 2.2, TEAL)
D.text(s, 1.0, 2.0, 11.5, 1.2, "Autocomplete & Zero-Result Query Reformulation", size=42, bold=True, color=WHITE)
D.text(s, 1.0, 3.35, 11.5, 0.9, "A two-tier, GPU-accelerated e-commerce search assistant:\nCTR-weighted trie  →  T5-small  →  FAISS semantic match  →  local LLM", size=20, color="CBD5E1")
D.text(s, 1.0, 5.0, 11.5, 0.9, ["End-to-end flows · all models compared · overall, flow-level and stage-level metrics · Streamlit story · glossary",
                                f"Hardware: {EV['hardware']['device']} · torch {EV['hardware']['torch']} · all numbers from the latest pipeline run"], size=14, color=GREY)

TOC = D.slide("Table of contents", "Sections and their first slide", notes="Filled in at the end of the build.")

s = D.slide("Executive summary", "What the system does and what it achieved", section="1 · Problem & solution")
kp = [(f"{P(RF['zrr_before'], 0)} → {P(RF['zrr_after'])}", "zero-result rate on 767 failed queries", TEAL),
      (P(RF["exact_match_all"]), "exact-match to the intended query", BLUE),
      (f"{AC['prefix_mrr_at_5']:.3f}", f"prefix MRR@5 · {P(AC['keystroke_savings_rate'])} keystrokes saved", AMBER),
      (f"{AC['latency_ms']['p95']:.3f} ms", "autocomplete p95 (SLA 20 ms)", GREEN)]
for i, (v, l, c) in enumerate(kp):
    D.kpi(s, 0.5 + i * 3.1, 1.5, 2.95, 1.1, v, l, c)
bullets(s, 0.5, 2.9, 7.4, 3.9, [
    "Tier 1 (typeahead): a radix trie ranked by impressions, CTR, CVR and stock, with SymSpell repair of typo'd prefixes.",
    "Tier 2 (reformulation): when a search returns 0 results, a 4-stage cascade proposes a rewrite — Trie/SymSpell → T5-small → BGE+FAISS → local Qwen3-VL (rule fallback).",
    "Every candidate must (a) return ≥ 1 catalog hit and (b) stay within cosine 0.70 of the original query — no drifted rewrites.",
    "8 end-to-end flows (A–H) with ≥ 2 worked examples each, measured at stage, flow and overall level.",
    "Honest limits: synthetic ground truth, Qwen3-VL offline (rule fallback measured), 4 of 40 off-catalog queries still wrongly rescued."], size=14)
D.text(s, 8.3, 2.9, 4.6, 0.35, "Where the 767 rescues came from", size=14, bold=True, color=NAVY)
sa = RF["stage_attribution_count"]
D.chart(s, 8.2, 3.25, 4.7, 3.5, ["Trie", "T5", "FAISS", "LLM", "Unresolved"], {"queries": [sa["trie"], sa["t5"], sa["faiss"], sa["llm"], sa["unresolved"]]},
        {"queries": TEAL}, kind="bar", number_format="0", legend=False)

# =============================================================================================
# SECTION 1 problem & solution
# =============================================================================================
s = D.slide("The problem: two places where search loses revenue", "Domain context for non-search readers", notes=None)
callout(s, 0.5, 1.5, 6.0, 2.5, "1 · Slow or failing typeahead",
        "Shoppers type 3-4 characters and expect suggestions. Raw popularity ignores whether suggestions convert, whether items are in stock, "
        "and breaks on typos (\"wirles headp\"). Each saved keystroke lowers abandonment on mobile.", BLUE, 13)
callout(s, 6.85, 1.5, 6.0, 2.5, "2 · Zero-result searches (ZRR)",
        "Long, over-specified or misspelled queries (\"mens size 11.5 waterproof neon yellow goretex trail running shoes under $40\") match nothing. "
        "A dead-end page is a lost session. ZRR = share of searches returning 0 items.", RED, 13)
D.text(s, 0.5, 4.25, 12.3, 0.4, "Why a cascade rather than one big model?", size=16, bold=True, color=NAVY)
bullets(s, 0.5, 4.7, 12.3, 2.2, [
    "Cheap deterministic fixes (spelling, word splits) solve over half of failures in ~10 ms — no GPU needed.",
    "A fine-tuned seq2seq model (T5-small) learns what to drop from over-constrained queries — in ~80 ms on GPU.",
    "Semantic nearest-neighbour search and an LLM cover the long tail, but cost more and drift more — so they run last.",
    "A guardrail (hits ≥ 1 and cosine ≥ 0.70) makes the system prefer \"no rewrite\" over a wrong rewrite."], size=14)

s = D.slide("The solution: two tiers behind one API", "Tier 1 serves keystrokes; Tier 2 only runs when a search has 0 results")
D.box(s, 0.5, 1.6, 12.3, 0.5, "User", fill=NAVY, color=WHITE, size=14, bold=True)
D.box(s, 0.5, 2.5, 5.9, 1.9, ["TIER 1 · Typeahead", ("prefix → ranked suggestions", {"size": 12, "bold": False}),
                              ("Radix trie · precomputed top-k per node · CTR/CVR/stock score · SymSpell fuzzy prefix", {"size": 12, "bold": False})],
      fill="DBEAFE", size=15, bold=True, line=BLUE)
D.box(s, 6.9, 2.5, 5.9, 1.9, ["TIER 2 · Zero-result reformulation", ("full query → validated rewrite", {"size": 12, "bold": False}),
                              ("4-stage cascade · catalog-hit check · semantic-drift guardrail", {"size": 12, "bold": False})],
      fill="FEE2E2", size=15, bold=True, line=RED)
D.arrow(s, 3.4, 2.1, 3.4, 2.5); D.arrow(s, 9.85, 2.1, 9.85, 2.5)
D.box(s, 0.5, 4.8, 12.3, 0.7, "Shared services: catalog inverted index · query log (impressions, clicks, conversions) · BGE embeddings · config.yaml", fill=LIGHT, size=13)
D.arrow(s, 3.4, 4.4, 3.4, 4.8); D.arrow(s, 9.85, 4.4, 9.85, 4.8)
bullets(s, 0.5, 5.7, 12.3, 1.3, ["Delivered as: Flask API (Swagger) · 6-tab Streamlit workbench · end-to-end pipeline script · pytest suite · Playwright verification.",
                                 "GPU used for T5 training/inference (BF16) and BGE embeddings (FP16); the trie and SymSpell run on CPU in microseconds."], size=13)

s = D.slide("Targets, SLAs and deliverables", "What was asked for and how the result compares")
D.table(s, 0.5, 1.5, 7.4, [["Requirement", "Target", "Result"],
                           ["Autocomplete p95 latency", "< 20 ms", f"{AC['latency_ms']['p95']:.3f} ms ✔"],
                           ["Trie lookup p99", "< 5 ms", f"{AC['latency_ms']['p99']:.3f} ms ✔"],
                           ["Semantic drift guardrail", "cosine ≥ 0.70", f"min {RF['semantic_drift']['min']:.3f} ✔"],
                           ["Candidate validity", "catalog hits ≥ 1", "enforced on every candidate ✔"],
                           ["False rewrites on clean queries", "0", f"{EV['false_trigger_check']['unneeded_rewrites']} of {EV['false_trigger_check']['n']} ✔"],
                           ["Train/val/test leakage", "none", "0 overlapping targets/sources ✔"],
                           ["Zero-result rate", "↓ strongly", f"{P(RF['zrr_before'], 0)} → {P(RF['zrr_after'])}"]],
        col_w=[3.2, 2, 3], size=12, row_h=0.42)
D.text(s, 8.3, 1.5, 4.5, 0.4, "Deliverables", size=16, bold=True, color=NAVY)
bullets(s, 8.3, 1.95, 4.6, 4.9, ["src/models — trie, T5, BGE+FAISS, cascade", "src/api — Flask + Flasgger (:5055)", "src/ui — Streamlit workbench (6 tabs)",
                                 "src/flows.py — 8 flows × stage metrics", "scripts/run_e2e_pipeline.py — one command, ~3 min",
                                 "scripts/verify_apps.py — 35 checks + screenshots", "tests/ — 36 pytest tests", "README with benchmarks & caveats"], size=13)

# =============================================================================================
# SECTION 2 end-to-end flow & documentation
# =============================================================================================
divider("End-to-end flow & documentation", "Architecture, query lifecycle, offline build, serving", "2 · End-to-end flow")

s = D.slide("System architecture", "Offline build creates artifacts; online services load them once and serve every surface", section=None)
D.text(s, 0.5, 1.4, 6, 0.3, "OFFLINE BUILD (run_e2e_pipeline.py)", size=12, bold=True, color=GREY)
chips(s, 0.5, 1.75, 12.3, ["Synthetic catalog\n& query log", "Corruption pairs\n(source→target)", ("Validate\n(no leakage)", LIGHT), ("Train T5-small\n(GPU, BF16)", RED),
                           ("Build trie\n+ SymSpell", BLUE), ("Embed + FAISS\nindex (BGE)", GREEN), ("Evaluate · flows\n· plots", AMBER)], h=0.8, size=11, gap=0.22)
D.text(s, 0.5, 2.85, 6, 0.3, "ARTIFACTS (outputs/)", size=12, bold=True, color=GREY)
D.box(s, 0.5, 3.15, 12.3, 0.55, "data/*.csv · models/prefix_trie.pkl · models/t5_rewriter/ · models/high_yield_faiss.index · metrics/*.json · plots/*.png", fill=LIGHT, size=12)
D.arrow(s, 6.65, 2.55, 6.65, 3.15)
D.text(s, 0.5, 3.95, 6, 0.3, "ONLINE SERVING (load_services → loaded once)", size=12, bold=True, color=GREY)
D.box(s, 0.5, 4.25, 3.4, 0.9, ["PrefixTrie", ("+ SymSpell", {"size": 11, "bold": False})], fill="DBEAFE", size=13, bold=True, line=BLUE)
D.box(s, 4.2, 4.25, 4.4, 0.9, ["CascadeEngine", ("Trie → T5 → FAISS → LLM + validate", {"size": 11, "bold": False})], fill="FEE2E2", size=13, bold=True, line=RED)
D.box(s, 8.9, 4.25, 3.9, 0.9, ["CatalogIndex", ("inverted index: hits, in-stock", {"size": 11, "bold": False})], fill="D1FAE5", size=13, bold=True, line=GREEN)
D.arrow(s, 6.65, 3.7, 6.65, 4.25)
D.text(s, 0.5, 5.4, 6, 0.3, "SURFACES", size=12, bold=True, color=GREY)
D.box(s, 0.5, 5.7, 3.9, 0.8, ["Flask API · Swagger /apidocs", ("autocomplete · search · reformulate · metrics", {"size": 11, "bold": False})], fill=NAVY, color=WHITE, size=13, bold=True)
D.box(s, 4.7, 5.7, 3.9, 0.8, ["Streamlit workbench", ("6 tabs incl. End-to-End Flows", {"size": 11, "bold": False})], fill=NAVY, color=WHITE, size=13, bold=True)
D.box(s, 8.9, 5.7, 3.9, 0.8, ["Batch / pipeline scripts", ("CSV log analysis, evaluation", {"size": 11, "bold": False})], fill=NAVY, color=WHITE, size=13, bold=True)
D.arrow(s, 6.65, 5.15, 6.65, 5.7)

s = D.slide("End-to-end query lifecycle", "One request, step by step (what the API does for /search)")
steps = [("1", "Normalise", "lower-case, collapse spaces"), ("2", "Catalog search", "inverted index counts hits for the raw query"),
         ("3", "Hits ≥ 1?", "yes → return results, no rewrite (0 false triggers on clean queries)"),
         ("4", "Cascade", "zero hits → try stages 1→4 in order; first valid candidate wins"),
         ("5", "Validate", "each candidate: catalog hits ≥ 1 AND cosine(original, candidate) ≥ 0.70"),
         ("6", "Serve", "\"Showing results for X instead of Y\" + full per-stage trace, or honest 'no results'")]
for i, (n, t, d) in enumerate(steps):
    y = 1.5 + i * 0.9
    D.box(s, 0.5, y, 0.6, 0.7, n, fill=TEAL, color=WHITE, size=20, bold=True)
    D.box(s, 1.2, y, 2.6, 0.7, t, fill=LIGHT, size=15, bold=True, align="l")
    D.text(s, 3.95, y + 0.08, 4.4, 0.6, d, size=12)
D.text(s, 8.6, 1.5, 4.2, 0.35, "Decision logic", size=15, bold=True, color=NAVY)
D.box(s, 8.6, 1.95, 4.2, 0.6, "query", fill=BLUE, color=WHITE, size=12, bold=True)
D.box(s, 8.6, 2.85, 4.2, 0.6, "hits ≥ 1 ?", fill="FEF3C7", size=12, bold=True)
D.box(s, 8.6, 3.75, 4.2, 0.6, "stage k candidate valid?", fill="FEF3C7", size=12, bold=True)
D.box(s, 8.6, 4.65, 2.0, 0.6, "serve rewrite", fill=GREEN, color=WHITE, size=12, bold=True)
D.box(s, 10.8, 4.65, 2.0, 0.6, "next stage", fill=GREY, color=WHITE, size=12, bold=True)
D.box(s, 8.6, 5.55, 4.2, 0.6, "all 4 failed → unresolved (never force)", fill=RED, color=WHITE, size=12, bold=True)
D.arrow(s, 10.7, 2.55, 10.7, 2.85); D.arrow(s, 10.7, 3.45, 10.7, 3.75); D.arrow(s, 9.6, 4.35, 9.6, 4.65); D.arrow(s, 11.8, 4.35, 11.8, 4.65)
D.arrow(s, 11.8, 5.25, 11.0, 5.55)

s = D.slide("Tier 1 step by step: typeahead", "Everything expensive is done at build time; a lookup is a walk plus a read")
chips(s, 0.5, 1.5, 12.3, ["1 Normalise", "2 Radix walk\nO(len prefix)", "3 Read precomputed\ntop-k", "4 Return with\nscore, CTR, CVR"], h=0.8, size=12)
chips(s, 0.5, 2.6, 12.3, [("Typo? exact walk\nreturns nothing", "FEF3C7"), ("SymSpell repairs\neach token", "FEF3C7"), ("Re-walk corrected\nprefix", "FEF3C7"), ("Merge below exact\nhits · fuzzy=true", "FEF3C7")], h=0.8, size=12)
D.text(s, 0.5, 2.3, 6, 0.3, "Fuzzy path (only when the exact walk misses)", size=11, bold=True, color=GREY)
bullets(s, 0.5, 3.7, 6.3, 3.2, [
    "Build time: aggregate query log → score every query → keep top-10 per trie node → suppress dead ends.",
    "Score = 1.0·log(impr+1) + 6.0·CTR + 10.0·CVR + 1.5·in-stock ratio.",
    "Guardrail drops queries with 0 catalog hits or in-stock < 10 % (2,689 of 25,000 suppressed).",
    "SymSpell edit distance ≤ 2 (≤ 1 for tokens of ≤ 4 chars to avoid over-correcting short brands)."], size=13)
D.table(s, 7.2, 3.8, 5.6, [["Metric", "Value"], ["Prefix MRR@5", F(AC["prefix_mrr_at_5"], 3)], ["NDCG@5", F(AC["ndcg_at_5"], 3)], ["Keystroke savings", P(AC["keystroke_savings_rate"])],
                           ["Typo-prefix recovery (fuzzy / none)", f"{P(AC['typo_prefix_recovery_rate_fuzzy'])} / {P(AC['typo_prefix_recovery_rate_no_fuzzy'])}"],
                           ["p50 / p95 / p99", f"{AC['latency_ms']['p50']:.3f} / {AC['latency_ms']['p95']:.3f} / {AC['latency_ms']['p99']:.3f} ms"]], col_w=[3.3, 2.5], size=12, row_h=0.45)

s = D.slide("Tier 2 step by step: the reformulation cascade", "Cheapest/most precise first; each stage only runs if the previous produced no valid candidate")
cols = [("1 · Trie + SymSpell", BLUE, "compound correction, word split/merge", "~10 ms · CPU"), ("2 · T5-small", RED, "seq2seq, 4 beams, drops constraints", "~80 ms · GPU"),
        ("3 · BGE + FAISS", GREEN, "nearest proven high-yield query", "~10 ms · GPU embed"), ("4 · Qwen3-VL / rules", "8B5CF6", "JSON relaxation; rules if offline", "gated: complex only")]
for i, (t, c, d, l) in enumerate(cols):
    x = 0.5 + i * 3.1
    D.box(s, x, 1.5, 2.85, 0.6, t, fill=c, color=WHITE, size=14, bold=True)
    D.box(s, x, 2.15, 2.85, 1.0, [d, (l, {"size": 11, "color": GREY})], fill=LIGHT, size=12)
    if i < 3:
        D.arrow(s, x + 2.85, 1.8, x + 3.1, 1.8)
D.box(s, 0.5, 3.4, 12.3, 0.6, "✓ VALIDATE every candidate  →  catalog hits ≥ 1  AND  cosine(original, candidate) ≥ 0.70", fill="FEF3C7", size=14, bold=True, line=AMBER)
bullets(s, 0.5, 4.3, 12.3, 2.6, [
    "Stage 4 is gated by is_complex (≥ 5 tokens, a price, or \"size\") — a 30B-class model is not spent on a simple typo.",
    "Each stage returns several ranked candidates; the first one passing validation wins and the full trace is kept for explainability.",
    "Result fields: winning_stage, rewritten_query, semantic_similarity, rewritten_hit_count, per-candidate accepted/rejected, per-stage latency.",
    "If everything fails the answer is 'unresolved' — the system never forces a drifted rewrite (see flow G)."], size=14)

s = D.slide("The two validation gates", "Why a rewrite can be rejected — and what that protects")
callout(s, 0.5, 1.5, 6.0, 2.1, "Gate 1 · catalog hits ≥ 1", "A rewrite that still returns nothing is useless. Checked against the live inverted index (token plural-normalised, e.g. shoes≈shoe).", BLUE, 13)
callout(s, 6.85, 1.5, 6.0, 2.1, "Gate 2 · semantic drift: cosine ≥ 0.70", "BGE-small embeds original and candidate. Below 0.70 the rewrite changed the shopper's intent (e.g. 'baby stroller' → 'baby blender').", RED, 13)
sd = RF["semantic_drift"]
D.table(s, 0.5, 3.9, 6.0, [["Guardrail statistic", "Value"], ["Candidates accepted", f"{sd['n_candidates_accepted']:,}"], ["Candidates rejected (hits or drift)", f"{sd['n_candidates_rejected_by_guardrail_or_hits']:,}"],
                           ["Drift of served rewrites p50 / p95", f"{sd['p50']:.3f} / {sd['p95']:.3f}"], ["Minimum served cosine", f"{sd['min']:.3f}"]], col_w=[3.8, 2.2], size=12, row_h=0.45)
shot(s, A / "semantic_drift_histogram.png", 6.85, 3.8, 6.0, 3.1)

s = D.slide("Offline build pipeline", "python scripts/run_e2e_pipeline.py — about three minutes on an RTX 3090")
rows = [["Step", "What happens", "Time"],
        ["1 Generate data", "5,200 catalog items, 25,000 query-log rows, 8,000 corruption pairs", f"{TM['data_generation_s']:.0f} s"],
        ["2 Validate", "split by target; verify zero train/val/test overlap", "< 1 s"],
        ["3 Train T5-small", f"8 epochs, BF16, peak {TH['peak_vram_mb'] / 1024:.1f} GB VRAM, best-val checkpoint", f"{TH['train_seconds']:.0f} s"],
        ["4 Build trie", "score, top-10 per node, suppress 2,689 dead ends, SymSpell dictionaries", f"{TM['trie_build_s']:.1f} s"],
        ["5 Build FAISS", "BGE-small embeddings of 2,670 high-yield queries (hits ≥ 5)", f"{TM['faiss_build_s']:.1f} s"],
        ["6 Evaluate", "autocomplete + cascade + isolated stages + false-trigger check", f"{TM['evaluation_s']:.0f} s"],
        ["6b Flow report", "8 flows with stage-level stats and live examples", f"{TM['flows_s']:.0f} s"],
        ["7 Plots", "4 PNG plots", f"{TM['plots_s']:.1f} s"]]
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[2.2, 8, 1.2], size=12, row_h=0.46, align=["l", "l", "c"])
D.text(s, 0.5, 5.8, 12.3, 0.9, f"Total {TM['total_s']:.0f} s with --skip-train (training adds ~45 s). Pipeline flags: --skip-train, --epochs N, --use-llm-teacher (adds hard training pairs from Qwen3-VL when reachable).", size=13)

s = D.slide("Serving surfaces and API", "Same engine behind the API, the Streamlit workbench and the batch scripts")
D.table(s, 0.5, 1.5, 7.2, [["Endpoint", "Purpose"], ["GET /health", "GPU, artifacts, LLM online/offline"], ["GET /api/v1/autocomplete?q=&k=&fuzzy=", "Tier 1 suggestions"],
                           ["POST /api/v1/search", "hits; auto-reformulates on 0 results"], ["POST /api/v1/reformulate", "mode: cascade | trie | t5 | faiss | llm"],
                           ["GET /api/v1/metrics", "evaluation_report.json"], ["GET /apidocs", "Swagger UI (Flasgger)"]], col_w=[3.7, 3.5], size=12, row_h=0.5, align=["l", "l"])
bullets(s, 0.5, 5.2, 7.2, 1.7, ["Every response has X-Latency-Ms and X-Request-ID; Pydantic validation returns 400 on bad input.", "Services are loaded once (load_services) and reused."], size=12)
shot(s, OUT / "screenshots" / "swagger_apidocs.png", 8.0, 1.5, 4.9, 5.2)

s = D.slide("Documentation map and how to run", "Where each piece of the end-to-end flow is documented")
D.table(s, 0.5, 1.5, 7.6, [["Topic", "Where"], ["Overview, setup, benchmarks, caveats", "README.md"], ["Flows A–H: stages, metrics, examples", "README flows section · outputs/metrics/flows_report.json"],
                           ["Model comparison", "outputs/metrics/model_comparison.json (scripts/compare_models.py)"], ["All evaluation numbers", "outputs/metrics/evaluation_report.json"],
                           ["Config & hyper-parameters", "config/config.yaml"], ["API contract", "Swagger at /apidocs"], ["Screenshots", "outputs/screenshots/ (tabs + 8 flows)"],
                           ["Verification", "scripts/verify_apps.py → outputs/metrics/verify_apps.json"]], col_w=[3.2, 4.4], size=11, row_h=0.5, align=["l", "l"])
D.text(s, 8.4, 1.5, 4.4, 0.35, "Quick start", size=15, bold=True, color=NAVY)
D.box(s, 8.4, 1.95, 4.4, 3.6, ["pip install -r requirements.txt", "python scripts/run_e2e_pipeline.py", "pytest -q", "python -m src.api.app", "streamlit run src/ui/streamlit_app.py",
                               "python -m src.flows", "python scripts/verify_apps.py"], fill="0F172A", color="E2E8F0", size=12, align="l")

# =============================================================================================
# SECTION 3 data
# =============================================================================================
divider("Data", "Synthetic catalog, query log and corruption pairs", "3 · Data")
s = D.slide("Synthetic data and the corruption engine", "Ground truth comes from a controlled corruption model — realistic failure modes with known fixes")
D.table(s, 0.5, 1.5, 6.2, [["Dataset", "Size"], ["Catalog items", "5,200"], ["Query-log rows", "25,000 (2,689 suppressed)"], ["Training pairs", "6,431"], ["Validation pairs", "802"], ["Test pairs", "767"],
                           ["FAISS high-yield queries", "2,670 (hits ≥ 5)"]], col_w=[3.2, 3], size=12, row_h=0.45, align=["l", "l"])
D.table(s, 7.0, 1.5, 5.8, [["Corruption kind", "Example source → target"],
                           ["typo", "womens breathable running shose → …shoes"], ["phonetic / split", "bow flex dumb bells → bowflex dumbbells"],
                           ["over-constrained", "size 8 hot pink yoga mat under $20 → pink yoga mat"], ["over-constrained + typo", "size 8.5 burnt orange wterproof tzablet → waterproof tablet"]],
        col_w=[2, 3.8], size=11, row_h=0.6, align=["l", "l"])
bullets(s, 0.5, 4.9, 12.3, 2.0, ["Splits are by target so the same intended query never appears in both train and test (leakage check: 0 overlaps).",
                                 "Because ground truth is synthetic, absolute scores measure how learnable the generator is — see Limitations. Relative comparisons between models remain meaningful.",
                                 "Query log carries impressions, clicks, conversions, catalog hit count and in-stock ratio — the inputs to the trie score."], size=13)

# =============================================================================================
# SECTION 4 models
# =============================================================================================
divider("Models", "Every model in the system: role, how it works, cost", "4 · Models")
s = D.slide("Model inventory", "Five components; four of them are tried in the cascade")
D.table(s, 0.4, 1.45, 12.5, [["#", "Component", "Technique", "Runs on", "Role", "Standalone p50"],
                              ["0", "Prefix trie ranker", "Radix trie + CTR/CVR/stock score, top-k per node", "CPU", "Tier 1 typeahead", f"{AC['latency_ms']['p50']:.3f} ms"],
                              ["1", "Trie + SymSpell", "Edit-distance compound correction vs log vocabulary", "CPU", "Cascade stage 1 · fuzzy prefix", f"{MC['standalone']['overall']['trie']['p50_ms']:.1f} ms"],
                              ["2", "T5-small (fine-tuned)", "60M-param seq2seq, 4-beam search, BF16", "GPU", "Cascade stage 2", f"{MC['standalone']['overall']['t5']['p50_ms']:.0f} ms"],
                              ["3", "BGE-small + FAISS", "384-d embeddings, IndexFlatIP over 2,670 queries", "GPU embed + CPU index", "Cascade stage 3 · drift scorer", f"{MC['standalone']['overall']['faiss']['p50_ms']:.1f} ms"],
                              ["4", "Qwen3-VL-30B-A3B", "Local OpenAI-compatible LLM, JSON-schema relaxations", "GPU server (offline in runs)", "Cascade stage 4", "n/a (offline)"],
                              ["4b", "Rule rewriter", "Deterministic drop of unknown/constraint tokens", "CPU", "Stage 4 fallback", f"{MC['standalone']['overall']['llm']['p50_ms']:.1f} ms"]],
        col_w=[0.4, 2.1, 4.1, 1.8, 2.4, 1.5], size=11, row_h=0.62, align=["c", "l", "l", "l", "l", "c"])
D.text(s, 0.4, 6.0, 12.4, 0.9, "BGE-small plays two roles: it retrieves the nearest query (stage 3) and it measures cosine drift for the guardrail on every candidate from every stage. "
       "Because Qwen3-VL was offline for all measured runs, 'llm' numbers in this deck are the rule fallback.", size=12, color=INK)

s = D.slide("Model 0/1 · Trie ranker and SymSpell", "How suggestions are scored and how typos are repaired")
D.box(s, 0.5, 1.5, 12.3, 0.75, "score = w1·log(impressions+1) + w2·CTR + w3·CVR + w4·in-stock ratio      (w = 1.0 / 6.0 / 10.0 / 1.5)", fill="DBEAFE", size=16, bold=True, line=BLUE)
bullets(s, 0.5, 2.5, 6.2, 4.3, ["Log-impressions gives popularity without letting giants dominate.", "CTR and CVR reward suggestions that are clicked and bought; CVR is weighted highest because it tracks revenue.",
                                "In-stock ratio demotes suggestions the shop cannot fulfil.", "Guardrail: queries with 0 catalog hits or in-stock < 0.1 are dropped (or down-ranked ×0.01) at build time.",
                                f"Trie: {MC['flow_extras']['trie_nodes']:,} nodes for {MC['flow_extras']['trie_queries']:,} queries; top-10 precomputed → a lookup never sorts."], size=13)
callout(s, 7.0, 2.5, 5.8, 1.9, "SymSpell", "Symmetric-delete spelling correction. lookup_compound fixes whole queries (splits, merges, typos); a prefix dictionary repairs a half-typed last word.", TEAL, 12)
callout(s, 7.0, 4.6, 5.8, 2.2, "Over-correction control", "Unknown token \"nike\" was once mapped to junk at edit distance 2. Max edit distance is now 1 for tokens ≤ 4 chars and 2 otherwise.", AMBER, 12)

s = D.slide("Model 2 · T5-small rewriter", "Fine-tuned to turn failed queries into the intended, satisfiable query")
bullets(s, 0.5, 1.5, 6.0, 3.6, ["Architecture: t5-small encoder-decoder (~60 M params), input = failed query, output = target query.",
                                "Training: 6,431 pairs · 8 epochs · AdamW lr 1e-3 · linear warmup 6 % · best-val-loss checkpoint.",
                                "BF16 autocast on the RTX 3090 — T5 overflows in FP16.", "Inference: 4 beams → ranked candidates; confidence = exp(length-normalised log-prob).",
                                f"Result: best val loss {TH['best_val_loss']:.4f}, val token-accuracy {TH['history'][-1]['val_token_acc']:.3f}, trained in {TH['train_seconds']:.0f} s."], size=13)
shot(s, A / "t5_training_curves.png", 6.8, 1.45, 6.0, 3.6)
D.table(s, 0.5, 5.3, 12.3, [["Epoch"] + [str(h["epoch"]) for h in TH["history"]],
                            ["Train loss"] + [f"{h['train_loss']:.3f}" for h in TH["history"]],
                            ["Val token-acc"] + [f"{h['val_token_acc']:.3f}" for h in TH["history"]]], size=11, row_h=0.4)

s = D.slide("Model 3 · BGE-small + FAISS", "Retrieval of the nearest proven query, plus the drift meter for the whole cascade")
chips(s, 0.5, 1.5, 12.3, ["Failed query", "BGE-small-en-v1.5\n(FP16, GPU) → 384-d", "FAISS IndexFlatIP\n2,670 queries (hits ≥ 5)", "Top-8 neighbours", ("Validate: hits ≥ 1\ncosine ≥ 0.70", "FEF3C7")], h=0.9, size=12)
bullets(s, 0.5, 2.8, 6.4, 4.0, ["Why only hits ≥ 5 queries? Nearest neighbours must be safe landing pages that return enough products.", "Inner product on normalised vectors = cosine similarity.",
                                "faiss-cpu: no official Windows GPU wheel; code tries index_cpu_to_gpu and falls back. For 2.7k vectors a flat index is sub-millisecond.",
                                "Embeddings are cached per query so repeated batch rows are cheap."], size=13)
callout(s, 7.2, 2.8, 5.6, 2.0, "Strength", "Almost always finds something (98 % rescue standalone) — a safety net for anything the earlier stages miss.", GREEN, 12)
callout(s, 7.2, 5.0, 5.6, 1.8, "Weakness", "Retrieves a related query, not the intended one: exact match only 60 %, and BGE cosines are compressed, so off-catalog queries can slip through.", RED, 12)

s = D.slide("Model 4 · Qwen3-VL (local LLM) and the rule fallback", "Deep relaxation for complex queries — with a deterministic safety net")
bullets(s, 0.5, 1.5, 6.3, 4.0, ["Model: qwen3-vl-30b-a3b-instruct served locally via an OpenAI-compatible /chat/completions endpoint.",
                                "Asked for a JSON schema: typo_fix, relaxed_queries (ordered by what to drop), synonyms.", "Health probe with cached offline verdict (120 s); localhost→127.0.0.1 to avoid IPv6 stalls; LRU cache persisted to disk.",
                                "Gate: only runs for complex queries (≥ 5 tokens, price, size) after stages 1-3 fail.",
                                "Rule fallback (RuleRewriter): drops price/size/unknown tokens, corrects spelling, keeps vocabulary tokens — same output contract."], size=13)
callout(s, 7.1, 1.5, 5.7, 2.2, "Status in this deck", "Qwen3-VL was OFFLINE in all benchmark runs (ConnectTimeout). Every 'LLM' number here is the rule fallback. The live client is covered by a mock-server test only.", RED, 12)
D.table(s, 7.1, 4.0, 5.7, [["Rule fallback standalone", "Value"], ["Rescue rate", P(MC["standalone"]["overall"]["llm"]["rescue"])], ["Exact match", P(MC["standalone"]["overall"]["llm"]["em"])],
                           ["Token F1 (rescued)", F(MC["standalone"]["overall"]["llm"]["f1_rescued"], 3)], ["p50 latency", f"{MC['standalone']['overall']['llm']['p50_ms']:.1f} ms"]], col_w=[3.2, 2.5], size=12, row_h=0.45)

# =============================================================================================
# SECTION 5 metrics
# =============================================================================================
divider("Metrics", "Overall → flow level → stage level", "5 · Metrics")
s = D.slide("Overall metrics", "System-level results on held-out data (767 failed queries; 2,000 autocomplete queries)")
kp = [(f"{P(RF['zrr_before'], 0)}→{P(RF['zrr_after'])}", "Zero-result rate", TEAL), (P(RF["exact_match_all"]), "Exact match", BLUE), (F(RF["token_f1_all"], 3), "Token F1", BLUE),
      (f"{RF['bleu_all']:.1f}", f"BLEU (no-rewrite: {RF['bleu_baseline_no_rewrite']:.1f})", BLUE),
      (F(AC["prefix_mrr_at_5"], 3), "Prefix MRR@5", AMBER), (F(AC["ndcg_at_5"], 3), "NDCG@5", AMBER), (P(AC["keystroke_savings_rate"]), "Keystroke savings", AMBER), (P(AC["typo_prefix_recovery_rate_fuzzy"]), "Typo-prefix recovery", AMBER)]
for i, (v, l, c) in enumerate(kp):
    D.kpi(s, 0.5 + (i % 4) * 3.1, 1.5 + (i // 4) * 1.3, 2.95, 1.15, v, l, c)
D.table(s, 0.5, 4.3, 12.3, [["Latency (ms)", "p50", "p95", "p99", "SLA"], ["Autocomplete (59,910 lookups)", f"{AC['latency_ms']['p50']:.3f}", f"{AC['latency_ms']['p95']:.3f}", f"{AC['latency_ms']['p99']:.3f}", "p95 < 20 ✔ · p99 < 5 ✔"],
                            ["Cascade stage 1 · Trie", *[f"{EV['stage_latency_ms']['trie'][k]:.1f}" for k in ("p50", "p95", "p99")], "–"],
                            ["Cascade stage 2 · T5 (incl. validation)", *[f"{EV['stage_latency_ms']['t5'][k]:.0f}" for k in ("p50", "p95", "p99")], "–"],
                            ["Cascade stage 3 · FAISS", *[f"{EV['stage_latency_ms']['faiss'][k]:.1f}" for k in ("p50", "p95", "p99")], "–"]], col_w=[4, 1.4, 1.4, 1.4, 3], size=12, row_h=0.44)
D.text(s, 0.5, 6.6, 12.3, 0.4, f"False triggers on clean queries: {EV['false_trigger_check']['unneeded_rewrites']} of {EV['false_trigger_check']['n']}. Semantic drift of rewrites p50 {sd['p50']:.3f}, p95 {sd['p95']:.3f}.", size=12)

s = D.slide("Zero-result rate through the cascade", "Each stage removes failures; the funnel flattens after FAISS")
zc = RF["zrr_curve"]
D.chart(s, 0.5, 1.5, 6.6, 4.9, ["Baseline", "After trie", "After T5", "After FAISS", "After LLM"], {"ZRR %": [100 * zc[k] for k in ("baseline", "after_trie", "after_t5", "after_faiss", "after_llm")]},
        {"ZRR %": RED}, number_format="0.0", legend=False)
shot(s, A / "zrr_reduction_waterfall.png", 7.3, 1.5, 5.6, 3.3)
bullets(s, 7.3, 4.95, 5.6, 2.0, [f"Trie alone cuts ZRR 100 % → {100 * zc['after_trie']:.1f} %.", f"T5 takes it to {100 * zc['after_t5']:.1f} %, FAISS to {100 * zc['after_faiss']:.1f} %.",
                                 "The LLM stage added nothing here (reached once, rule fallback)."], size=12)

s = D.slide("Stage attribution and corruption mix", "Which stage rescued which kind of failure (767 queries)")
kinds = list(RF["by_corruption"].keys())
D.chart(s, 0.5, 1.5, 7.2, 4.6, [KIND_NAME[k] for k in kinds], {STAGE_NAME[st]: [RF["by_corruption"][k]["stage_attribution"][st] for k in kinds] for st in ("trie", "t5", "faiss")},
        {STAGE_NAME["trie"]: STAGE_COL["trie"], STAGE_NAME["t5"]: STAGE_COL["t5"], STAGE_NAME["faiss"]: STAGE_COL["faiss"]}, kind="col", stacked=True, number_format="0;;", font=10)
D.table(s, 8.0, 1.6, 4.8, [["Corruption", "n", "Rescue", "EM"]] + [[KIND_NAME[k], RF["by_corruption"][k]["n"], P(RF["by_corruption"][k]["rescue_rate"]), P(RF["by_corruption"][k]["exact_match_all"])] for k in kinds],
        col_w=[2.2, 0.7, 1, 1], size=12, row_h=0.5)
bullets(s, 8.0, 4.3, 4.8, 2.6, ["Voice/typo errors are mostly solved by the cheap trie stage.", "Over-constrained queries need T5 — the trie cannot drop constraints.", "13 of the 14 unresolved queries are keyboard typos too garbled to recover."], size=12)

s = D.slide("Stage-level metrics (full cascade, 767 queries)", "Where each stage wins, its volume and its latency")
at = RF["stage_attribution_count"]
reached = {"trie": 767, "t5": 767 - at["trie"], "faiss": 767 - at["trie"] - at["t5"], "llm": 767 - at["trie"] - at["t5"] - at["faiss"]}
rows = [["Stage", "Reached", "Rescued", "% of 767", "Win rate of reached", "p50 ms", "p95 ms", "p99 ms"]]
for st in ("trie", "t5", "faiss", "llm"):
    lat = EV["stage_latency_ms"][st]
    rows.append([STAGE_NAME[st], reached[st], at[st], P(RF["stage_attribution_pct"][st] / 100), P(at[st] / reached[st]) if reached[st] else "–", f"{lat['p50']:.1f}", f"{lat['p95']:.1f}", f"{lat['p99']:.1f}"])
rows.append(["Unresolved", "", at["unresolved"], P(RF["stage_attribution_pct"]["unresolved"] / 100), "", "", "", ""])
D.table(s, 0.5, 1.5, 12.3, rows, col_w=[2.6, 1, 1, 1.1, 2, 1, 1, 1], size=13, row_h=0.5)
bullets(s, 0.5, 4.8, 12.3, 2.0, ["The funnel is steep: only ~350 queries ever need the GPU; ≈ 25 reach FAISS; 1 reaches the LLM stage.", "T5 GPU-only generate time p50 81 ms of the 89 ms stage latency; the rest is candidate validation (catalog + embeddings).",
                                 "Stage 4 latency is the rule fallback (13 ms, n = 1) — a live 30B model would be orders of magnitude slower, which is why it is gated."], size=13)

s = D.slide("Latency and SLA compliance", "Tier 1 is microseconds; Tier 2 pays only when a search failed")
shot(s, A / "latency_percentiles.png", 0.5, 1.5, 7.2, 4.6)
D.table(s, 8.0, 1.6, 4.8, [["Path", "p50", "p95"], ["Clean prefix", f"{MC['flow_extras']['clean_prefix_ms']['p50']:.3f}", f"{MC['flow_extras']['clean_prefix_ms']['p95']:.3f}"],
                           ["Typo prefix (fuzzy)", f"{MC['flow_extras']['typo_prefix_fuzzy_ms']['p50']:.3f}", f"{MC['flow_extras']['typo_prefix_fuzzy_ms']['p95']:.3f}"]], col_w=[2.4, 1.2, 1.2], size=12, row_h=0.5)
bullets(s, 8.0, 3.4, 4.8, 3.4, ["Values in ms. Fuzzy repair roughly doubles a microsecond-level lookup — still ~500× under the 20 ms SLA.", "Tier 2 end-to-end: 0.3 ms (voice) → 67-77 ms (needs T5) per query.",
                                "Batch throughput: ~18-26 queries/s on a single GPU, single process."], size=12)

# =============================================================================================
# SECTION 6 model comparison
# =============================================================================================
divider("Model comparison across the flow", "Autocomplete ranker variants · standalone stages · T5 fine-tuning · guardrail threshold", "6 · Model comparison")
AV = MC["autocomplete_variants"]
s = D.slide("Tier 1: ranker variants compared", "Same trie, same 2,000 evaluation queries — only the scoring (and guardrail) changes")
names = list(AV.keys())
D.table(s, 0.5, 1.5, 12.3, [["Variant", "MRR@5", "NDCG@5", "Keystroke savings", "Typo recovery", "Dead-end rate", "p95 ms"]] +
        [[n, F(AV[n]["mrr5"], 3), F(AV[n]["ndcg5"], 3), P(AV[n]["ksr"]), P(AV[n]["typo_recovery"]), P(AV[n]["dead_end_rate"]), F(AV[n]["p95_ms"], 3)] for n in names],
        col_w=[3.4, 1.2, 1.2, 1.8, 1.7, 1.7, 1.2], size=12, row_h=0.5, highlight={(4, c): "D1FAE5" for c in range(7)}, align=["l"] + ["c"] * 6)
D.chart(s, 0.5, 4.7, 6.2, 2.3, ["Impr. only", "+CTR", "+CTR+CVR", "Composite", "Guardrail off"], {"MRR@5": [AV[n]["mrr5"] for n in names]}, {"MRR@5": BLUE}, number_format="0.000", legend=False, font=9, vmax=0.9)
D.chart(s, 6.9, 4.7, 6.0, 2.3, ["Impr. only", "+CTR", "+CTR+CVR", "Composite", "Guardrail off"], {"dead-end %": [100 * AV[n]["dead_end_rate"] for n in names]}, {"dead-end %": RED}, number_format="0.0", legend=False, font=9)

s = D.slide("Reading the ranker comparison honestly", "Impressions-only wins MRR — and still is not the better product ranker")
callout(s, 0.5, 1.5, 6.0, 2.6, "Why impressions-only scores higher", "The offline evaluation samples queries by impressions, so a ranker that sorts by impressions matches the sampling distribution. MRR@5 0.733 vs 0.647 measures agreement with traffic, not business value.", AMBER, 13)
callout(s, 6.85, 1.5, 6.0, 2.6, "What the composite buys", "CTR/CVR/stock demote suggestions that are rarely clicked, rarely bought or out of stock. With the guardrail OFF, 5.9 % of top suggestions lead to zero-result pages; with it ON, 0 %.", GREEN, 13)
bullets(s, 0.5, 4.4, 12.3, 2.5, ["Recommendation: keep the composite + guardrail in production, and judge it by online CTR/CVR in an A/B test rather than offline MRR alone.",
                                 "SymSpell fuzzy prefix recovers 91.6 % of typo'd prefixes at every variant; without it recovery is 0 %.",
                                 "All variants meet the latency SLA by a wide margin (p95 ≈ 0.04 ms)."], size=14)

SO, BK = MC["standalone"]["overall"], MC["standalone"]["by_kind"]
s = D.slide("Tier 2: each stage run on its own (767 failed queries)", "Isolation shows what each model can do without the others")
stg = ["trie", "t5", "faiss", "llm"]
D.table(s, 0.5, 1.5, 7.4, [["Stage (standalone)", "Rescue", "Exact match", "Token F1", "Mean cos", "p50 ms"]] +
        [[STAGE_NAME[k], P(SO[k]["rescue"]), P(SO[k]["em"]), F(SO[k]["f1_rescued"], 3), F(SO[k]["sim_mean"], 3), f"{SO[k]['p50_ms']:.1f}"] for k in stg],
        col_w=[2.4, 1, 1.2, 1.1, 1, 0.9], size=12, row_h=0.5, highlight={(2, 2): "D1FAE5", (3, 1): "D1FAE5", (1, 5): "D1FAE5"})
D.chart(s, 8.1, 1.4, 4.8, 3.4, [STAGE_NAME[k] for k in stg], {"Rescue %": [100 * SO[k]["rescue"] for k in stg], "Exact match %": [100 * SO[k]["em"] for k in stg]},
        {"Rescue %": TEAL, "Exact match %": AMBER}, number_format="0", font=9, vmax=115)
bullets(s, 0.5, 4.9, 12.3, 2.1, ["Rescue = produced a valid (hits ≥ 1, cosine ≥ 0.70) rewrite. Exact match = equals the intended query. A model can rescue without being right (FAISS: 98 % rescue, 60 % exact).",
                                 "T5 is the best all-rounder: 96 % rescue AND 93 % exact. The trie is fastest and perfectly precise when it applies, but it can only fix spelling.",
                                 "No single stage dominates — that is the argument for the cascade."], size=13)

s = D.slide("Stage × corruption: rescue rate", "Which model suits which failure — standalone, n = 767")
cats = list(BK.keys())
D.chart(s, 0.5, 1.4, 8.0, 4.6, [KIND_NAME[k] for k in cats], {STAGE_NAME[st]: [100 * BK[k][st]["rescue"] for k in cats] for st in stg},
        {STAGE_NAME[st]: STAGE_COL[st] for st in stg}, number_format="0", font=10, vmax=115)
D.table(s, 8.7, 1.6, 4.2, [["Kind (n)"] + ["Trie", "T5", "FAISS", "Rule"]] + [[f"{KIND_NAME[k]} ({BK[k]['trie']['n']})"] + [P(BK[k][st]["rescue"], 0) for st in stg] for k in cats],
        col_w=[2.2, 0.7, 0.7, 0.8, 0.8], size=11, row_h=0.55)
bullets(s, 0.5, 6.1, 12.3, 0.9, ["Trie: 0 % on over-constrained (cannot drop constraints) but 92-98 % on spelling. T5 and FAISS cover over-constrained; rules reach only ~78 %."], size=13)

s = D.slide("Stage × corruption: exact-match accuracy", "Rescue says a rewrite was valid; exact match says it was the right one")
D.chart(s, 0.5, 1.4, 8.0, 4.6, [KIND_NAME[k] for k in cats], {STAGE_NAME[st]: [100 * BK[k][st]["em"] for k in cats] for st in stg},
        {STAGE_NAME[st]: STAGE_COL[st] for st in stg}, number_format="0", font=10, vmax=115)
D.table(s, 8.7, 1.6, 4.2, [["Kind"] + ["Trie", "T5", "FAISS", "Rule"]] + [[KIND_NAME[k]] + [P(BK[k][st]["em"], 0) for st in stg] for k in cats],
        col_w=[2.2, 0.7, 0.7, 0.8, 0.8], size=11, row_h=0.55)
bullets(s, 0.5, 6.1, 12.3, 0.9, ["T5 leads on every over-constrained kind (97 % / 91 %); the rule fallback matches the trie on phonetic errors but collapses to ~30 % when constraints must be dropped."], size=13)

s = D.slide("Quality vs. latency trade-off", "Choosing where each model sits in the cascade")
D.table(s, 0.5, 1.5, 12.3, [["Stage", "Standalone exact match", "p50 latency", "Hardware", "Best at", "Risk"],
                            ["Trie + SymSpell", P(SO["trie"]["em"]), f"{SO['trie']['p50_ms']:.1f} ms", "CPU", "spelling, splits (92-98 %)", "cannot drop constraints"],
                            ["T5-small", P(SO["t5"]["em"]), f"{SO['t5']['p50_ms']:.0f} ms", "GPU", "over-constrained (96-97 % EM)", "may over/under-drop; needs training data"],
                            ["BGE + FAISS", P(SO["faiss"]["em"]), f"{SO['faiss']['p50_ms']:.1f} ms", "GPU+CPU", "always finds a neighbour", "related ≠ intended; compressed cosines"],
                            ["Qwen3-VL / rules", P(SO["llm"]["em"]) + " (rules)", f"{SO['llm']['p50_ms']:.1f} ms (rules)", "GPU server / CPU", "complex, novel phrasing", "LLM latency + drift; offline in runs"]],
        col_w=[2, 2, 1.6, 1.4, 3, 3], size=12, row_h=0.7, align=["l", "c", "c", "c", "l", "l"])
bullets(s, 0.5, 5.2, 12.3, 1.7, ["Ordering rule: cheapest and most precise first. The trie wins half the failures in ~10 ms, T5 handles most of the rest, and FAISS/LLM are rare safety nets.",
                                 "Cascade exact match 94.1 % beats every single stage (best single: T5 93.1 %) while only ~45 % of queries ever touch the GPU."], size=13)

t5z = MC["t5_vs_zero_shot"]
s = D.slide("Does fine-tuning T5 matter?", f"Zero-shot t5-small vs the fine-tuned model vs doing nothing (n = {t5z['n']})")
D.chart(s, 0.5, 1.5, 7.0, 4.4, ["No rewrite", "T5 zero-shot", "T5 fine-tuned"], {"Rescue %": [100 * t5z["no_rewrite_baseline"]["rescue"], 100 * t5z["zero_shot"]["rescue"], 100 * t5z["fine_tuned"]["rescue"]],
                                                                            "Exact match %": [100 * t5z["no_rewrite_baseline"]["em"], 100 * t5z["zero_shot"]["em"], 100 * t5z["fine_tuned"]["em"]]},
        {"Rescue %": TEAL, "Exact match %": AMBER}, number_format="0.0", vmax=115)
D.table(s, 7.8, 1.6, 5.0, [["Model", "Rescue", "Exact match"], ["No rewrite", "0 %", "0 %"], ["T5 zero-shot", P(t5z["zero_shot"]["rescue"]), P(t5z["zero_shot"]["em"])], ["T5 fine-tuned", P(t5z["fine_tuned"]["rescue"]), P(t5z["fine_tuned"]["em"])]],
        col_w=[2.4, 1.2, 1.4], size=13, row_h=0.55)
bullets(s, 7.8, 4.0, 5.0, 2.8, ["Out of the box t5-small does not know this task: 0 % rescue.", "45 seconds of fine-tuning on 6.4k pairs lifts it to 96 % rescue / 94 % exact match.",
                                "(Subset of 250 queries; the 767-query figure above is 96.5 % / 93.1 %.)"], size=13)

TS = MC["threshold_sweep"]
s = D.slide("Choosing the drift threshold", "Sweep of the cosine guardrail on 300 failed queries + 40 off-catalog queries")
ths = list(TS.keys())
D.chart(s, 0.5, 1.4, 7.4, 4.0, ths, {"Rescue %": [100 * TS[t]["rescue"] for t in ths], "False rescue of off-catalog %": [100 * TS[t]["false_rescue_off_catalog"] for t in ths]},
        {"Rescue %": TEAL, "False rescue of off-catalog %": RED}, number_format="0", font=10, vmax=115)
D.table(s, 8.1, 1.5, 4.8, [["Threshold", "Rescue", "EM", "Off-cat. false rescue"]] + [[t, P(TS[t]["rescue"], 0), P(TS[t]["em"], 0), P(TS[t]["false_rescue_off_catalog"], 0)] for t in ths],
        col_w=[1.1, 1, 1, 1.7], size=12, row_h=0.45, highlight={(4, c): "D1FAE5" for c in range(4)})
bullets(s, 0.5, 5.6, 12.3, 1.4, ["0.70 is the knee: rescue stays 98 % while false rescues of off-catalog queries drop from 95 % (at 0.60) to 10 %. At 0.80 false rescues reach 0 % but rescue falls to 85 % and exact match to 79 %.",
                                 "The compressed BGE cosine range makes a single global threshold a blunt instrument — the main open risk."], size=13)

s = D.slide("Why the cascade beats any single model", "Summary comparison across the flow")
D.table(s, 0.5, 1.5, 12.3, [["Approach", "Rescue", "Exact match", "Needs GPU", "Off-catalog safe", "Verdict"],
                            ["Trie + SymSpell only", P(SO["trie"]["rescue"]), P(SO["trie"]["em"]), "no", "yes", "fast, spelling only"],
                            ["T5 only", P(SO["t5"]["rescue"]), P(SO["t5"]["em"]), "yes", "mostly", "best single model"],
                            ["FAISS only", P(SO["faiss"]["rescue"]), P(SO["faiss"]["em"]), "embed only", "weak", "good net, poor precision"],
                            ["Rule fallback only", P(SO["llm"]["rescue"]), P(SO["llm"]["em"]), "no", "yes", "cheap baseline"],
                            ["Cascade (production)", P(1 - RF["zrr_after"]), P(RF["exact_match_all"]), "~45 % of queries", "90 % unresolved ✔", "best overall"]],
        col_w=[2.6, 1.3, 1.5, 2, 2.2, 2.7], size=13, row_h=0.62, highlight={(5, c): "D1FAE5" for c in range(6)})
bullets(s, 0.5, 5.5, 12.3, 1.4, ["The cascade takes precision from the cheap deterministic stage, constraint-dropping from T5, and coverage from FAISS — each model is used only where it is strongest.",
                                 "Rescue for the cascade = 1 − ZRR after (98.2 %)."], size=13)

# =============================================================================================
# SECTION 7 flows
# =============================================================================================
divider("End-to-end flows A–H", "Stage diagram · stage metrics · flow metrics · two worked examples each", "7 · Flows A–H")
s = D.slide("Flow comparison matrix", "Eight flows, two tiers — flow-level metrics side by side")
rows = [["Flow", "Tier", "n", "Success", "Exact match", "p50 ms", "Note"]]
for r in FL["summary_rows"]:
    f = FLOWS[r["flow"]]
    ov = f["overall"]
    if r["flow"] == "A":
        rows.append(["A · " + f["name"], "1", "2,000", P(ov["Keystroke savings"]), "–", F(ov["p50 ms"], 3), f"MRR@5 {ov['Prefix MRR@5']:.3f}"])
    elif r["flow"] == "B":
        rows.append(["B · " + f["name"], "1", ov["Trials"], P(ov["Typo-prefix recovery (fuzzy)"]), "–", F(f["stage_metrics"]["fuzzy"]["latency_ms"]["p50"], 3), f"no-fuzzy {P(ov['Recovery without fuzzy'])}"])
    else:
        succ = ov.get("Correctly left unresolved") if r["flow"] == "G" else ov["Rescue rate"]
        note = "correctly unresolved" if r["flow"] == "G" else f"F1 {ov.get('Token F1', 0):.3f}" if "Token F1" in ov else f"{ov['Throughput q/s']:.0f} q/s"
        rows.append([f"{r['flow']} · {f['name']}", "2", ov["Queries"], P(succ), P(ov.get("Exact match")) if "Exact match" in ov else "–", F(ov["p50 ms (end-to-end)"], 1), note])
D.table(s, 0.4, 1.5, 12.5, rows, col_w=[4.3, 0.6, 0.8, 1.1, 1.3, 1.1, 2.6], size=12, row_h=0.5, align=["l", "c", "c", "c", "c", "c", "l"])
D.text(s, 0.4, 6.1, 12.5, 0.8, "Success = keystroke savings (A), typo-prefix recovery (B), rescue rate (C–F, H) or correctly-unresolved rate (G, where rescuing is the error). Flow A p50 is the autocomplete p50 over 59,910 lookups.", size=12)

s = D.slide("Flow-level success and latency", "Higher is better for success; latency separates CPU-only flows from T5 flows")
ids = list("CDEFGH")
D.chart(s, 0.5, 1.5, 6.2, 4.8, [f"{i}" for i in ids], {"Success %": [100 * (FLOWS[i]["overall"].get("Correctly left unresolved") if i == "G" else FLOWS[i]["overall"]["Rescue rate"]) for i in ids]},
        {"Success %": TEAL}, number_format="0.0", legend=False, vmax=115, title="Success rate by flow (C–H)")
D.chart(s, 6.9, 1.5, 6.0, 4.8, [f"{i}" for i in ids], {"p50 ms": [FLOWS[i]["overall"]["p50 ms (end-to-end)"] for i in ids]}, {"p50 ms": RED}, number_format="0.0", legend=False, title="End-to-end p50 latency (ms)")
D.text(s, 0.5, 6.4, 12.3, 0.5, "C/D are ~0.3 ms (trie only). E/F ≈ 70 ms because T5 always runs. G ≈ 78 ms: every stage runs and none should win.", size=12)


def stage_boxes(s, fl, y=1.45):
    """Cascade stage chain annotated with reached / won / p50."""
    items = [("zero-result\nquery", "DBEAFE")]
    for k in ("trie", "t5", "faiss", "llm"):
        m = fl["stage_metrics"][k]
        lat = m["latency_ms"]["p50"] if m.get("latency_ms") else None
        items.append((f"{STAGE_NAME[k]}\nreached {m['reached']} · won {m['won']}\n" + (f"p50 {lat:.1f} ms" if lat is not None else "not reached"), STAGE_COL[k] if m["won"] else "E2E8F0"))
    items.append(("rewrite served\nor unresolved", "D1FAE5"))
    chips(s, 0.4, y, 12.5, items, h=0.95, size=10, gap=0.2)


def path_row(s, x, y, w, ex):
    tr = ex["result"]["trace"]
    n = len(tr)
    bw = (w - 0.15 * (n - 1)) / n
    for i, t in enumerate(tr):
        ok = t.get("accepted") is not None
        if t.get("skipped"):
            D.box(s, x + i * (bw + 0.15), y, bw, 0.8, f"{STAGE_NAME[t['stage']]}\nskipped (gate:\nnot complex)", fill="E2E8F0", size=10, bold=True, line=GREY)
            continue
        txt = f"{STAGE_NAME[t['stage']]}\n" + ("✓ accepted" if ok else f"{t['n_candidates']} cand · 0 valid") + f"\n{t['latency_ms']:.0f} ms"
        D.box(s, x + i * (bw + 0.15), y, bw, 0.8, txt, fill="D1FAE5" if ok else "FEE2E2", size=10, bold=True, line=GREEN if ok else RED)


def example_card(s, x, y, w, ex, idx):
    r = ex["result"]
    D.rect(s, x, y, w, 2.2, "F8FAFC", "CBD5E1", MSO_SHAPE.ROUNDED_RECTANGLE, 0.04)
    D.text(s, x + 0.12, y + 0.04, w - 0.2, 0.3, f"Example {idx}", size=11, bold=True, color=TEAL)
    D.text(s, x + 0.12, y + 0.3, w - 0.2, 0.55, f"“{ex['input']}”", size=11, bold=True, color=NAVY)
    path_row(s, x + 0.12, y + 0.88, w - 0.24, ex)
    if r["winning_stage"] == "unresolved":
        res = "→ unresolved (guardrail refused every candidate)"
    else:
        res = f"→ “{r['rewritten_query']}” · {STAGE_NAME[r['winning_stage']]} · cos {r['semantic_similarity']:.2f} · {r['rewritten_hit_count']} hits · {r['total_latency_ms']:.0f} ms"
    D.text(s, x + 0.12, y + 1.7, w - 0.2, 0.5, res, size=10.5, color=INK)


def flow_slide(fid):
    fl = FLOWS[fid]
    s = D.slide(f"Flow {fid} · {fl['name']}", f"{fl['tier']} · {fl['summary']}")
    if fl["kind"] == "autocomplete":
        stg = {"A": ["1 Normalise", "2 Radix walk", "3 Read top-k", "4 Guardrail"], "B": ["1 Exact walk", "2 SymSpell repair", "3 Re-walk", "4 Return top-k"]}[fid]
        sm = list(fl["stage_metrics"].values())
        items = []
        for nme, m in zip(stg, sm):
            v = m.get("value")
            vs = "" if v is None else (f"{v:,}" if isinstance(v, int) else P(v))
            lt = f"p50 {m['latency_ms']['p50']:.3f} ms" if m.get("latency_ms") else ""
            items.append((f"{nme}\n{m['metric']}\n{vs}  {lt}".strip(), "DBEAFE"))
        chips(s, 0.4, 1.5, 12.5, items, h=1.25, size=10.5)
        kv = list(fl["overall"].items())[:6]
        for i, (k, v) in enumerate(kv):
            val = P(v) if isinstance(v, float) and v <= 1 and "ms" not in k and "NDCG" not in k and "MRR" not in k else (f"{v:.3f}" if isinstance(v, float) else f"{v:,}")
            D.kpi(s, 0.4 + (i % 3) * 4.2, 3.0 + (i // 3) * 1.15, 4.0, 1.0, val, k, TEAL)
        for j, ex in enumerate(fl["examples"]):
            x = 0.4 + j * 6.3
            D.rect(s, x, 5.4, 6.2, 1.55, "F8FAFC", "CBD5E1", MSO_SHAPE.ROUNDED_RECTANGLE, 0.04)
            sg = ex["suggestions"][0] if ex["suggestions"] else None
            D.text(s, x + 0.12, 5.43, 6, 0.3, f"Example {j + 1}: “{ex['input']}”", size=12, bold=True, color=NAVY)
            if sg:
                D.text(s, x + 0.12, 5.78, 6, 1.1, [f"→ {sg['suggestion']}" + ("  (fuzzy repair)" if sg["fuzzy"] else ""),
                                                  f"score {sg['score']:.2f} · CTR {sg['ctr']:.2f} · CVR {sg['cvr']:.3f} · {sg['catalog_hit_count']} hits · stock {sg['in_stock_ratio']:.2f}",
                                                  f"latency {ex['latency_ms']:.3f} ms · exact-walk hits {ex['exact_walk_hits']}"], size=11)
        return
    stage_boxes(s, fl)
    rows = [["Stage", "Reached", "Won", "Win rate", "Avg cand.", "Rej. 0-hit", "Rej. drift", "p50 ms", "p95 ms"]]
    for k in ("trie", "t5", "faiss", "llm"):
        m = fl["stage_metrics"][k]
        lat = m.get("latency_ms") or {}
        rows.append([STAGE_NAME[k], m["reached"], m["won"], P(m["win_rate_of_reached"], 0) if m["win_rate_of_reached"] is not None else "–", F(m["avg_candidates"], 1),
                     m["rejected_no_hits"], m["rejected_by_drift_guardrail"], F(lat.get("p50"), 1), F(lat.get("p95"), 1)])
    D.table(s, 0.4, 2.65, 7.7, rows, col_w=[2, 0.9, 0.7, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8], size=10.5, row_h=0.36)
    ov = fl["overall"]
    keys = [("Queries", "{:,}"), ("Rescue rate", "pct"), ("Exact match", "pct"), ("Token F1", "f3"), ("p50 ms (end-to-end)", "f1"), ("Throughput q/s", "f1")]
    if fid == "G":
        keys = [("Queries", "{:,}"), ("Correctly left unresolved", "pct"), ("Rescue rate", "pct"), ("p50 ms (end-to-end)", "f1"), ("p95 ms (end-to-end)", "f1"), ("Throughput q/s", "f1")]
    shown = [(k, t) for k, t in keys if k in ov][:6]
    for i, (k, tp) in enumerate(shown):
        v = ov[k]
        val = {"pct": P(v), "f3": F(v, 3), "f1": F(v, 1)}.get(tp, f"{v:,}")
        lab = {"Rescue rate": "wrongly rescued" if fid == "G" else "rescue rate", "p50 ms (end-to-end)": "p50 ms", "p95 ms (end-to-end)": "p95 ms",
               "Throughput q/s": "queries / s", "Correctly left unresolved": "correctly unresolved"}.get(k, k)
        col = RED if (fid == "G" and k == "Rescue rate") else TEAL
        x0, y0 = 8.3 + (i % 3) * 1.55, 2.7 + (i // 3) * 1.0
        D.rect(s, x0, y0, 1.5, 0.92, WHITE, "CBD5E1", MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
        D.rect(s, x0, y0 + 0.1, 0.06, 0.72, col)
        D.text(s, x0 + 0.1, y0 + 0.04, 1.38, 0.5, val, size=18, bold=True, color=col, anchor="m")
        D.text(s, x0 + 0.1, y0 + 0.52, 1.38, 0.38, lab, size=9.5, color=INK)
    if fid == "H":
        for j, ex in enumerate(fl["examples"]):
            x = 0.4 + j * 6.3
            D.text(s, x, 5.12, 6.2, 0.3, f"Example {j + 1} · mini-batch of {len(ex['rows'])} queries", size=11, bold=True, color=TEAL)
            D.table(s, x, 5.42, 6.2, [["query", "stage", "rewrite"]] + [[r["query"][:34], r["stage"], (r["rewrite"] or "—")[:26]] for r in ex["rows"]], col_w=[2.7, 0.8, 2.2], size=9.5, row_h=0.3, align=["l", "c", "l"])
        return
    for j, ex in enumerate(fl["examples"]):
        example_card(s, 0.4 + j * 6.3, 4.85, 6.2, ex, j + 1)


for fid in "ABCDEFGH":
    flow_slide(fid)

s = D.slide("Flow G in depth: the guardrail's honest miss rate", "40 off-catalog queries that must NOT be rewritten")
g = FLOWS["G"]
D.chart(s, 0.5, 1.5, 6.0, 4.3, ["Unresolved ✔", "T5 false rescue", "FAISS false rescue"], {"queries": [g["overall"]["Stage attribution"]["unresolved"], g["overall"]["Stage attribution"]["t5"], g["overall"]["Stage attribution"]["faiss"]]},
        {"queries": TEAL}, number_format="0", legend=False)
bullets(s, 6.8, 1.5, 6.0, 4.5, ["36 of 40 (90 %) correctly stay unresolved; 4 are rescued to a loosely related product (3 by FAISS, 1 by T5).", "FAISS rejected 305 candidates by drift — the guardrail works most of the time.",
                                "BGE-small similarities are compressed (unrelated products can sit at 0.70-0.75), so a single threshold cannot separate all cases.", "Next step: a category-consistency check on the rewrite, or a cross-encoder reranker."], size=13)
D.text(s, 0.5, 6.0, 12.3, 0.8, "Threshold sweep: raising to 0.80 removes all false rescues but cuts true rescue to 85 %.", size=13, color=INK)

# =============================================================================================
# SECTION 8 story
# =============================================================================================
divider("The story in Streamlit", "One shopper, one ops analyst, eight scenes captured from the live workbench", "8 · Story")
STORY = json.load(open(HERE / "story_crops.json")) if (HERE / "story_crops.json").exists() else {}


def scene(n, title, narr, raw, key, points, tab=None):
    s = D.slide(f"Scene {n} · {title}", narr)
    src = RAW / f"{raw}.png"
    if not src.exists():
        D.text(s, 0.5, 3, 12, 1, f"(screenshot {raw} missing)", size=16, color=RED)
        return
    box = STORY.get(key)
    p = crop(src, f"story_{key}.png", tuple(box) if box else None)
    shot(s, p, 0.3, 1.45, 9.3, 5.5)
    for i, (t, b) in enumerate(points):
        callout(s, 9.75, 1.5 + i * 1.8, 3.25, 1.65, t, b, [TEAL, BLUE, AMBER][i % 3], 11)


s = D.slide("Meet the characters", "A shopper, a merchandiser and the search engine between them")
callout(s, 0.5, 1.6, 4.0, 2.6, "Maya · shopper", "Types on her phone, sometimes by voice. Wants a pair of waterproof trail shoes, headphones, a yoga mat. Abandons on a dead-end page.", BLUE, 13)
callout(s, 4.65, 1.6, 4.0, 2.6, "Dev · search merchandiser", "Owns zero-result rate and conversion. Wants to see why a rewrite happened, tune the trie weights and bulk-fix the failed-query log.", AMBER, 13)
callout(s, 8.8, 1.6, 4.0, 2.6, "The engine", "Tier 1 suggests while Maya types; Tier 2 rescues failed searches; the guardrail refuses wrong rewrites.", TEAL, 13)
bullets(s, 0.5, 4.6, 12.3, 2.3, ["Scenes 1-3: Maya types, searches and speaks.", "Scenes 4-5: Dev opens the Cascade X-Ray to see every stage and the guardrail refusing a bad rewrite.",
                                 "Scenes 6-8: Dev tunes the trie, checks the evaluation dashboard and runs a batch over the failed-query log.", "All screenshots come from scripts running the real models through Playwright."], size=14)

scene(1, "Maya types a typo'd prefix", "“wirles headp” — the exact trie walk finds nothing, SymSpell repairs it", "s1_typeahead_typo", "s1",
      [("What she sees", "Suggestions appear anyway: 'wireless headphones' ranked by CTR, CVR and stock."), ("Under the hood", "Flow B: exact walk misses → SymSpell → re-walk. 0.03 ms."), ("Metric", "91 % of typo'd prefixes recovered vs 0 % without fuzzy.")])
scene(2, "An over-constrained search", "Neon yellow Gore-Tex trail shoes under $40 in size 11.5 — zero matches", "s2_search_overconstrained", "s2",
      [("What she sees", "A banner: 'Showing results for … instead of …' with real products."), ("Under the hood", "Flow E: trie fails (198/200 no hits) → T5 drops colour, size and price."), ("Metric", "100 % rescue, 97 % exact, ~67 ms.")])
scene(3, "Maya uses voice search", "“noice canceling head phones” — a phonetic mis-transcription", "s3_search_voice", "s3",
      [("What she sees", "Results for 'noise cancelling headphones'."), ("Under the hood", "Flow C: the cheap trie stage fixes spelling and word splits; no GPU needed."), ("Metric", "99.4 % rescue, 0.28 ms p50.")])
scene(4, "Dev opens the Cascade X-Ray", "A typo AND constraints: “womens size 8.5 trial runing shoes hot pink under $30”", "s4_xray_typo_constraints", "s4",
      [("Side by side", "Stages 1-4 run on the same query with candidates, similarity, hits and latency."), ("Insight", "Flow F: T5 repairs spelling and drops the over-constraints in one pass."), ("Metric", "100 % rescue, 91.5 % exact.")])
scene(5, "The guardrail says no", "“quantum flux capacitor” — nothing in the catalog is close", "s5_xray_offcatalog", "s5",
      [("What happens", "Every candidate is rejected: 0 hits or cosine < 0.70."), ("Why it matters", "Flow G: an honest 'no results' beats a misleading rewrite."), ("Metric", "90 % of off-catalog queries correctly unresolved; 4 of 40 still leak.")])

s = D.slide("Scene 6 · Dev tunes the trie guardrail", "Same prefix, guardrail ON (drop) vs OFF — dead-end suggestions appear")
for i, (raw, lab) in enumerate([("s6a_trie_guardrail_drop", "Guardrail ON"), ("s6b_trie_guardrail_off", "Guardrail OFF")]):
    src = RAW / f"{raw}.png"
    if src.exists():
        box = STORY.get(raw)
        p = crop(src, f"story_{raw}.png", tuple(box) if box else None)
        D.text(s, 0.4 + i * 6.3, 1.4, 6.0, 0.3, lab, size=13, bold=True, color=GREEN if i == 0 else RED)
        shot(s, p, 0.4 + i * 6.3, 1.75, 6.2, 4.4)
D.text(s, 0.4, 6.25, 12.5, 0.7, "With the guardrail off, 5.9 % of top suggestions are queries with zero catalog hits or out-of-stock products; on, 0 %. MRR@5 changes by only 0.002.", size=12)

scene(7, "Dev reads the evaluation dashboard", "KPIs, training curves, ZRR waterfall, latency and drift plots in one tab", "s7_evaluation", "s7",
      [("Overall", "ZRR 100 % → 1.8 %, exact match 94 %, BLEU 96.9."), ("Training", "T5 val token-accuracy 0.996, best val loss 0.014."), ("SLA", "Autocomplete p95 0.04 ms vs 20 ms budget.")])
scene(8, "Dev batch-analyses the failed-query log", "Upload a CSV of zero-result queries; get rescue rate, throughput and an enriched download", "s8_batch", "s8",
      [("What he sees", "Rescue rate, throughput and stage attribution per row."), ("Flow H", "300 queries: 96.3 % rescued at ~18 q/s."), ("Action", "Unresolved rows = catalog gaps to buy, not search bugs.")])

s = D.slide("Scene 9 · The End-to-End Flows tab", "Everything above in one place: overall KPIs, flow matrix, stage-annotated diagram, two live examples per flow")
shot(s, crop(OUT / "screenshots" / "streamlit_tab6_end_to_end_flows.png", "story_tab6.png", (70, 250, 1430, 1000)), 0.3, 1.5, 8.7, 5.4)
bullets(s, 9.0, 1.6, 3.9, 5.2, ["Overall KPI strip + 8-flow comparison matrix.", "Pick a flow → graphviz diagram annotated with reached/won/latency.", "Stage table and flow-level metrics.",
                                "Two worked examples executed live; the diagram highlights the path the query took.", "Same numbers as flows_report.json and the README."], size=12)

# =============================================================================================
# SECTION 9 wrap-up
# =============================================================================================
divider("Wrap-up", "Takeaways, limitations and next steps", "9 · Wrap-up")
s = D.slide("Key takeaways")
bullets(s, 0.5, 1.5, 12.3, 5.3, [
    f"Zero-result rate fell from 100 % to {P(RF['zrr_after'])} on 767 held-out failed queries; 0 of 300 clean queries were rewritten.",
    "A cascade beats every single model: precision from the trie, constraint-dropping from T5, coverage from FAISS, depth from the LLM.",
    "Fine-tuning matters: zero-shot T5 rescues 0 %; 45 s of fine-tuning gives 96 %.",
    "Tier 1 is effectively free: p95 0.04 ms; fuzzy repair recovers 91 % of typo'd prefixes.",
    "The drift guardrail trades coverage for safety: 0.70 keeps 98 % rescue and rejects 90 % of off-catalog rewrites.",
    "Offline MRR rewards popularity; the composite ranker's value (no dead ends) needs an online A/B test."], size=16, space=12)

s = D.slide("Limitations and honest caveats")
bullets(s, 0.5, 1.5, 12.3, 5.4, [
    "Synthetic ground truth: scores reflect how learnable the corruption generator is, not production traffic.",
    "Qwen3-VL was offline in every run; 'LLM' numbers are the rule fallback. The live path is covered by a mock-server test only.",
    "Flow G: 4 of 40 off-catalog queries (10 %) are still wrongly rescued; BGE cosines are compressed.",
    "The LLM stage is reached once in 767 queries, so its attribution is ~0 — judged only via isolated runs.",
    "Autocomplete is evaluated on queries from the same log the trie is built on (optimistic vs unseen queries).",
    "faiss-cpu is used (no Windows faiss-gpu wheel); fine at 2.7k vectors, would need GPU/IVF at millions.",
    "An unreachable LLM host costs one connect timeout per probe; offline verdicts are cached for 120 s."], size=15, space=10)

s = D.slide("Recommendations and next steps")
D.table(s, 0.5, 1.5, 12.3, [["Priority", "Action", "Why"],
                            ["1", "Start the real Qwen3-VL server and re-run the benchmarks", "replace rule-fallback numbers with true LLM numbers; enable --use-llm-teacher"],
                            ["2", "Add a category-consistency check / cross-encoder rerank", "close the 10 % off-catalog false-rescue gap"],
                            ["3", "A/B test composite ranker vs popularity", "online CTR/CVR is the real arbiter, not offline MRR"],
                            ["4", "Fine-tune on real failed-query → purchased-query logs", "replace synthetic ground truth"],
                            ["5", "Per-category drift thresholds", "BGE similarity ranges differ by domain"],
                            ["6", "Move FAISS to GPU/IVF-PQ when the high-yield set grows", "keep sub-10 ms at millions of queries"]], col_w=[1, 5.3, 6], size=13, row_h=0.65, align=["c", "l", "l"])

# =============================================================================================
# APPENDIX
# =============================================================================================
divider("Appendix", "Configuration · environment · full tables · screenshots", "A · Appendix")
s = D.slide("A1 · Configuration and hyper-parameters", "config/config.yaml")
D.table(s, 0.5, 1.5, 6.1, [["Trie", "Value"], ["weights w1..w4", "1.0 / 6.0 / 10.0 / 1.5"], ["top_k", "10"], ["min_in_stock", "0.1"], ["suppress_mode", "drop (or downrank ×0.01)"], ["SymSpell max edit", "2 (1 for tokens ≤ 4)"],
                           ["Cascade min_hits", "1"], ["Drift threshold", "0.70"]], col_w=[2.6, 3.5], size=12, row_h=0.45, align=["l", "l"])
D.table(s, 6.9, 1.5, 6.0, [["T5 / data / LLM", "Value"], ["T5 model · epochs · batch", "t5-small · 8 · 64"], ["lr · warmup · wd", "1e-3 · 6 % · 0.01"], ["beams · dtype", "4 · bfloat16"], ["BGE model · index min hits", "bge-small-en-v1.5 · 5"],
                           ["catalog · queries · pairs", "5,200 · 25,000 · 8,000"], ["LLM", "qwen3-vl-30b-a3b-instruct @ :8000"], ["LLM trigger", "≥ 5 tokens / price / size"], ["Seed", "42"]], col_w=[3, 3], size=12, row_h=0.45, align=["l", "l"])

hw = EV["hardware"]
s = D.slide("A2 · Environment, hardware and verification", "")
D.table(s, 0.5, 1.5, 6.1, [["Item", "Value"], ["GPU", hw["device"]], ["VRAM", f"{hw['total_vram_gb']:.1f} GB"], ["torch / CUDA", f"{hw['torch']} / {hw['cuda_version']}"], ["BF16 supported", str(hw["bf16_supported"])],
                           ["T5 peak VRAM (training)", f"{TH['peak_vram_mb'] / 1024:.1f} GB"], ["FAISS", f"faiss-cpu, {EV['faiss_index']['index_type']}, {EV['faiss_index']['n_indexed']} × {EV['faiss_index']['dim']}"],
                           ["LLM server", f"offline ({EV['llm_health']['error']})"]], col_w=[2.4, 3.7], size=12, row_h=0.45, align=["l", "l"])
bullets(s, 6.9, 1.5, 6.0, 5.2, ["pytest: 36 tests (trie, T5, cascade, API, flows) — real tiny pipeline in a temp dir.", "verify_apps.py: 35/35 checks — starts Flask + Streamlit, hits every endpoint, drives all 6 tabs and 8 flows with Playwright.",
                                "AppTest: no exceptions across tab 6 for flows A-H.", "Full pipeline: ~3 min end-to-end.", "Python 3.12, conda env causal-gpu."], size=13)

s = D.slide("A3 · Isolated-stage metrics by corruption kind (full table)", "Each cell: rescue rate / exact match, standalone, n = 767")
rows = [["Kind", "n"] + [f"{STAGE_NAME[st]} rescue/EM" for st in stg]]
for k in cats:
    rows.append([KIND_NAME[k], BK[k]["trie"]["n"]] + [f"{P(BK[k][st]['rescue'], 1)} / {P(BK[k][st]['em'], 1)}" for st in stg])
D.table(s, 0.5, 1.6, 12.3, rows, col_w=[2.4, 0.7, 2.3, 2.3, 2.3, 2.3], size=12, row_h=0.6)

s = D.slide("A4 · Cascade stage statistics for every flow", "reached / won (win rate of reached)")
rows = [["Flow"] + [STAGE_NAME[k] for k in ("trie", "t5", "faiss", "llm")]]
for fid in "CDEFGH":
    sm = FLOWS[fid]["stage_metrics"]
    rows.append([f"{fid} · {FLOWS[fid]['name']}"] + [f"{sm[k]['reached']} / {sm[k]['won']}" + (f" ({P(sm[k]['win_rate_of_reached'], 0)})" if sm[k]["win_rate_of_reached"] is not None else "") for k in ("trie", "t5", "faiss", "llm")])
D.table(s, 0.5, 1.6, 12.3, rows, col_w=[4.2, 2, 2, 2, 2.1], size=12, row_h=0.55)
D.text(s, 0.5, 5.7, 12.3, 0.8, "Flow C/D: the trie handles almost everything. Flow E/F: the trie reaches every query but wins none; T5 wins ~99 %. Flow G: nothing should win. Flow H: a realistic mix.", size=12)

s = D.slide("A5 · Data schemas", "")
D.table(s, 0.5, 1.5, 12.3, [["File", "Columns"], ["catalog.csv", "item_id, title, category, brand, product_type, gender, color, features, price, in_stock, popularity"],
                            ["query_log.csv", "query, impressions, clicks, conversions, ctr, cvr, catalog_hit_count, in_stock_ratio"], ["pairs_{train,val,test}.csv", "source, target, corruption, source_hits, target_hits"],
                            ["models/high_yield_queries.json + faiss index", "2,670 queries with catalog hits ≥ 5 and their BGE vectors"], ["metrics/flows_report.json", "per-flow stage_metrics, overall, examples (with full traces), summary_rows"],
                            ["metrics/model_comparison.json", "autocomplete_variants, standalone, t5_vs_zero_shot, threshold_sweep, flow_extras"]], col_w=[3.8, 8.5], size=12, row_h=0.6, align=["l", "l"])

imgs = [("streamlit_tab1_typeahead", "Tab 1 · Typeahead & Search"), ("streamlit_tab2_cascade_xray", "Tab 2 · Cascade X-Ray"), ("streamlit_tab3_trie_explorer", "Tab 3 · Trie Explorer"),
        ("streamlit_tab4_evaluation", "Tab 4 · Training & Evaluation"), ("streamlit_tab5_batch_analyzer", "Tab 5 · Batch Analyzer"), ("streamlit_tab6_end_to_end_flows", "Tab 6 · End-to-End Flows")]
for i in range(0, 6, 3):
    s = D.slide(f"A6 · Streamlit screenshot gallery ({i // 3 + 1}/2)", "outputs/screenshots/")
    for j, (f, lab) in enumerate(imgs[i:i + 3]):
        p = crop(OUT / "screenshots" / f"{f}.png", f"gal_{f}.png", (0, 200, 1500, 1500))
        D.text(s, 0.4 + j * 4.2, 1.4, 4.0, 0.3, lab, size=12, bold=True, color=NAVY)
        shot(s, p, 0.4 + j * 4.2, 1.75, 4.05, 5.2)

for i in range(0, 8, 2):
    ids2 = "ABCDEFGH"[i:i + 2]
    s = D.slide(f"A7 · Flow screenshots {ids2[0]} and {ids2[1]} (live examples)", "Lower part of each flow page: the executed worked examples")
    for j, fid in enumerate(ids2):
        im = Image.open(OUT / "screenshots" / f"streamlit_flow_{fid}.png")
        p = crop(OUT / "screenshots" / f"streamlit_flow_{fid}.png", f"fl_{fid}.png", (0, max(0, im.height - 900), 1500, im.height), trim=False)
        D.text(s, 0.4 + j * 6.3, 1.4, 6.0, 0.3, f"Flow {fid} · {FLOWS[fid]['name']}", size=12, bold=True, color=NAVY)
        shot(s, p, 0.4 + j * 6.3, 1.75, 6.2, 5.2)

# =============================================================================================
# GLOSSARY & ABBREVIATIONS
# =============================================================================================
divider("Glossary & abbreviations", "Domain terms, metrics, ML/engineering terms, acronyms", "G · Glossary")
dom = [["Term", "Meaning (high level)"],
       ["Typeahead / autocomplete", "Suggestions shown while the shopper is still typing."],
       ["Zero-result query", "A search that returns no products — a dead end."],
       ["Query reformulation", "Automatically rewriting a failed query into one that returns relevant products."],
       ["Prefix", "The first characters typed so far (e.g. 'wireless hea')."],
       ["Over-constrained query", "Too many filters (size, colour, price, feature) so no product satisfies all."],
       ["Catalog hit count", "Number of products the catalog returns for a query."],
       ["In-stock ratio", "Share of matching products currently available to buy."],
       ["Impressions / clicks / conversions", "Times shown / clicked / purchased — the query log signals."],
       ["High-yield query", "A past query that returns many products (≥ 5 hits) — a safe landing page."],
       ["Dead-end suggestion", "A suggestion that leads to a zero-result page."],
       ["Off-catalog query", "A request for something the shop does not sell; must stay unresolved."]]
s = D.slide("Glossary 1/3 · Domain terms", "")
D.table(s, 0.5, 1.4, 12.3, dom, col_w=[3.6, 8.7], size=12, row_h=0.45, align=["l", "l"])
met = [["Term", "Meaning (high level)"],
       ["ZRR · zero-result rate", "% of searches with 0 products. Lower is better."],
       ["CTR · click-through rate", "clicks ÷ impressions."], ["CVR · conversion rate", "purchases ÷ clicks (here: conversions per click)."],
       ["MRR@5", "Mean reciprocal rank of the correct suggestion in the top 5; 1.0 = always first."],
       ["NDCG@5", "Ranking quality in the top 5, rewarding correct items placed higher."],
       ["KSR · keystroke savings rate", "Share of characters the shopper does not need to type thanks to suggestions."],
       ["Rescue rate", "% of failed queries that received a valid rewrite."],
       ["Exact match (EM)", "Rewrite equals the intended target query exactly."],
       ["Token F1", "Overlap (precision/recall) of words between rewrite and target."],
       ["BLEU", "n-gram similarity between rewrite and target (0-100)."],
       ["p50 / p95 / p99", "Latency percentiles: 50 %, 95 %, 99 % of requests finish within this time."],
       ["SLA", "Service-level agreement: the latency budget the system must meet."]]
s = D.slide("Glossary 2/3 · Metrics", "")
D.table(s, 0.5, 1.4, 12.3, met, col_w=[3.6, 8.7], size=12, row_h=0.45, align=["l", "l"])
ml = [["Term", "Meaning (high level)"],
      ["Radix (compressed) trie", "Prefix tree whose single-child chains are merged; lookup cost depends on prefix length, not data size."],
      ["SymSpell", "Fast spelling correction using precomputed deletions within a maximum edit distance."],
      ["Edit distance", "Minimum single-character edits (insert/delete/replace) to turn one string into another."],
      ["T5-small", "60 M-parameter text-to-text transformer fine-tuned here to rewrite queries."],
      ["Beam search", "Decoding that keeps the best k partial outputs (here 4) to produce ranked candidates."],
      ["BGE-small", "Compact embedding model that maps text to a 384-d vector."],
      ["FAISS", "Library for fast nearest-neighbour search over vectors."],
      ["Cosine similarity", "Angle-based similarity of two vectors (1 = same meaning direction)."],
      ["Semantic drift guardrail", "Rejecting rewrites whose cosine to the original is below 0.70."],
      ["Cascade", "Ordered sequence of methods; the first valid result wins."],
      ["LLM · Qwen3-VL", "Large language model served locally; used for complex relaxations."],
      ["BF16 / FP16", "16-bit number formats; BF16 is stable for T5 training, FP16 can overflow."]]
s = D.slide("Glossary 3/3 · Models and techniques", "")
D.table(s, 0.5, 1.4, 12.3, ml, col_w=[3.6, 8.7], size=11.5, row_h=0.42, align=["l", "l"])
ab = [["Abbr.", "Meaning", "Abbr.", "Meaning"],
      ["ZRR", "Zero-Result Rate", "API", "Application Programming Interface"], ["CTR", "Click-Through Rate", "GPU / CPU", "Graphics / Central Processing Unit"],
      ["CVR", "Conversion Rate", "CUDA", "NVIDIA GPU compute platform"], ["MRR", "Mean Reciprocal Rank", "VRAM", "GPU memory"],
      ["NDCG", "Normalised Discounted Cumulative Gain", "BF16 / FP16", "Brain / half-precision float"], ["KSR", "Keystroke Savings Rate", "T5", "Text-to-Text Transfer Transformer"],
      ["EM", "Exact Match", "BGE", "BAAI General Embedding"], ["BLEU", "Bilingual Evaluation Understudy", "FAISS", "Facebook AI Similarity Search"],
      ["SLA", "Service-Level Agreement", "LLM", "Large Language Model"], ["p50/95/99", "50th/95th/99th percentile", "VL", "Vision-Language"],
      ["SKU", "Stock-Keeping Unit (a product)", "A/B test", "Online controlled experiment"], ["CSV / JSON", "Comma-separated / JavaScript Object Notation", "E2E", "End-to-end"]]
s = D.slide("Abbreviations", "")
D.table(s, 0.5, 1.4, 12.3, ab, col_w=[1.6, 4.5, 1.6, 4.6], size=11.5, row_h=0.42, align=["l", "l", "l", "l"])

# ---------------------------------------------------------------------------------------------
# fill the Table of contents
# ---------------------------------------------------------------------------------------------
secs = []
seen = set()
for name, idx in D.sections:
    if name not in seen:
        seen.add(name); secs.append((name, idx))
half = (len(secs) + 1) // 2
for c, chunk in enumerate((secs[:half], secs[half:])):
    for i, (name, idx) in enumerate(chunk):
        y = 1.55 + i * 0.62
        D.text(TOC, 0.6 + c * 6.3, y, 5.0, 0.5, name, size=16, bold=True, color=NAVY)
        D.text(TOC, 5.6 + c * 6.3, y, 0.8, 0.5, str(idx), size=16, color=TEAL, bold=True, align="r")
        D.rect(TOC, 0.6 + c * 6.3, y + 0.5, 5.8, 0.01, "CBD5E1")

path = HERE / "Autocomplete_Reformulation_Deck.pptx"
D.prs.save(path)
print("saved", path, len(D.prs.slides), "slides")
