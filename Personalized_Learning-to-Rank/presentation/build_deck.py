"""Build Personalized_LTR_Platform_Deck.pptx from outputs/metrics/*.json and outputs/{plots,screenshots}.
Usage: python presentation/build_deck.py"""
from __future__ import annotations

import json
import shutil
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from deck_lib import *  # noqa: E402,F401,F403

MET = ROOT / "outputs" / "metrics"
A = HERE / "assets"
(HERE / "data").mkdir(exist_ok=True)
for f in ("model_comparison.json", "flows.json", "latency_benchmarks.json", "position_ablation.json", "feature_importance.json", "dcn_history.json"):
    shutil.copy(MET / f, HERE / "data" / f)
for f in list((ROOT / "outputs" / "plots").glob("*.png")) + list((ROOT / "outputs" / "screenshots").glob("*.png")):
    shutil.copy(f, A / f.name)
J = lambda n: json.loads((HERE / "data" / n).read_text())  # noqa: E731
mc, fl, lat, abl, fim, dh = (J("model_comparison.json"), J("flows.json"), J("latency_benchmarks.json"), J("position_ablation.json"),
                              J("feature_importance.json"), J("dcn_history.json"))
M = mc["models"]
DS = mc["dataset"]
NAMES = {"popularity": "Popularity", "rrf": "Hybrid (RRF)", "lgbm": "LightGBM", "xgb": "XGBoost", "dcn_v2": "DCN-v2", "ensemble": "Ensemble"}
MK = {"Popularity": "Popularity Baseline", "Hybrid (RRF)": "Hybrid Retrieval (RRF)", "LightGBM": "LightGBM", "XGBoost": "XGBoost",
      "DCN-v2": "DCN-v2", "Ensemble": "Ensemble"}
ORDER = list(NAMES.values())
EX = [(f["id"], e) for f in fl["flows"] for e in f["examples"]]
mean = lambda xs: float(st.mean(xs))  # noqa: E731
pct = lambda v, d=0: f"{100 * v:.{d}f}%"  # noqa: E731

d = Deck("Personalized Learning-to-Rank · Multi-Stage Search Platform")
P = d.prs
pop, ens, dcn, lg = M["Popularity Baseline"], M["Ensemble"], M["DCN-v2"], M["LightGBM"]
mk = list(NAMES)

# ================================================================================ 1 TITLE
s = P.slides.add_slide(d.blank)
d.rect(s, 0, 0, W, H, NAVY)
d.rect(s, 0, 5.2, W, 0.06, TEAL)
d.text(s, 0.8, 1.7, 11.5, 1.6, "Personalized Learning-to-Rank\nMulti-Stage Search Platform", size=44, bold=True, color=WHITE)
d.text(s, 0.8, 3.7, 11.5, 0.9, "Beating popularity bias with a GPU-accelerated 4-stage retrieval and ranking funnel", size=20, color="CBD5E1")
d.text(s, 0.8, 5.5, 11.5, 1.2, ["End-to-end flows · all-model comparison · overall, flow-level and stage-level metrics",
                                  "LightGBM · XGBoost (CUDA) · DCN-v2 (PyTorch CUDA, AMP) · Streamlit control plane · Flask API"], size=14, color="94A3B8")
s.notes_slide.notes_text_frame.text = "Deck covers business problem, architecture, data, every model, metrics at overall / flow / stage level, UI story, appendix and glossary."

# ================================================================================ 2 TOC (filled at end)
toc = d.slide("Table of contents")

# ================================================================================ 3 EXEC SUMMARY
s = d.slide("Executive summary", "Personalization beats popularity - measurably, at every stage of the funnel", "1 · Problem & solution",
            notes="Headline: every personalized ranker roughly triples unbiased NDCG@10 versus the popularity baseline while serving in ~25-40 ms.")
d.text(s, 0.5, 1.5, 6.3, 5.3, [
    ("The problem", {"bold": True, "color": TEAL, "size": 16}),
    ("Global bestsellers dominate search results regardless of the user's price sensitivity, brand taste or live session intent.", {"bullet": True}),
    ("What we built", {"bold": True, "color": TEAL, "size": 16, "space": 2}),
    ("A 4-stage funnel: hybrid retrieval (15,000 → 500) → real-time feature crossing → personalized LTR scoring (500 → 50) → guardrails + MMR diversity (50 → top-10).", {"bullet": True}),
    ("Three GPU-trained rankers (XGBoost, LightGBM, DCN-v2) plus an ensemble, a Flask API and a 6-tab Streamlit control plane.", {"bullet": True}),
    ("How we proved it", {"bold": True, "color": TEAL, "size": 16, "space": 2}),
    ("Synthetic logs with a known hidden relevance function, so every ranker is scored against unbiased ground truth - overall (3.7k test queries), per flow (4 scenarios × 2 real queries) and per funnel stage.", {"bullet": True}),
], size=13, spacing=5)
kp = [(f"{ens['ndcg@10_true'] / pop['ndcg@10_true']:.1f}×", f"NDCG@10 vs popularity\n({ens['ndcg@10_true']:.3f} vs {pop['ndcg@10_true']:.3f}, Ensemble)", TEAL),
      (f"−{100 * (1 - lg['price_alignment_error'] / pop['price_alignment_error']):.0f}%", f"price-alignment error\n({lg['price_alignment_error']:.2f} vs {pop['price_alignment_error']:.2f}, LightGBM)", BLUE),
      (f"{dcn['catalog_coverage'] / pop['catalog_coverage']:.1f}×", f"catalog coverage\n({pct(dcn['catalog_coverage'], 1)} vs {pct(pop['catalog_coverage'], 1)}, DCN-v2)", AMBER),
      (f"{lat['dcn_v2']['total_ms']['mean']:.0f} ms", "mean end-to-end latency\n(DCN-v2, cold retrieval, GPU)", GREEN)]
for i, (v, l, c) in enumerate(kp):
    d.kpi(s, 7.2 + (i % 2) * 2.9, 1.6 + (i // 2) * 1.75, 2.75, 1.55, v, l, c)
d.box(s, 7.2, 5.2, 5.65, 1.4, [("Across the 8 flow examples (mean)", {"bold": True, "size": 12}),
      f"Precision@10  {pct(mean([e['stage4']['baseline_precision@10'] for _, e in EX]))} → {pct(mean([e['stage4']['precision@10'] for _, e in EX]))}   ·   "
      f"price error  {mean([e['stage4']['baseline_price_alignment_error'] for _, e in EX]):.2f} → {mean([e['stage4']['price_alignment_error'] for _, e in EX]):.2f}"],
      fill="E6F4F1", size=12, color=NAVY)

# ================================================================================ 4 PROBLEM
s = d.slide("The business problem: popularity bias", "A few items soak up almost all exposure; relevance to the individual gets lost", "1 · Problem & solution")
d.text(s, 0.5, 1.5, 5.6, 5.3, [
    ("Why it hurts", {"bold": True, "color": TEAL, "size": 16}),
    ("Popular items are shown first, get clicked more, and become even more popular (rich-get-richer loop).", {"bullet": True}),
    ("A budget shopper sees luxury bestsellers; a deal seeker sees full-price items; a shopper who just drifted to a new category keeps seeing the old one.", {"bullet": True}),
    ("Logged clicks are position-biased too: top slots get clicked because they are seen, not because they are better.", {"bullet": True}),
    ("What we measure", {"bold": True, "color": TEAL, "size": 16, "space": 2}),
    (f"Popularity Gini of exposure: {pop['popularity_gini']:.3f} (1.0 = one item takes everything)", {"bullet": True}),
    (f"Catalog coverage of top-10 lists: {pct(pop['catalog_coverage'], 1)} of 15,000 SKUs", {"bullet": True}),
    (f"Price-alignment error: {pop['price_alignment_error']:.2f} (|ln(price / user AOV)|)", {"bullet": True}),
], size=13, spacing=5)
d.image(s, A / "popularity_bias_curve.png", 6.4, 1.45, 6.4, 5.4)

# ================================================================================ 5 SOLUTION FUNNEL
s = d.slide("The solution: a 4-stage retrieval and ranking funnel", "Each stage narrows the pool and adds personalization the previous stage cannot see", "1 · Problem & solution")
stages = [("Stage 1", "Hybrid retrieval", "15,000 → 500", "BM25 (lexical) + dense bi-encoder on GPU, fused by RRF, + session-affinity quota", BLUE),
          ("Stage 2", "Feature store & crossing", "500 × 42 features", "price / AOV, discount affinity, session similarity, debiased popularity, exact matches", TEAL),
          ("Stage 3", "Personalized LTR scoring", "500 → 50", "LightGBM · XGBoost (CUDA) · DCN-v2 (CUDA, AMP) · Ensemble", AMBER),
          ("Stage 4", "Guardrails & diversity", "50 → top-10", "stock filter, margin floor, MMR diversity, per-category cap", GREEN)]
for i, (n, t, c, desc, col) in enumerate(stages):
    x = 0.5 + i * 3.15
    d.rect(s, x, 1.6, 2.9, 0.55, col)
    d.text(s, x, 1.6, 2.9, 0.55, f"{n} · {t}", size=14, bold=True, color=WHITE, align="c", anchor="m")
    d.box(s, x, 2.15, 2.9, 0.75, c, fill=LIGHT, size=20, bold=True, color=col)
    d.box(s, x, 2.9, 2.9, 1.5, desc, fill=WHITE, line="CBD5E1", size=12, radius=0.03)
    if i < 3:
        d.arrow(s, x + 2.92, 2.5, x + 3.13, 2.5, GREY, 2.5)
d.text(s, 0.5, 4.65, 12.3, 0.4, "Why a funnel?", size=16, bold=True, color=TEAL)
d.text(s, 0.5, 5.05, 12.3, 1.9, [
    ("Cheap, recall-oriented retrieval over the whole catalog first; expensive personalized models only on 500 candidates → ~25-40 ms end to end.", {"bullet": True}),
    ("Lexical + semantic fusion (RRF) is robust when either signal alone fails (rare tokens vs paraphrases).", {"bullet": True}),
    ("Personalization lives in Stage 2-3 (user, session, price features); Stage 4 protects the business (stock, margin) and the shopper (diversity).", {"bullet": True}),
], size=13, spacing=4)

# ================================================================================ 6 HIGH-LEVEL E2E DOC FLOW
s = d.slide("High-level end-to-end flow (documentation view)", "From raw simulation to a shopper's click: offline training, artifacts, online serving, UI", "1 · Problem & solution",
            notes="Offline path runs once via scripts/run_e2e_pipeline.py; online path serves via Flask; Streamlit uses the same engine.")
d.text(s, 0.5, 1.4, 6, 0.3, "OFFLINE  (scripts/run_e2e_pipeline.py)", size=11, bold=True, color=TEAL)
off = ["1 Generate\ncatalog, users,\nbiased logs", "2 Encode & index\nBGE embeddings,\nBM25, RRF", "3 Build features\npoint-in-time,\nscaler fit", "4 Train rankers\nXGB · LGBM ·\nDCN-v2", "5 Evaluate\nNDCG, Gini,\nprice error", "6 Export\nplots, metrics,\nflows.json"]
for i, t in enumerate(off):
    x = 0.5 + i * 2.1
    d.box(s, x, 1.75, 1.85, 1.1, t, fill="E6F4F1", size=11, color=NAVY, line=TEAL)
    if i < 5:
        d.arrow(s, x + 1.86, 2.3, x + 2.09, 2.3, TEAL)
d.arrow(s, 6.6, 2.87, 6.6, 3.35, GREY, 2.5)
d.box(s, 1.2, 3.38, 10.9, 0.62, "outputs/  ·  models (xgb_ranker.json, lgbm_ranker.txt, dcn_v2.pt, feature_scaler.joblib, hybrid_index/)  ·  metrics  ·  plots  ·  logs  ·  screenshots",
      fill=NAVY, color=WHITE, size=12)
d.arrow(s, 6.6, 4.02, 6.6, 4.45, GREY, 2.5)
d.text(s, 0.5, 4.4, 6, 0.3, "ONLINE  (Flask API / Streamlit engine)", size=11, bold=True, color=BLUE)
on = ["Request\nquery · user · session\nclicks · model · MMR λ", "Stage 1\nretrieve 500", "Stage 2\n42 features", "Stage 3\nscore → top 50", "Stage 4\nguardrails + MMR", "Response\nitems · latencies ·\nexplanations · baseline"]
for i, t in enumerate(on):
    x = 0.5 + i * 2.1
    d.box(s, x, 4.75, 1.85, 1.1, t, fill="E8F0FE", size=11, color=NAVY, line=BLUE)
    if i < 5:
        d.arrow(s, x + 1.86, 5.3, x + 2.09, 5.3, BLUE)
d.text(s, 0.5, 6.05, 12.3, 0.9, [
    "Streamlit control plane (6 tabs) drives the same engine: live simulator · funnel inspector · benchmarks · feature & position-bias diagnostics · pipeline & API playground · end-to-end flows.",
    "Verification: pytest (22 tests) + scripts/verify_e2e.py (API health/rank, Swagger, headless-browser UI check with screenshots) - 19/19 checks pass."], size=12, spacing=3)

# ================================================================================ 7 DATA
s = d.slide("Data: a simulator with known ground truth", "Realistic popularity bias, price sensitivity, position bias and session drift - all measurable", "2 · Data & pipeline")
d.table(s, 0.5, 1.5, 5.6, [["Entity", "Size / detail"],
                           ["SKUs", f"{DS['n_items']:,} · 12 categories · 40 brands · $10-800"],
                           ["Users", f"{DS['n_users']:,} · 5 personas"],
                           ["Queries / sessions", f"{DS['n_queries']:,} (≤5 prior clicks, {pct(DS['drifted_sessions'])} drift)"],
                           ["Impressions", f"{DS['n_impressions']:,} (50-100 per query)"],
                           ["Click / ATC / purchase", f"{pct(DS['click_rate'], 1)} / {pct(DS['atc_rate'], 1)} / {pct(DS['purchase_rate'], 1)} of impressions"],
                           ["Split", "time-based, grouped by query_id: 70 / 15 / 15"],
                           ["Embeddings", "BAAI/bge-small-en-v1.5 · 384-d · FP16 on CUDA"]], col_w=[1.6, 3.6], size=11, row_h=0.4, align=["l", "l"])
d.text(s, 6.5, 1.45, 6.3, 5.4, [
    ("How the logs are generated", {"bold": True, "color": TEAL, "size": 15}),
    ("Personas: budget hunter, luxury buyer, brand loyalist, deal seeker, category specialist - each with AOV, price sensitivity, discount / brand / category affinity.", {"bullet": True}),
    ("A popularity-heavy 'production ranker' orders the page → position correlates with popularity.", {"bullet": True}),
    ("P(click) = P(examine | position) × P(relevant | user, query, session, price).", {"bullet": True, "bold": True}),
    ("Graded labels: 0 impression · 1 click · 2 add-to-cart · 3 purchase.", {"bullet": True}),
    ("Hidden relevance (noise-free) is kept as an oracle → unbiased 'true' NDCG and per-item judging at any stage.", {"bullet": True}),
    ("Session drift: 30% of sessions browse category A then search category B.", {"bullet": True}),
    ("No query leaks across train / val / test (asserted in code and tests).", {"bullet": True}),
], size=12.5, spacing=5)

# ================================================================================ 8 STAGE 1
s = d.slide("Stage 1 - hybrid candidate retrieval (15,000 → 500)", "Lexical + semantic + personal: recall first, precision later", "3 · Stages & models")
for i, (t, desc, col) in enumerate([("BM25 (sparse)", "exact tokens, brand names, attributes (rank_bm25)", BLUE), ("Dense bi-encoder", "BGE embeddings, GPU cosine via PyTorch matmul (FP16)", TEAL),
                                    ("RRF fusion", "score = 1/(60+rank_bm25) + 1/(60+rank_dense)", AMBER), ("Session quota", "+50 items nearest the mean of the last-5 clicked embeddings", GREEN)]):
    x = 0.5 + i * 3.15
    d.box(s, x, 1.5, 2.9, 1.35, [(t, {"bold": True, "size": 15, "color": col}), (desc, {"size": 11.5})], fill=WHITE, line=col)
hy = M["Hybrid Retrieval (RRF)"]
d.table(s, 0.5, 3.15, 6.4, [["Retrieval-only ordering (test, unbiased)", "Popularity", "Hybrid (RRF)"],
                            ["NDCG@10 (true relevance)", f"{pop['ndcg@10_true']:.3f}", f"{hy['ndcg@10_true']:.3f}"],
                            ["Catalog coverage", pct(pop["catalog_coverage"], 1), pct(hy["catalog_coverage"], 1)],
                            ["Popularity Gini", f"{pop['popularity_gini']:.3f}", f"{hy['popularity_gini']:.3f}"],
                            ["Price-alignment error", f"{pop['price_alignment_error']:.2f}", f"{hy['price_alignment_error']:.2f}"]],
        col_w=[3, 1.5, 1.5], size=11.5, row_h=0.42)
s1 = [e["stage1"] for _, e in EX]
d.text(s, 7.2, 3.1, 5.6, 3.8, [
    ("Flow-level view (8 examples)", {"bold": True, "color": TEAL, "size": 15}),
    (f"Truly relevant items in the 500-pool: {pct(mean([x['precision_relevant'] for x in s1]))} vs {pct(mean([x['catalog_share_relevant'] for x in s1]), 1)} catalog base rate - a {mean([x['precision_relevant'] / x['catalog_share_relevant'] for x in s1]):.0f}× density lift.", {"bullet": True}),
    (f"Items in the user's intent category: {pct(mean([x['intent_category_precision'] for x in s1]))}.", {"bullet": True}),
    (f"Warm latency ≈ 3 ms; cold (query encode + BM25 over 15k) ≈ {lat['popularity']['stage1_retrieval_ms']['mean']:.0f} ms.", {"bullet": True}),
    ("Retrieval is personalization-blind except the session quota - price fit and taste are Stage 2-3's job.", {"bullet": True}),
], size=12.5, spacing=5)

# ================================================================================ 9 STAGE 2
s = d.slide("Stage 2 - real-time feature store and interaction crossing", "42 features per query-item pair; one code path for training and serving (no train/serve skew)", "3 · Stages & models")
d.table(s, 0.5, 1.5, 6.6, [["Group", "Examples"],
                           ["Query-item / retrieval", "bm25, dense, rrf, ranks, category / brand / attribute exact match, price-under-cap"],
                           ["Price × user", "price/AOV, |ln price/AOV|, discount × affinity, price-sensitivity × gap"],
                           ["User profile", "AOV, discount affinity, brand loyalty, category affinity, segment one-hots"],
                           ["Session", "cosine(item, mean of last-5 clicks), session length, category / brand fraction, price ratio"],
                           ["Item / popularity", "popularity score, raw CTR, position-debiased CTR (IPS), impressions, margin, stock"],
                           ["Point-in-time history", "user × category CTR over strictly earlier queries; train rows use leave-one-out item stats"]],
        col_w=[1.7, 4.9], size=10.5, row_h=0.62, align=["l", "l"])
imp = fim["shap_mean_abs"]
top = [k for k, _ in sorted(imp["LightGBM"].items(), key=lambda kv: -(kv[1] + imp["XGBoost"][kv[0]]))[:9]][::-1]
d.chart(s, 7.3, 1.4, 5.6, 5.5, top, {"XGBoost": [imp["XGBoost"][k] for k in top], "LightGBM": [imp["LightGBM"][k] for k in top]},
        colors={"XGBoost": MODEL_COLORS["XGBoost"], "LightGBM": MODEL_COLORS["LightGBM"]}, kind="bar", number_format="0.00",
        title="Top features (mean |SHAP|, normalised)", font=10)

# ================================================================================ 10 STAGE 3 MODELS
s = d.slide("Stage 3 - the rankers", "Three GPU-trained model families plus an ensemble; all use graded labels and a position-bias treatment", "3 · Stages & models")
d.table(s, 0.5, 1.5, 12.3, [["Model", "Objective / loss", "Device", "Key settings", "Test NDCG@10 (true)", "Role"],
        ["XGBoost Ranker", "rank:ndcg (LambdaMART-style)", "CUDA · hist", "depth 7, lr 0.06, 8 pairs/sample, early stop 40", f"{M['XGBoost']['ndcg@10_true']:.3f}", "fast GPU trees"],
        ["LightGBM Ranker", "lambdarank", f"{mc['lightgbm_device'].upper()} (GPU→CPU auto-fallback)", "63 leaves, lr 0.06, bagging 0.8, early stop 40", f"{M['LightGBM']['ndcg@10_true']:.3f}", "strong tabular baseline"],
        ["DCN-v2 (list-wise)", "LambdaLoss (also ListNet, ApproxNDCG)", "CUDA · AMP fp16", "3 cross layers, deep 256-128-64, text-emb towers", f"{M['DCN-v2']['ndcg@10_true']:.3f}", "best single model"],
        ["DCN-v2 (point-wise)", "BCEWithLogits on clicks", "CUDA · AMP fp16", "same net, point-wise objective", f"{M['DCN-v2 (point-wise BCE)']['ndcg@10_true']:.3f}", "objective ablation"],
        ["Ensemble", "mean of per-query rank-normalised scores", "-", "LightGBM + XGBoost + DCN-v2", f"{M['Ensemble']['ndcg@10_true']:.3f}", "best overall NDCG"]],
        col_w=[1.8, 2.7, 2.1, 3.1, 1.3, 1.5], size=10.5, row_h=0.7, align=["l", "l", "l", "l", "c", "l"],
        highlight={(5, 4): "CDEFE0", (3, 4): "FDEBC8"})
d.text(s, 0.5, 6.0, 12.3, 0.95, [
    ("Position-bias mitigation: display_position is logged and fed as a feature at training time, and clamped to 1 at inference (see ablation slide).", {"bullet": True}),
    ("Training labels are position-biased clicks; evaluation additionally uses the oracle's unbiased relevance grade.", {"bullet": True})], size=12, spacing=3)

# ================================================================================ 11 DCN ARCH
s = d.slide("DCN-v2 architecture (PyTorch CUDA, mixed precision)", "Explicit feature crossing + deep tower over tabular features and text-embedding towers", "3 · Stages & models")
ins = [("42 scaled tabular\ncross-features", BLUE), ("query embedding\n384 → 32", TEAL), ("session mean emb.\n384 → 32", TEAL), ("item embedding\n384 → 32 (+ q⊙i)", TEAL), ("user id 16 · category 8\nposition 8 (train)", AMBER)]
for i, (t, c) in enumerate(ins):
    d.box(s, 0.5, 1.5 + i * 0.95, 2.6, 0.8, t, fill=WHITE, line=c, size=11, color=NAVY)
    d.arrow(s, 3.12, 1.9 + i * 0.95, 3.7, 3.55, GREY, 1.25)
d.box(s, 3.72, 3.1, 1.4, 0.9, "concat\nx0 (≈170-d)", fill=NAVY, color=WHITE, size=12)
d.box(s, 5.6, 2.05, 2.5, 1.0, "Cross network ×3\nx_{l+1} = x0 ⊙ (W x_l + b) + x_l", fill="E8F0FE", line=BLUE, size=11)
d.box(s, 5.6, 4.05, 2.5, 1.0, "Deep tower\n256 → 128 → 64 (ReLU, dropout 0.1)", fill="E6F4F1", line=TEAL, size=11)
d.arrow(s, 5.15, 3.4, 5.58, 2.6, GREY)
d.arrow(s, 5.15, 3.7, 5.58, 4.5, GREY)
d.box(s, 8.5, 3.1, 1.4, 0.9, "concat →\nlinear → score", fill=NAVY, color=WHITE, size=12)
d.arrow(s, 8.12, 2.6, 8.5, 3.4, GREY)
d.arrow(s, 8.12, 4.5, 8.5, 3.7, GREY)
d.text(s, 10.2, 1.45, 2.7, 5.4, [("Training", {"bold": True, "color": TEAL, "size": 14}),
       ("AdamW + one-cycle LR, grad-clip 5", {"bullet": True}), ("AMP fp16 + GradScaler", {"bullet": True}),
       ("128 queries / batch, padded lists", {"bullet": True}), ("Best-val-NDCG@10 checkpoint", {"bullet": True}),
       ("Losses", {"bold": True, "color": TEAL, "size": 14, "space": 2}), ("BCE (point-wise)", {"bullet": True}), ("ListNet (list-wise)", {"bullet": True}),
       ("ApproxNDCG (list-wise)", {"bullet": True}), ("LambdaLoss (default)", {"bullet": True}),
       ("Inference", {"bold": True, "color": TEAL, "size": 14, "space": 2}), ("position embedding clamped to 1", {"bullet": True})], size=11.5, spacing=2)
d.text(s, 0.5, 6.35, 9.4, 0.6, "Everything lives in GPU memory: padded [queries × 100 × 42] tensors and frozen FP16 item embeddings, so an epoch over ~17.5k training queries takes only a few seconds.", size=12, italic=True)

# ================================================================================ 12 DCN TRAINING
s = d.slide("DCN-v2 training: list-wise vs point-wise", "List-wise LambdaLoss converges higher and ranks better than BCE", "3 · Stages & models")
d.image(s, A / "dcn_training_curves.png", 0.5, 1.4, 8.4, 5.5)
hl, hb = dh["dcn_v2"], dh["dcn_v2_bce"]
bce = M["DCN-v2 (point-wise BCE)"]
d.table(s, 9.15, 1.6, 3.7, [["", "LambdaLoss", "BCE"],
                            ["Epochs", str(len(hl)), str(len(hb))],
                            ["Best val NDCG@10 (logged)", f"{max(r['val_ndcg@10'] for r in hl):.3f}", f"{max(r['val_ndcg@10'] for r in hb):.3f}"],
                            ["Test NDCG@10 (true)", f"{dcn['ndcg@10_true']:.3f}", f"{bce['ndcg@10_true']:.3f}"],
                            ["Test price-align err", f"{dcn['price_alignment_error']:.2f}", f"{bce['price_alignment_error']:.2f}"],
                            ["Coverage", pct(dcn["catalog_coverage"], 1), pct(bce["catalog_coverage"], 1)]],
        col_w=[1.8, 1, 1], size=10.5, row_h=0.5)
d.text(s, 9.15, 4.8, 3.7, 2.0, [(f"List-wise optimises the order directly (ΔNDCG-weighted pairs); BCE treats every impression independently and concentrates on popular items (Gini {bce['popularity_gini']:.2f} vs {dcn['popularity_gini']:.2f}).", {"size": 11.5})])

# ================================================================================ 13 STAGE 4
s = d.slide("Stage 4 - business guardrails and diversity re-ranking (50 → top-10)", "Protect revenue and the shopper experience after the model has spoken", "3 · Stages & models")
d.table(s, 0.5, 1.5, 6.4, [["Control", "Rule"], ["Inventory filter", "drop stock_qty < 1"], ["Margin floor", "drop margin < 8% (relaxed if it would starve the page)"],
                           ["MMR diversity", "score = (1−λ)·relevance − λ·max cosine to already selected"], ["Category cap", "≤ 4 per category when λ > 0 (lifted if it blocks the page)"],
                           ["λ (diversity_lambda)", "0 = pure relevance … 1 = max diversity; UI slider, API field"]],
        col_w=[1.7, 4.7], size=11.5, row_h=0.55, align=["l", "l"])
g = [e["stage4"] for _, e in EX]
d.text(s, 7.2, 1.45, 5.6, 5.3, [
    ("Behaviour on the 8 flow examples (λ = 0.3)", {"bold": True, "color": TEAL, "size": 15}),
    (f"Dropped per query: {mean([x['out_of_stock'] for x in g]):.1f} out-of-stock, {mean([x['below_margin_floor'] for x in g]):.1f} below margin floor.", {"bullet": True}),
    (f"Mean margin of final list: {pct(mean([x['mean_margin'] for x in g]), 1)}.", {"bullet": True}),
    (f"Mean true relevance @10: {mean([x['mean_true_rel@10'] for x in g]):.2f} vs {mean([x['baseline_mean_true_rel@10'] for x in g]):.2f} for popularity - guardrails keep relevance high.", {"bullet": True}),
    (f"Precision@10 {pct(mean([x['baseline_precision@10'] for x in g]))} → {pct(mean([x['precision@10'] for x in g]))}.", {"bullet": True}),
    (f"Stage 4 latency ≈ {mean([x['latency_ms'] for x in g]):.0f} ms (50 candidates, numpy MMR).", {"bullet": True}),
    ("Single-category queries (e.g. 'camera') legitimately return one category; diversity then acts across brands and price tiers.", {"bullet": True}),
], size=12.5, spacing=5)

# ================================================================================ 14 SERVING
s = d.slide("Serving: Flask REST API and latency", "Swagger at /apidocs · CORS · X-Inference-Time-Ms header on every response", "3 · Stages & models")
d.table(s, 0.5, 1.5, 6.3, [["Endpoint", "Purpose"], ["GET /health", "GPU, loaded models, index size, memory"], ["POST /api/v1/retrieve", "Stage 1 only: BM25 / dense / RRF scores"],
                           ["POST /api/v1/rank", "Full funnel + stage latencies + explanations + baseline"], ["POST /api/v1/compare", "Popularity vs LightGBM vs XGBoost vs DCN-v2"],
                           ["GET /api/v1/metrics", "Offline metrics and plot paths"]], col_w=[2.3, 4], size=11, row_h=0.5, align=["l", "l"])
cats = ["Popularity", "LightGBM", "XGBoost", "DCN-v2", "Ensemble"]
keys = {"Popularity": "popularity", "LightGBM": "lgbm", "XGBoost": "xgb", "DCN-v2": "dcn_v2", "Ensemble": "ensemble"}
stg = [("stage1_retrieval_ms", "Stage 1", BLUE), ("stage2_features_ms", "Stage 2", TEAL), ("stage3_ltr_ms", "Stage 3", AMBER), ("stage4_rerank_ms", "Stage 4", GREEN)]
d.chart(s, 7.0, 1.4, 5.9, 4.3, cats, {n: [lat[keys[c]][k]["mean"] for c in cats] for k, n, _ in stg}, colors={n: c for _, n, c in stg}, kind="col", stacked=True,
        number_format="0.0", title="Mean latency per request (ms), cold retrieval", font=10, labels=False)
d.text(s, 0.5, 4.8, 6.3, 2.1, [("Reading the numbers", {"bold": True, "color": TEAL, "size": 14}),
       ("Every request is cold (query encode + BM25 over 15k docs), so Stage 1 dominates; warm cached queries need only ~3 ms.", {"bullet": True}),
       (f"Total mean: DCN-v2 {lat['dcn_v2']['total_ms']['mean']:.0f} ms, LightGBM {lat['lgbm']['total_ms']['mean']:.0f} ms, XGBoost {lat['xgb']['total_ms']['mean']:.0f} ms, Ensemble {lat['ensemble']['total_ms']['mean']:.0f} ms.", {"bullet": True}),
       ("p95 stays within ~1.3× the mean (see appendix A5).", {"bullet": True})], size=12, spacing=4)
d.text(s, 7.0, 5.8, 5.9, 1.1, f"n = {lat['_meta']['n_queries']} test queries · GPU {lat['_meta']['gpu'].get('name', '')} · retrieve_k = {lat['_meta']['retrieve_k']}", size=11, italic=True, color=GREY)

# ================================================================================ 15 OVERALL METRICS TABLE
s = d.slide("Overall metrics - all models, all 3.7k held-out test queries", "'true' = unbiased hidden-relevance grades · 'logged' = position-biased clicks", "4 · Metrics: overall → flow → stage",
            notes="Best value per column is highlighted green. Gini and price error: lower is better.")
cols = [("ndcg@5_true", "NDCG@5\n(true)", 1), ("ndcg@10_true", "NDCG@10\n(true)", 1), ("ndcg@20_true", "NDCG@20\n(true)", 1), ("ndcg@10", "NDCG@10\n(logged)", 1), ("mrr", "MRR\n(logged)", 1),
        ("map", "MAP\n(logged)", 1), ("catalog_coverage", "Catalog\ncoverage", 1), ("popularity_gini", "Popularity\nGini ↓", -1), ("price_alignment_error", "Price-align\nerror ↓", -1)]
rowsn = list(MK.values()) + ["DCN-v2 (point-wise BCE)"]
tbl = [["Model"] + [c[1] for c in cols]]
hi = {}
for r, n in enumerate(rowsn, 1):
    tbl.append([n] + [f"{M[n][c[0]]:.3f}" for c in cols])
for ci, (k, _, sgn) in enumerate(cols, 1):
    vals = [M[n][k] for n in rowsn]
    bi = (vals.index(max(vals)) if sgn > 0 else vals.index(min(vals))) + 1
    hi[(bi, ci)] = "CDEFE0"
d.table(s, 0.5, 1.5, 12.3, tbl, col_w=[2.6] + [1.1] * 9, size=11, row_h=0.5, highlight=hi)
d.text(s, 0.5, 6.05, 12.3, 0.95, [
    ("Every learned ranker lifts true NDCG@10 from 0.256 to 0.67-0.79; Ensemble leads NDCG@5/10, DCN-v2 leads NDCG@20 and the logged-label metrics.", {"bullet": True}),
    ("Hybrid retrieval has the lowest Gini and highest coverage (it ignores popularity) - but poor price alignment: relevance without personalization.", {"bullet": True})], size=12, spacing=3)

# ================================================================================ 16 NDCG CHART
s = d.slide("Ranking quality: NDCG@5 / 10 / 20 across models", "Same story on unbiased relevance and on logged clicks (popularity looks deceptively good on logged labels)", "4 · Metrics: overall → flow → stage")
d.image(s, A / "ndcg_comparison.png", 0.5, 1.45, 8.6, 5.45)
d.text(s, 9.3, 1.5, 3.6, 5.4, [("Takeaways", {"bold": True, "color": TEAL, "size": 15}),
       (f"DCN-v2 beats both GBDTs on NDCG@10 ({dcn['ndcg@10_true']:.3f} vs {lg['ndcg@10_true']:.3f} / {M['XGBoost']['ndcg@10_true']:.3f}); the Ensemble adds a further +{ens['ndcg@10_true'] - dcn['ndcg@10_true']:.3f}.", {"bullet": True}),
       ("XGBoost trails LightGBM here - rank:ndcg pair sampling is noisier on graded click labels.", {"bullet": True}),
       (f"On logged labels the popularity baseline ({pop['ndcg@10']:.3f}) beats plain hybrid retrieval ({hy['ndcg@10']:.3f}) because the production log itself was popularity-ordered - why we also evaluate on the oracle.", {"bullet": True})], size=12, spacing=5)

# ================================================================================ 17 BIAS + PRICE
s = d.slide("Debiasing and price alignment", "Exposure becomes broader and prices move toward each persona's AOV", "4 · Metrics: overall → flow → stage")
d.image(s, A / "price_alignment_distribution.png", 0.5, 1.4, 12.3, 3.5)
d.table(s, 0.5, 5.0, 8.2, [["", "Popularity", "Hybrid", "LightGBM", "XGBoost", "DCN-v2", "Ensemble"],
                           ["Popularity Gini ↓"] + [f"{M[MK[n]]['popularity_gini']:.3f}" for n in ORDER],
                           ["Catalog coverage ↑"] + [pct(M[MK[n]]["catalog_coverage"], 1) for n in ORDER],
                           ["Price-align error ↓"] + [f"{M[MK[n]]['price_alignment_error']:.2f}" for n in ORDER]], col_w=[1.8] + [1] * 6, size=11, row_h=0.45)
d.text(s, 9.0, 4.95, 3.9, 2.0, [("Honest reading: personalized models cut Gini from 0.99 to 0.86-0.91 but stay above plain hybrid (0.60) - candidate pools are popularity-skewed and popularity is a genuine (weak) signal. Price error falls ~36-41%.", {"size": 11.5})])

# ================================================================================ 18 POSITION ABLATION
s = d.slide("Position-bias ablation", "Does feeding display_position at training and clamping it at inference help?", "4 · Metrics: overall → flow → stage")
rowsA = [["Variant", "NDCG@10 (true)", "NDCG@10 (logged)", "Popularity Gini"]]
for k, v in abl.items():
    rowsA.append([k, f"{v['ndcg@10_true']:.3f}", f"{v['ndcg@10']:.3f}", f"{v['popularity_gini']:.3f}"])
d.table(s, 0.5, 1.5, 8.2, rowsA, col_w=[4.6, 1.2, 1.3, 1.2], size=11, row_h=0.55, align=["l", "c", "c", "c"],
        highlight={(2, 1): "CDEFE0", (4, 1): "FDEBC8"})
ax = list(abl.values())
d.text(s, 9.0, 1.45, 3.9, 5.4, [("What we learned", {"bold": True, "color": TEAL, "size": 15}),
       (f"XGBoost: position handling helps (+{ax[1]['ndcg@10_true'] - ax[0]['ndcg@10_true']:.3f} true NDCG@10 vs no handling); real positions at inference hurt ({ax[2]['ndcg@10_true'] - ax[1]['ndcg@10_true']:+.3f}) - they leak the biased display order.", {"bullet": True}),
       (f"DCN-v2: no handling is slightly better ({ax[3]['ndcg@10_true']:.3f} vs {ax[4]['ndcg@10_true']:.3f}) on this synthetic log - the correction is not a free win.", {"bullet": True}),
       ("We keep clamp-to-1 as the default because it is principled (serving has no display position) and report the ablation openly.", {"bullet": True})], size=12, spacing=5)

# ================================================================================ 19 FEATURE IMPORTANCE
s = d.slide("What drives the rankings: feature importance", "SHAP-style contributions from the GBDT rankers (top-20, normalised)", "4 · Metrics: overall → flow → stage")
d.image(s, A / "feature_importance.png", 0.5, 1.4, 8.5, 5.5)
d.text(s, 9.2, 1.5, 3.7, 5.4, [("Insights", {"bold": True, "color": TEAL, "size": 15}),
       ("cat_match (query category = item category) and display_position dominate - labels are clicks, so position matters in training.", {"bullet": True}),
       ("Personalization features follow: price_sens_x_gap, abs_log_price_to_aov, session_sim, session_cat_frac, user_cat_affinity.", {"bullet": True}),
       ("Debiased CTR outranks raw CTR in LightGBM - the IPS correction carries signal.", {"bullet": True})], size=12, spacing=5)

# ================================================================================ FLOWS OVERVIEW
cardinfo = {"A": ("Budget hunter", "Popular items are too expensive; pull prices toward AOV", BLUE), "B": ("Luxury buyer", "Cheap bestsellers are wrong; surface premium items", TEAL),
            "C": ("Intent drift", "Browsed one category, searched another; query beats stale session", AMBER), "D": ("Deal seeker", "Discounts rise for high discount-affinity users, within guardrails", GREEN)}
s = d.slide("Scenario flows: 4 stories × 2 real test queries", "Each example replays a held-out query through the live funnel (DCN-v2, MMR 0.3, top-10)", "5 · End-to-end flows",
            notes="Relevance at each stage is judged by the noise-free hidden relevance for ANY catalog item; relevant means P(rel) >= 0.30.")
for i, f in enumerate(fl["flows"]):
    t, desc, col = cardinfo[f["id"]]
    x = 0.5 + i * 3.15
    d.rect(s, x, 1.55, 2.9, 0.55, col)
    d.text(s, x, 1.55, 2.9, 0.55, f"Flow {f['id']} · {t}", size=14, bold=True, color=WHITE, align="c", anchor="m")
    d.box(s, x, 2.1, 2.9, 0.9, desc, fill=WHITE, line="CBD5E1", size=11.5, radius=0.03)
    ex = [f"{f['id']}{j + 1}: {e['query']} · user {e['user']['user_id']} · {e['user']['segment'].replace('_', ' ')} · AOV ${e['user']['aov']:.0f}" + (f" · {len(e['session_clicks'])} clicks" if e["session_clicks"] else "") for j, e in enumerate(f["examples"])]
    d.box(s, x, 3.0, 2.9, 1.5, [(t_, {"size": 10.5, "align": "l"}) for t_ in ex], fill=LIGHT, size=10.5, align="l", anchor="m")
d.text(s, 0.5, 4.75, 12.3, 0.4, "What is measured at each stage (per example)", size=16, bold=True, color=TEAL)
d.table(s, 0.5, 5.2, 12.3, [["Stage 1 · Retrieval", "Stage 2 · Features", "Stage 3 · LTR scoring", "Stage 4 · Guardrails + MMR"],
                            ["relevant share of the 500-pool vs catalog base rate · intent-category precision",
                             "mean price/AOV · share within 0.7-1.4× AOV · mean session similarity",
                             "NDCG@10 of every model on logged impressions · precision@50 vs popularity ordering",
                             "precision@10 · mean true relevance · price-alignment error · dropped items · latency"]],
        col_w=[1, 1, 1, 1], size=11, row_h=0.8, align=["l", "l", "l", "l"], zebra=False)


# ================================================================================ FLOW SLIDES
def fmt_ex(e):
    a, b, c, g_ = e["stage1"], e["stage2"], e["stage3"], e["stage4"]
    n = c["ndcg_by_model"]
    return [pct(a["precision_relevant"]) + f" (base {pct(a['catalog_share_relevant'], 1)})", pct(a["intent_category_precision"]),
            f"{b['mean_price_to_aov']:.2f}", pct(b["share_within_0.7_1.4_aov"]), f"{b['mean_session_similarity']:.2f}",
            f"{n['popularity']['ndcg@10_true']:.2f} → {n['dcn_v2']['ndcg@10_true']:.2f}", f"{pct(c['baseline_precision@50'])} → {pct(c['precision@50'])}",
            f"{pct(g_['baseline_precision@10'])} → {pct(g_['precision@10'])}", f"{g_['mean_true_rel@10']:.2f} (pop {g_['baseline_mean_true_rel@10']:.2f})",
            f"{g_['baseline_price_alignment_error']:.2f} → {g_['price_alignment_error']:.2f}", f"{g_['out_of_stock']} / {g_['below_margin_floor']}", f"{e['total_latency_ms']:.0f} ms"]


LABELS = ["S1 relevant in pool", "S1 intent-category share", "S2 mean price / AOV", "S2 within 0.7-1.4× AOV", "S2 mean session sim.", "S3 NDCG@10 pop → DCN-v2", "S3 precision@50 pop → DCN-v2",
          "S4 precision@10 pop → final", "S4 mean true relevance@10", "S4 price-align err pop → final", "S4 dropped (stock / margin)", "Total latency"]


def insight(f):
    e1, e2 = f["examples"]
    x1, x2 = e1["stage4"], e2["stage4"]
    base = {"A": "Budget hunters: popularity serves items far above the budget", "B": "Luxury buyers: popularity serves cheap bestsellers",
            "C": "Drift: stale clicks from another category are overridden by category-match and query features",
            "D": "Deal seekers: discount affinity × discount lifts discounted, relevant items"}[f["id"]]
    return (f"{base}. Precision@10 {pct(x1['baseline_precision@10'])} → {pct(x1['precision@10'])} ({f['id']}1) and {pct(x2['baseline_precision@10'])} → {pct(x2['precision@10'])} ({f['id']}2); "
            f"price error {x1['baseline_price_alignment_error']:.2f} → {x1['price_alignment_error']:.2f} and {x2['baseline_price_alignment_error']:.2f} → {x2['price_alignment_error']:.2f}.")


for f in fl["flows"]:
    t, desc, col = cardinfo[f["id"]]
    s = d.slide(f"Flow {f['id']} · {t}", None, None)
    d.image(s, A / f"tab6_flow{f['id']}.png", 0.4, 1.0, 6.5, 4.77)
    e1, e2 = f["examples"]
    d.text(s, 0.4, 5.8, 6.5, 1.2, [(f"{f['id']}1 “{e1['query']}” · user {e1['user']['user_id']} ({e1['user']['segment'].replace('_', ' ')}, AOV ${e1['user']['aov']:.0f}) · {len(e1['session_clicks'])} session clicks", {"size": 10.5}),
                                   (f"{f['id']}2 “{e2['query']}” · user {e2['user']['user_id']} ({e2['user']['segment'].replace('_', ' ')}, AOV ${e2['user']['aov']:.0f}) · {len(e2['session_clicks'])} session clicks", {"size": 10.5}),
                                   ("Screenshot: Streamlit Tab 6 for this flow (example 1 shown).", {"size": 9.5, "italic": True, "color": GREY})], spacing=2)
    v1, v2 = fmt_ex(e1), fmt_ex(e2)
    d.table(s, 7.1, 1.0, 5.85, [["Metric", f"{f['id']}1", f"{f['id']}2"]] + [[LABELS[i], v1[i], v2[i]] for i in range(12)], col_w=[2.3, 1.8, 1.8], size=9.5, row_h=0.355, align=["l", "c", "c"])
    d.box(s, 7.1, 5.8, 5.85, 1.1, insight(f), fill="E6F4F1", color=NAVY, size=10.5, align="l")

# ================================================================================ FLOW-LEVEL MODEL COMPARISON
s = d.slide("Model comparison across flows", "NDCG@10 against hidden relevance on the logged impressions of each flow's queries (mean of 2 examples)", "6 · Models × flows × stages",
            notes="Each cell is the mean of the two examples in that flow; Overall is the mean of all 8.")
flowvals = {n: [] for n in ORDER}
for f in fl["flows"]:
    for k in mk:
        flowvals[NAMES[k]].append(mean([e["stage3"]["ndcg_by_model"][k]["ndcg@10_true"] for e in f["examples"]]))
for k in mk:
    flowvals[NAMES[k]].append(mean([e["stage3"]["ndcg_by_model"][k]["ndcg@10_true"] for _, e in EX]))
cat5 = [f"A · {cardinfo['A'][0]}", f"B · {cardinfo['B'][0]}", f"C · {cardinfo['C'][0]}", f"D · {cardinfo['D'][0]}", "Overall (8 ex.)"]
d.chart(s, 0.5, 1.4, 12.3, 3.5, cat5, flowvals, colors=MODEL_COLORS, kind="col", number_format="0.00", font=10, vmax=1.0)
tb = [["NDCG@10 (true)", "Flow A", "Flow B", "Flow C", "Flow D", "Overall", "Δ vs Popularity"]]
for n in ORDER:
    tb.append([n] + [f"{v:.2f}" for v in flowvals[n]] + [f"{flowvals[n][-1] - flowvals['Popularity'][-1]:+.2f}"])
hi = {}
for ci in range(1, 6):
    col_ = [flowvals[n][ci - 1] for n in ORDER]
    hi[(col_.index(max(col_)) + 1, ci)] = "CDEFE0"
d.table(s, 0.5, 5.0, 12.3, tb, col_w=[2.2, 1, 1, 1, 1, 1.2, 1.6], size=10.5, row_h=0.27, highlight=hi)

# ================================================================================ STAGE-LEVEL SUMMARY
s = d.slide("Stage-level metrics across flows", "Where each stage adds value - means over the two examples of each flow", "6 · Models × flows × stages")


def fm(f, g_):
    return mean([g_(e) for e in f["examples"]])


hdr = ["Stage · metric"] + [f"Flow {f['id']}" for f in fl["flows"]] + ["All 8"]
f2 = lambda v: f"{v:.2f}"  # noqa: E731
spec = [("S1 relevant share of pool", lambda e: e["stage1"]["precision_relevant"], pct), ("S1 catalog base rate", lambda e: e["stage1"]["catalog_share_relevant"], lambda v: pct(v, 1)),
        ("S2 mean price / AOV (pool)", lambda e: e["stage2"]["mean_price_to_aov"], f2), ("S2 within 0.7-1.4× AOV", lambda e: e["stage2"]["share_within_0.7_1.4_aov"], pct),
        ("S3 precision@50 - popularity", lambda e: e["stage3"]["baseline_precision@50"], pct), ("S3 precision@50 - DCN-v2", lambda e: e["stage3"]["precision@50"], pct),
        ("S3 NDCG@10 - DCN-v2", lambda e: e["stage3"]["ndcg_by_model"]["dcn_v2"]["ndcg@10_true"], f2),
        ("S4 precision@10 - popularity", lambda e: e["stage4"]["baseline_precision@10"], pct), ("S4 precision@10 - final", lambda e: e["stage4"]["precision@10"], pct),
        ("S4 price-align err - popularity", lambda e: e["stage4"]["baseline_price_alignment_error"], f2), ("S4 price-align err - final", lambda e: e["stage4"]["price_alignment_error"], f2),
        ("Latency stage 1 / 2 / 3 / 4 (ms)", None, None)]
tb = [hdr]
for lab, g_, fmtf in spec:
    if g_ is None:
        tb.append([lab] + [" / ".join(f"{fm(f, lambda e, k=k: e[k]['latency_ms']):.0f}" for k in ("stage1", "stage2", "stage3", "stage4")) for f in fl["flows"]] +
                  [" / ".join(f"{mean([e[k]['latency_ms'] for _, e in EX]):.0f}" for k in ("stage1", "stage2", "stage3", "stage4"))])
    else:
        tb.append([lab] + [fmtf(fm(f, g_)) for f in fl["flows"]] + [fmtf(mean([g_(e) for _, e in EX]))])
d.table(s, 0.5, 1.45, 12.3, tb, col_w=[3.3, 1.7, 1.7, 1.7, 1.7, 1.7], size=10.5, row_h=0.37, highlight={(r, c): "E6F4F1" for r in (6, 7, 9, 11) for c in range(1, 7)})
d.text(s, 0.5, 6.6, 12.3, 0.4, "Stage 1 raises relevance density ~10×; Stage 3 is where precision jumps; Stage 4 preserves it while repairing price alignment. Shaded rows = personalized results.", size=12, italic=True)

# ================================================================================ FUNNEL VALUE CHART
s = d.slide("Relevance density through the funnel", "Share of truly relevant items at each stage: personalized path vs popularity path (mean of 8 examples)", "6 · Models × flows × stages")
steps = ["Catalog (15,000)", "Stage 1 pool (500)", "Top-50 (Stage 3)", "Top-10 (Stage 4)"]
base = mean([e["stage1"]["catalog_share_relevant"] for _, e in EX])
pool = mean([e["stage1"]["precision_relevant"] for _, e in EX])
d.chart(s, 0.5, 1.45, 8.0, 5.4, steps, {"Personalized (DCN-v2 funnel)": [base, pool, mean([e["stage3"]["precision@50"] for _, e in EX]), mean([e["stage4"]["precision@10"] for _, e in EX])],
                                         "Popularity ordering": [base, pool, mean([e["stage3"]["baseline_precision@50"] for _, e in EX]), mean([e["stage4"]["baseline_precision@10"] for _, e in EX])]},
        colors={"Personalized (DCN-v2 funnel)": TEAL, "Popularity ordering": GREY}, kind="col", number_format="0.00", font=11, vmax=1.0)
d.text(s, 8.8, 1.5, 4.1, 5.3, [("Story in one chart", {"bold": True, "color": TEAL, "size": 15}),
       (f"Only {pct(base, 1)} of the catalog is relevant to a given shopper.", {"bullet": True}),
       (f"Hybrid retrieval concentrates relevance to {pct(pool)} - useful, but blind to price and taste.", {"bullet": True}),
       (f"Popularity ordering of the same pool gets only {pct(mean([e['stage4']['baseline_precision@10'] for _, e in EX]))} at the top-10.", {"bullet": True}),
       (f"The personalized ranker lifts it to {pct(mean([e['stage4']['precision@10'] for _, e in EX]))}.", {"bullet": True}),
       ("Same candidates, different order - the entire gain is personalization.", {"bullet": True, "bold": True})], size=12.5, spacing=6)

# ================================================================================ STREAMLIT STORY
story = [
    ("Streamlit story · Maya the budget hunter searches", "Tab 1 live simulator → Tab 2 funnel inspector", "tab1.png", "tab2.png",
     ["① Pick persona 'Budget Hunter' (AOV $53), type 'camera', choose DCN-v2 and MMR 0.3.", "② Column A (popularity) leads with a $785 camcorder (14.8× her AOV); column B leads with an on-budget camera (+33 ↑).",
      "③ The latency ticker shows retrieve → features → LTR → guardrails; funnel 15,000 → 500 → 50 → 10.", "④ + on a result adds it to the live session; the next search drifts toward her taste."],
     ["⑤ Funnel inspector: the 15,000 → 500 → 50 → 10 funnel, the RRF table (BM25 / dense ranks, session-quota flags) and LTR scores.", "⑥ Pick any item to see its 42 engineered features and the most unusual ones (z-scores)."], "7 · Streamlit story"),
    ("Streamlit story · the data scientist checks the evidence", "Tab 3 benchmarks → Tab 4 feature & position-bias diagnostics", "tab3.png", "tab4.png",
     ["⑦ Benchmarks: model table, NDCG bars, Gini / coverage / price alignment, DCN convergence, latency per stage."],
     ["⑧ Feature-importance explorer (SHAP vs gain), CTR-by-position curve, and the position-correction OFF / ON / LEAK ablation."], None),
    ("Streamlit story · the engineer operates the platform", "Tab 5 pipeline & API playground → Tab 6 flows (intent drift)", "tab5.png", "tab6_flowC.png",
     ["⑨ Trigger data generation or retraining, tail pipeline.log / api.log, and POST raw JSON to /api/v1/rank to see X-Inference-Time-Ms."],
     ["⑩ Flow C replays an intent-drift query: stage diagram with metrics, per-stage KPIs, NDCG per ranker, popularity-vs-personalized top-10 tables."], None)]
for title, sub, i1, i2, c1, c2, sec in story:
    s = d.slide(title, sub, sec)
    d.image(s, A / i1, 0.4, 1.35, 6.2, 4.55)
    d.image(s, A / i2, 6.75, 1.35, 6.2, 4.55)
    d.text(s, 0.4, 6.0, 6.2, 0.9, [(t, {"size": 10}) for t in c1], spacing=0)
    d.text(s, 6.75, 6.0, 6.2, 0.9, [(t, {"size": 10}) for t in c2], spacing=0)

# ================================================================================ TAKEAWAYS
fl_p = mean([e['stage4']['precision@10'] for _, e in EX])
s = d.slide("Conclusions, limitations and next steps", None, "8 · Wrap-up")
d.text(s, 0.5, 1.2, 6.1, 5.7, [("Conclusions", {"bold": True, "color": TEAL, "size": 17}),
       (f"Personalization wins at every level: overall NDCG@10 {pop['ndcg@10_true']:.2f} → {ens['ndcg@10_true']:.2f}; flow-level precision@10 {pct(mean([e['stage4']['baseline_precision@10'] for _, e in EX]))} → {pct(fl_p)}; flow price error {mean([e['stage4']['baseline_price_alignment_error'] for _, e in EX]):.2f} → {mean([e['stage4']['price_alignment_error'] for _, e in EX]):.2f}.", {"bullet": True}),
       ("DCN-v2 is the best single model and cheapest to serve; the Ensemble is best on NDCG@5/10.", {"bullet": True}),
       ("The funnel gives the right division of labour: recall (S1), personal signal (S2-3), business control (S4).", {"bullet": True}),
       ("Stage-level instrumentation makes every claim auditable per query.", {"bullet": True})], size=13, spacing=6)
d.text(s, 6.9, 1.2, 6.0, 5.7, [("Limitations & next steps", {"bold": True, "color": AMBER, "size": 17}),
       ("Synthetic data: gains are an upper bound until validated on real logs and online A/B tests.", {"bullet": True}),
       ("Offline candidates are logged impressions; serving uses the 500-pool - a mild train/serve shift. Next: train on retrieved candidates.", {"bullet": True}),
       ("Exposure Gini still above plain hybrid (0.86-0.91 vs 0.60): add exposure-aware / fairness objectives.", {"bullet": True}),
       ("LightGBM ran on CPU (no GPU build here); XGBoost and DCN-v2 on CUDA.", {"bullet": True}),
       ("Position correction is not a free win for DCN-v2; try propensity-weighted losses or position towers.", {"bullet": True}),
       ("Production hardening: feature-store service, online session vectors, monitoring of Gini and price error.", {"bullet": True})], size=13, spacing=6)

# ================================================================================ APPENDIX
s = P.slides.add_slide(d.blank)
d.sections.append(("Appendix", len(P.slides)))
d.rect(s, 0, 0, W, H, NAVY)
d.text(s, 0.8, 2.6, 11, 1, "Appendix", size=48, bold=True, color=WHITE)
d.text(s, 0.8, 3.7, 11.8, 2.2, ["A1 Configuration & hyperparameters      A2 Feature catalog      A3 Per-example metrics (all 8)      A4 Per-example NDCG, every model",
                                 "A5 Latency benchmark detail      A6 Artifacts, repo layout & commands      A7 Testing & verification",
                                 "A8 Glossary of domain terms (3 slides)      A9 Abbreviations"], size=15, color="CBD5E1", spacing=6)

s = d.slide("A1 · Configuration and hyperparameters", None, None)
d.table(s, 0.5, 1.2, 6.1, [["Area", "Setting"], ["Seed / split", "42 · time-based 70/15/15 by query_id"], ["Funnel", "retrieve 500 · rank 50 · final 10 · session quota 50 · RRF k=60"],
                           ["Guardrails", "min stock 1 · margin floor 8% · category cap 4 · λ 0.3"], ["Embedding", "BAAI/bge-small-en-v1.5 (fallbacks: MiniLM, TF-IDF+SVD)"],
                           ["Position bias", "feature at train · clamp to 1 at inference"], ["GPU", "CUDA 13.2 · RTX 3090 24 GB · fp16 encoding / AMP"]], col_w=[1.4, 4.7], size=10.5, row_h=0.55, align=["l", "l"])
d.table(s, 6.8, 1.2, 6.1, [["Model", "Hyperparameters"], ["XGBoost", "rank:ndcg · hist · cuda · 600 trees max · lr 0.06 · depth 7 · subsample 0.8 · colsample 0.8 · early stop 40"],
                           ["LightGBM", "lambdarank · 600 rounds max · lr 0.06 · 63 leaves · bagging 0.8 · feature_fraction 0.8 · truncation 30 · early stop 40"],
                           ["DCN-v2", "3 cross layers · deep [256,128,64] · emb 32 · dropout 0.1 · AdamW lr 2e-3 wd 1e-5 · 18 epochs · 128 queries/batch · AMP"],
                           ["Ensemble", "mean of per-query percentile ranks of LightGBM, XGBoost, DCN-v2"]], col_w=[1.2, 4.9], size=10.5, row_h=0.8, align=["l", "l"])

s = d.slide("A2 · Feature catalog (42 features)", None, None)
FEATS = [("Retrieval / query-item (10)", "bm25, dense, rrf, bm25_rank_log, dense_rank_log, cat_match, brand_match, attr_match, price_under_cap, from_session_quota"),
         ("Price × user (15)", "price, log_price_to_aov, abs_log_price_to_aov, price_to_aov, discount_pct, discount_x_affinity, user_aov_log, price_sensitivity, price_sens_x_gap, discount_affinity, brand_loyalty, user_cat_affinity, user_fav_brand, user_cat_hist_ctr, user_cat_hist_clicks"),
         ("Session (5)", "session_sim, session_len, session_cat_frac, session_price_ratio, session_brand_frac"),
         ("Item (7)", "pop_score, log_pop, raw_ctr, debiased_ctr, item_impr_log, margin, in_stock"),
         ("Segment (5)", "seg_budget_hunter, seg_luxury_buyer, seg_brand_loyalist, seg_deal_seeker, seg_category_specialist"),
         ("Model-only", "display_position (train feature; clamped to 1 at inference) - plus query / session / item text embeddings in DCN-v2")]
d.table(s, 0.5, 1.2, 12.3, [["Group", "Features"]] + [[a, b] for a, b in FEATS], col_w=[2.6, 9.7], size=11, row_h=0.8, align=["l", "l"])


def ex_table(title, idxs):
    s = d.slide(title, None, None)
    hdr = ["Metric"] + [f"{EX[i][0]}{[e for g_, e in EX if g_ == EX[i][0]].index(EX[i][1]) + 1}" for i in idxs]
    vals = [fmt_ex(EX[i][1]) for i in idxs]
    body = [["Query"] + [EX[i][1]["query"] for i in idxs],
            ["User / AOV"] + [f"{EX[i][1]['user']['user_id']} ({EX[i][1]['user']['segment'].replace('_', ' ')}) ${EX[i][1]['user']['aov']:.0f}" for i in idxs]]
    body += [[LABELS[j]] + [v[j] for v in vals] for j in range(12)]
    d.table(s, 0.5, 1.2, 12.3, [hdr] + body, col_w=[2.6] + [2.4] * len(idxs), size=10, row_h=0.37)


ex_table("A3a · Per-example stage metrics - flows A and B", [0, 1, 2, 3])
ex_table("A3b · Per-example stage metrics - flows C and D", [4, 5, 6, 7])

s = d.slide("A4 · Per-example NDCG@10 (true) for every ranker", "Logged impressions of each flow query scored by each model", None)
tb = [["Example", "Query"] + ORDER]
for f, e in EX:
    j = [e2 for g_, e2 in EX if g_ == f].index(e) + 1
    tb.append([f"{f}{j}", e["query"]] + [f"{e['stage3']['ndcg_by_model'][k]['ndcg@10_true']:.2f}" for k in mk])
tb.append(["Mean", ""] + [f"{mean([e['stage3']['ndcg_by_model'][k]['ndcg@10_true'] for _, e in EX]):.2f}" for k in mk])
d.table(s, 0.5, 1.5, 12.3, tb, col_w=[1, 2.4, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4], size=11.5, row_h=0.46)

s = d.slide("A5 · Latency benchmark detail (ms, mean / p95)", f"{lat['_meta']['n_queries']} test queries, cold retrieval each time", None)
tb = [["Model", "Stage 1", "Stage 2", "Stage 3", "Stage 4", "Total mean", "Total p95"]]
for c in cats:
    L = lat[keys[c]]
    tb.append([c] + [f"{L[k]['mean']:.1f} / {L[k]['p95']:.1f}" for k in ("stage1_retrieval_ms", "stage2_features_ms", "stage3_ltr_ms", "stage4_rerank_ms")] + [f"{L['total_ms']['mean']:.1f}", f"{L['total_ms']['p95']:.1f}"])
d.table(s, 0.5, 1.5, 12.3, tb, col_w=[1.8, 1.8, 1.8, 1.8, 1.8, 1.6, 1.6], size=12, row_h=0.55)

s = d.slide("A6 · Artifacts, repository layout and commands", None, None)
d.table(s, 0.5, 1.2, 6.2, [["Path", "Contents"], ["configs/config.yaml", "funnel sizes, GPU flags, hyperparameters"], ["src/data", "synthetic generator, point-in-time feature pipeline"],
                           ["src/retrieval", "encoder, BM25 + dense + RRF retriever"], ["src/models", "xgb, lgbm, dcn_v2, ensemble, reranker"], ["src/evaluation", "metrics, plots"],
                           ["src/engine.py · flows.py", "serving funnel · end-to-end flow scenarios"], ["src/api · src/ui", "Flask + Swagger · 6-tab Streamlit"], ["scripts/", "run_e2e_pipeline, run_flows, verify_e2e"],
                           ["outputs/", "models, metrics, plots, logs, screenshots"], ["presentation/", "this deck, build script, assets"]], col_w=[2.2, 4], size=10.5, row_h=0.46, align=["l", "l"])
d.text(s, 7.0, 1.2, 5.9, 5.6, [("Commands", {"bold": True, "color": TEAL, "size": 15}),
       ("pip install -r requirements.txt", {"bullet": True}), ("python scripts/run_e2e_pipeline.py   (add --small for a 30 s run)", {"bullet": True}),
       ("python scripts/run_flows.py", {"bullet": True}), ("python -m src.api.app   → http://localhost:5000/apidocs", {"bullet": True}),
       ("streamlit run src/ui/streamlit_app.py", {"bullet": True}), ("pytest tests/", {"bullet": True}), ("python scripts/verify_e2e.py   (also saves screenshots)", {"bullet": True}),
       ("python presentation/build_deck.py   (rebuild this deck)", {"bullet": True})], size=12, spacing=4)

s = d.slide("A7 · Testing and verification", None, None)
d.table(s, 0.5, 1.3, 12.3, [["Layer", "What is checked", "Result"],
                            ["Unit - features", "shapes / finiteness, price ratio, session-sim zero without clicks, point-in-time history, leave-one-out, metrics, split leakage", "pass"],
                            ["Unit - models", "XGBoost / LightGBM / DCN-v2 train and beat random; all losses finite & ordered; position clamp invariance; MMR, stock, margin, category cap", "pass"],
                            ["API", "health, rank (all 4 models), validation errors, retrieve, compare, metrics, Swagger, timing header", "pass"],
                            ["E2E script", "artifacts present, API health/rank/GPU/Swagger/metrics, Streamlit up, 6 tabs + 4 flows render with no exception, screenshots saved", "19 / 19"]],
        col_w=[1.8, 9, 1.5], size=11.5, row_h=0.8, align=["l", "l", "c"])
d.text(s, 0.5, 5.5, 12.3, 1, "Total: 22 pytest tests + 19 end-to-end checks.", size=14, bold=True, color=TEAL)

GLOSS = [
    ("Popularity bias", "Tendency of search/recommendation to over-expose already popular items, regardless of the individual user's needs."),
    ("Learning-to-Rank (LTR)", "Machine learning that orders candidate items by predicted usefulness, trained on graded feedback."),
    ("Funnel / multi-stage ranking", "Cheap recall stage narrows a huge catalog; heavier models rank the survivors; final rules shape the page."),
    ("Impression", "One item shown to a user in a result list (the unit of exposure)."),
    ("Graded relevance label", "0 impression, 1 click, 2 add-to-cart, 3 purchase - stronger actions mean higher relevance."),
    ("Hidden relevance (oracle)", "Noise-free relevance known only to the simulator; used for unbiased evaluation and for judging any item."),
    ("Position bias", "Items in top slots are clicked more because they are seen more, not because they are better."),
    ("Examination propensity", "P(user examines a slot | position); used to simulate and to debias clicks."),
    ("Debiased CTR (IPS)", "Click-through rate divided by examination propensity (inverse-propensity scoring) so position does not inflate it."),
    ("Session intent drift", "The shopper's goal changes mid-session (e.g. footwear → backpacks), making old clicks misleading."),
    ("Point-in-time feature", "Feature computed only from data available before the query's timestamp - prevents leakage."),
    ("Leave-one-out stats", "Training-row item statistics exclude the row's own label so the model cannot memorise it."),
]
GLOSS2 = [
    ("BM25", "Classic lexical ranking function scoring term overlap with length normalisation."),
    ("Dense retrieval / bi-encoder", "Query and item encoded to vectors by a neural model; similarity (cosine) finds semantic matches."),
    ("Embedding", "Fixed-length numeric vector representing text meaning (here 384-d, BGE)."),
    ("Reciprocal Rank Fusion (RRF)", "Merges ranked lists by summing 1/(k + rank); robust, needs no score calibration."),
    ("Cross features", "Engineered interactions between user, item, query and session (e.g. price ÷ user AOV)."),
    ("DCN-v2", "Deep & Cross Network v2: learns explicit feature crosses (cross layers) alongside a deep MLP."),
    ("Point-wise / pair-wise / list-wise", "Loss over single items / item pairs / whole ranked lists; list-wise optimises ordering directly."),
    ("LambdaMART / LambdaLoss", "Gradient-boosted trees or NN trained with gradients weighted by the NDCG change of swapping two items."),
    ("MMR (Maximal Marginal Relevance)", "Greedy re-ranking trading relevance against similarity to already chosen items to add diversity."),
    ("Guardrails", "Business rules applied after ranking: in-stock, margin floor, category caps."),
    ("Position-bias mitigation", "Feed display position in training, set it to rank 1 at serving so the model scores items as if equally exposed."),
    ("Ensemble", "Combination of several rankers - here the mean of per-query rank-normalised scores."),
]
GLOSS3 = [
    ("NDCG@k", "Normalised Discounted Cumulative Gain: graded gain of the top-k, discounted by position, divided by the ideal. 1 = perfect order."),
    ("MRR", "Mean Reciprocal Rank of the first relevant item."),
    ("MAP", "Mean Average Precision over binary relevance."),
    ("Precision@k", "Share of the top-k that are relevant."),
    ("Catalog coverage", "Fraction of the catalog that appears in at least one top-k list."),
    ("Gini coefficient (Lorenz curve)", "Inequality of exposure across items: 0 equal, 1 concentrated; the Lorenz curve plots cumulative exposure share."),
    ("Price-alignment error", "Mean |ln(price / user AOV)| of recommended items; lower = better price fit."),
    ("AOV (average order value)", "User's typical spend; the target price anchor for personalization."),
    ("Discount affinity", "How strongly a user responds to discounted items."),
    ("Early stopping", "Stop training when validation NDCG stops improving."),
    ("AMP / FP16", "Automatic mixed precision: 16-bit math on GPU for speed and memory, with loss scaling for stability."),
    ("SHAP", "Per-feature contribution values (Shapley) explaining a tree model's score."),
]
for tt, G in (("A8 · Glossary - domain concepts (1/3)", GLOSS), ("A8 · Glossary - retrieval and modeling (2/3)", GLOSS2), ("A8 · Glossary - metrics and training (3/3)", GLOSS3)):
    s = d.slide(tt, None, None)
    d.table(s, 0.5, 1.15, 12.3, [["Term", "High-level meaning"]] + [[a, b] for a, b in G], col_w=[2.9, 9.4], size=11, row_h=0.46, align=["l", "l"], bold_first_col=True)

ABBR = [("LTR", "Learning-to-Rank"), ("BM25", "Best Matching 25 (lexical ranking function)"), ("RRF", "Reciprocal Rank Fusion"), ("NDCG", "Normalised Discounted Cumulative Gain"),
        ("MRR", "Mean Reciprocal Rank"), ("MAP", "Mean Average Precision"), ("P@k", "Precision at k"), ("CTR", "Click-Through Rate"), ("ATC", "Add-to-Cart"), ("AOV", "Average Order Value"),
        ("SKU", "Stock Keeping Unit (catalog item)"), ("MMR", "Maximal Marginal Relevance"), ("IPS", "Inverse Propensity Scoring"), ("DCN", "Deep & Cross Network"), ("GBDT", "Gradient-Boosted Decision Trees"),
        ("BCE", "Binary Cross-Entropy"), ("AMP", "Automatic Mixed Precision"), ("FP16", "16-bit floating point"), ("CUDA", "NVIDIA GPU compute platform"), ("GPU / CPU", "Graphics / Central Processing Unit"),
        ("VRAM", "GPU video memory"), ("OpenCL", "Open Computing Language (LightGBM GPU backend)"), ("SHAP", "SHapley Additive exPlanations"), ("SVD / TF-IDF", "Singular Value Decomposition / Term Frequency-Inverse Document Frequency"),
        ("API / REST", "Application Programming Interface / Representational State Transfer"), ("CORS", "Cross-Origin Resource Sharing"), ("UI", "User Interface"), ("E2E", "End to end"),
        ("KPI", "Key Performance Indicator"), ("λ (lambda)", "MMR diversity weight, 0-1"), ("pop", "Popularity baseline"), ("S1-S4", "Funnel Stage 1-4")]
s = d.slide("A9 · Abbreviations", None, None)
half = (len(ABBR) + 1) // 2
for part, x in ((ABBR[:half], 0.5), (ABBR[half:], 6.85)):
    d.table(s, x, 1.15, 6.0, [["Abbr.", "Meaning"]] + [[a, b] for a, b in part], col_w=[1.2, 4.8], size=9.5, row_h=0.34, align=["l", "l"], bold_first_col=True)

# ================================================================================ fill TOC
secs: dict[str, int] = {}
for name, idx in d.sections:
    secs.setdefault(name, idx)
detail = {"1 · Problem & solution": "Executive summary · business problem · funnel · end-to-end documentation flow",
          "2 · Data & pipeline": "Simulator, personas, biased logs, splits", "3 · Stages & models": "Stage 1-4, XGBoost, LightGBM, DCN-v2, ensemble, serving",
          "4 · Metrics: overall → flow → stage": "All-model metrics, NDCG, debiasing, position ablation, feature importance",
          "5 · End-to-end flows": "4 scenarios × 2 examples with Streamlit screenshots", "6 · Models × flows × stages": "Model comparison across flows, stage-level metrics, funnel value",
          "7 · Streamlit story": "Screenshot-driven user journey", "8 · Wrap-up": "Conclusions, limitations, next steps",
          "Appendix": "Config, features, per-example metrics, latency, glossary, abbreviations"}
y = 1.25
for name, idx in sorted(secs.items(), key=lambda kv: kv[1]):
    d.rect(toc, 0.9, y, 0.08, 0.5, TEAL)
    d.text(toc, 1.1, y - 0.02, 8.5, 0.35, name, size=17, bold=True, color=NAVY)
    d.text(toc, 1.1, y + 0.27, 9.5, 0.3, detail.get(name, ""), size=11.5, color=INK)
    d.text(toc, 11.2, y, 1.6, 0.45, f"slide {idx}", size=14, color=TEAL, align="r", bold=True)
    y += 0.62

out = HERE / "Personalized_LTR_Platform_Deck.pptx"
P.save(out)
print("saved", out, len(P.slides), "slides")
