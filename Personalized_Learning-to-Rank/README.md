# Personalized Learning-to-Rank (LTR) Multi-Stage Search Platform

GPU-accelerated 4-stage funnel that fights **popularity bias** in search: globally popular items dominate results regardless of the user's price sensitivity or live session intent. Everything runs on synthetic data with a *known hidden relevance function*, so personalization gains can be measured against unbiased ground truth.

```
15,000 SKUs ──► Stage 1  Hybrid retrieval  BM25 + GPU dense + RRF (+ session-affinity quota) ─► 500
            ──► Stage 2  Feature store     price/AOV, discount affinity, session-sim, debiased CTR, exact matches
            ──► Stage 3  LTR scoring       LightGBM | XGBoost(CUDA) | DCN-v2(CUDA, AMP) | Ensemble  ─► 50
            ──► Stage 4  Guardrails + MMR  stock, margin floor, category cap, MMR diversity ─► Top-K (10)
```

## Quick start
```bash
pip install -r requirements.txt                 # torch must be a CUDA wheel (12.x/13.x); verify: python -c "import torch;print(torch.cuda.is_available())"
python scripts/run_e2e_pipeline.py              # data -> index -> features -> train 3 models -> evaluate -> plots (~5 min on an RTX 3090)
python scripts/run_e2e_pipeline.py --small      # ~30 s smoke run
python -m src.api.app                           # Flask API on :5000, Swagger UI at /apidocs  (PORT env var to change)
streamlit run src/ui/streamlit_app.py           # 6-tab control plane
python scripts/run_flows.py                     # end-to-end flow scenarios -> outputs/metrics/flows.json
pytest tests/                                   # unit + API tests (22)
python scripts/verify_e2e.py                    # pytest + artifacts + API health/rank + Streamlit/Playwright UI check (saves screenshots to outputs/screenshots/)
```
`make install | train | small | api | ui | test | verify | all` wrap the same commands. First run downloads `BAAI/bge-small-en-v1.5` (falls back to all-MiniLM, then to an offline TF-IDF+SVD encoder). For the UI check run `playwright install chromium` once.

## Layout
`configs/config.yaml` (funnel sizes, GPU flags, hyper-parameters) · `src/utils` (GPU/AMP, JSON logging, seeding) · `src/data` (generator, point-in-time feature pipeline) · `src/retrieval` (encoder, hybrid retriever) · `src/models` (xgb, lgbm, dcn_v2, ensemble, reranker) · `src/evaluation` (metrics, plots) · `src/engine.py` (serving funnel) · `src/flows.py` (end-to-end flow scenarios) · `src/training.py` (orchestration) · `src/api` · `src/ui` · `scripts/` · `tests/` · `outputs/` (all artifacts).

## Design notes
- **Data**: 15k items (Pareto popularity, $10–800), 5k users in 5 personas (AOV, price sensitivity, discount/brand/category affinity), 25k queries with 50–100 impressions each (1.87M rows). The logged order comes from a popularity-heavy "production" ranker, so display position correlates with popularity. Click = `P(examine|pos)·P(rel)`, with graded labels 0–3 (impression/click/add-to-cart/purchase). 30% of sessions drift intent mid-session. Splits are time-ordered and grouped by `query_id` (70/15/15) and asserted leak-free.
- **Features (Stage 2)** use one code path for training and serving. Item CTR stats come from the train split only (leave-one-out for train rows); user×category history is cumulative over strictly earlier queries (point-in-time). `debiased_ctr` divides clicks by summed examination propensity (IPS-style).
- **Position bias**: `display_position` is a model input in training (XGB/LGBM column, DCN embedding) and is **clamped to 1 at inference**. An ablation (Tab 4 / `position_ablation.json`) compares OFF / ON / real-positions.
- **DCN-v2**: full-rank cross layers + deep tower over scaled tabular features, query/session/item text-embedding towers, user and category embeddings; AMP fp16; losses `bce`, `listnet`, `approxndcg`, `lambdaloss` (default); best-val-NDCG@10 checkpoint.
- **GPU use**: sentence-transformers FP16 on CUDA; dense retrieval as PyTorch CUDA matmul (FAISS is optional, not needed at this scale); XGBoost `device=cuda, tree_method=hist`; DCN-v2 AMP. LightGBM tries `device=gpu` and falls back to multi-core CPU automatically — **on this machine the installed LightGBM wheel has no GPU tree learner, so it ran on CPU** (logged and reported in `/health`).

## Results (held-out time-split test, 3.7k queries, RTX 3090)
`*_true` metrics use the unbiased hidden relevance grade; `ndcg@10` uses the logged, position-biased labels.

| Model | NDCG@5 true | NDCG@10 true | NDCG@20 true | NDCG@10 logged | MRR | Coverage | Popularity Gini ↓ | Price-align err ↓ |
|---|---|---|---|---|---|---|---|---|
| Popularity baseline | 0.205 | 0.256 | 0.322 | 0.156 | 0.251 | 0.045 | 0.990 | 1.107 |
| Hybrid retrieval (RRF) | 0.474 | 0.495 | 0.549 | 0.114 | 0.200 | 0.745 | 0.601 | 1.084 |
| LightGBM | 0.734 | 0.743 | 0.775 | 0.253 | 0.389 | 0.381 | 0.858 | 0.651 |
| XGBoost | 0.613 | 0.667 | 0.721 | 0.241 | 0.353 | 0.346 | 0.892 | 0.715 |
| DCN-v2 (LambdaLoss) | 0.761 | 0.780 | 0.823 | 0.303 | 0.434 | 0.336 | 0.909 | 0.710 |
| Ensemble | 0.782 | 0.793 | 0.822 | 0.279 | 0.395 | 0.328 | 0.897 | 0.654 |

Honest reading: every personalized ranker roughly triples the popularity baseline's unbiased NDCG, cuts price-alignment error by ~35%, and raises catalog coverage ~7–8×. Their exposure Gini (0.86–0.91) is far below the baseline's 0.99 but **above** plain hybrid retrieval (0.60): the logged candidate pools are popularity-skewed and the models still learn that popularity carries some signal. The popularity baseline scores deceptively well on *logged* labels because the log's display order was itself popularity-driven. List-wise DCN (0.780) beats point-wise BCE (0.735). In the position ablation the effect is mixed: it helps XGBoost (0.667 vs 0.619 no handling) but not DCN-v2 here (0.780 vs 0.808 naive) — the correction is not a free win on this synthetic log.
Serving latency (cold retrieval, 500 → 50 → 10, GPU): ~24 ms mean for DCN-v2, ~33 ms for LightGBM/XGBoost (CPU-side feature/rerank overhead dominates); see `outputs/metrics/latency_benchmarks.json`.

## End-to-end flows (Tab 6)

Four scenarios x two real held-out test queries each, replayed through the live funnel (DCN-v2, MMR 0.3, top-10). Relevance is judged by the simulator's noise-free hidden relevance for **any** catalog item (relevant = P(rel) >= 0.30), so stage metrics are comparable with the popularity baseline on the *same* 500-candidate pool. Generate with `python scripts/run_flows.py` (also runs at the end of the pipeline) -> `outputs/metrics/flows.json`.

| Flow | Story |
|---|---|
| A | **Budget hunter** - popular items are too expensive; ranker should pull prices toward AOV |
| B | **Luxury buyer** - cheap bestsellers are wrong; surface premium items near AOV |
| C | **Mid-session intent drift** - shopper browsed another category, then searched a new one; query features must beat stale session history |
| D | **Deal seeker** - discounted items should rise for high discount-affinity users, within stock/margin guardrails |

| Ex. | Query | User | Session clicks | S1: relevant in pool vs catalog base rate | S2: mean price/AOV | S3: NDCG@10 pop -> DCN-v2 (logged impressions) | S3: precision@50 pop -> DCN-v2 | S4: precision@10 pop -> final | S4: price-align err pop -> final | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | Glyph eyewear | budget_hunter (AOV $41) | 4 | 20% vs 5.6% | 7.57 | 0.18 → 0.72 | 16% → 98% | 10% → 90% | 2.22 → 0.36 | 323 |
| A2 | lightweight treadmill | budget_hunter (AOV $68) | 1 | 28% vs 3.1% | 1.72 | 0.27 → 0.76 | 40% → 92% | 40% → 80% | 0.49 → 0.12 | 42 |
| B1 | Ember watch | luxury_buyer (AOV $694) | 1 | 12% vs 2.3% | 0.40 | 0.14 → 0.56 | 6% → 70% | 0% → 70% | 1.03 → 0.29 | 28 |
| B2 | skillet | luxury_buyer (AOV $625) | 3 | 28% vs 2.9% | 0.13 | 0.08 → 0.66 | 40% → 82% | 30% → 90% | 2.40 → 1.34 | 34 |
| C1 | eco rucksack | deal_seeker (AOV $127) | 4 (drift) | 68% vs 6.2% | 0.69 | 0.16 → 0.69 | 74% → 98% | 70% → 100% | 0.92 → 0.15 | 22 |
| C2 | boots | luxury_buyer (AOV $526) | 3 (drift) | 52% vs 5.3% | 0.20 | 0.28 → 0.64 | 58% → 96% | 80% → 100% | 1.88 → 0.97 | 33 |
| D1 | smartphone | deal_seeker (AOV $94) | 3 | 47% vs 3.9% | 4.93 | 0.39 → 0.90 | 56% → 96% | 60% → 100% | 1.68 → 0.49 | 25 |
| D2 | Cobalt backpack | deal_seeker (AOV $196) | 4 | 19% vs 6.2% | 1.07 | 0.22 → 0.75 | 18% → 88% | 10% → 100% | 0.76 → 0.74 | 27 |

**Overall (all 8 flow examples, mean):** precision@10 38% -> 91%, price-alignment error 1.42 -> 0.56, NDCG@10 0.22 -> 0.71, end-to-end latency 67 ms. Across all 3.7k test queries see the Results table above.
Reading the stages: Stage 1 lifts relevant-item density from a 2-6% catalog base rate to 12-68% (retrieval is lexical/semantic, so it cannot see price or session taste); Stage 3 is where personalization happens (precision@50 jumps from the popularity ordering's 6-74% to 70-98%); Stage 4 keeps that gain after stock/margin filtering and MMR.

## Streamlit screenshots
Captured headlessly by `python scripts/verify_e2e.py` into `outputs/screenshots/`.

| | |
|---|---|
| ![Tab 1](outputs/screenshots/tab1.png) | ![Tab 2](outputs/screenshots/tab2.png) |
| ![Tab 3](outputs/screenshots/tab3.png) | ![Tab 4](outputs/screenshots/tab4.png) |
| ![Tab 5](outputs/screenshots/tab5.png) | ![Flow A](outputs/screenshots/tab6_flowA.png) |
| ![Flow B](outputs/screenshots/tab6_flowB.png) | ![Flow C](outputs/screenshots/tab6_flowC.png) |
| ![Flow D](outputs/screenshots/tab6_flowD.png) | |

## Outputs
`outputs/models/` (`xgb_ranker.json`, `lgbm_ranker.txt`, `dcn_v2.pt`, `feature_scaler.joblib`, `hybrid_index/`) · `outputs/metrics/` (`model_comparison.{json,csv}`, `latency_benchmarks.json`, `position_ablation.json`, `feature_importance.json`, `dcn_history.json`) · `outputs/plots/` (`ndcg_comparison`, `popularity_bias_curve`, `dcn_training_curves`, `feature_importance`, `price_alignment_distribution`) · `outputs/logs/` (`pipeline.log`, `api.log`). Data/models/logs are git-ignored; regenerate with the pipeline.

## API
`GET /health` · `POST /api/v1/retrieve` · `POST /api/v1/rank` · `POST /api/v1/compare` · `GET /api/v1/metrics` (+ helpers `/api/v1/users`, `/api/v1/items`). All responses carry `X-Inference-Time-Ms`.
```bash
curl -s localhost:5000/api/v1/rank -H 'Content-Type: application/json' \
  -d '{"query":"running shoes","user_id":7,"session_clicked_item_ids":[120,431],"model_type":"dcn_v2","diversity_lambda":0.3,"top_k":10}'
```

## Known limitations
Synthetic data only; offline candidates are the logged impressions (serving uses the 500-candidate retriever pool, a mild train/serve distribution shift); user profile affinities are exposed as noisy features; the UI loads the engine in-process and uses the HTTP API only in the Tab 5 playground.
