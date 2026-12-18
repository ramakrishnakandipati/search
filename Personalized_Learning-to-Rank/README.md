# Personalized Learning-to-Rank (LTR) Multi-Stage Search Platform

GPU-accelerated 4-stage funnel that fights **popularity bias** in search: globally popular items dominate results regardless of the user's price sensitivity or live session intent. Everything runs on synthetic data with a *known hidden relevance function*, so personalization gains are measured against unbiased ground truth.

**Contents:** [Quick start](#quick-start) · [Architecture](#architecture) · [Stage-by-stage flows](#stage-by-stage-flows) · [Models](#models-and-how-they-differ) · [Results & model comparison](#results-and-model-comparison) · [End-to-end flows](#end-to-end-flows-tab-6) · [Screenshots](#streamlit-screenshots) · [Outputs](#outputs) · [API](#api) · [Presentation](#presentation) · [Limitations](#known-limitations)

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
python presentation/build_deck.py               # rebuild the PowerPoint deck from the latest metrics
```
`make install | train | small | api | ui | test | verify | all` wrap the same commands. First run downloads `BAAI/bge-small-en-v1.5` (falls back to all-MiniLM, then to an offline TF-IDF+SVD encoder). For the UI check run `playwright install chromium` once.

## Architecture

### System architecture

The same `Engine` (retriever + feature builder + rankers + re-ranker) is shared by the Flask API, the Streamlit UI and the flow scenarios, so training-time and serving-time feature code is identical (no train/serve skew).

```mermaid
flowchart LR
    subgraph OFF["OFFLINE  ·  scripts/run_e2e_pipeline.py"]
        G["Synthetic generator<br/>15k items · 5k users · 25k queries<br/>1.87M biased impressions"] --> E["Encoder<br/>BGE-small 384-d, FP16 CUDA"]
        E --> IDX["Hybrid index<br/>BM25 + dense matrix"]
        G --> FP["Feature pipeline<br/>point-in-time · leave-one-out · IPS CTR"]
        IDX --> FP
        FP --> TR["Train rankers<br/>XGBoost (CUDA) · LightGBM · DCN-v2 (AMP)"]
        TR --> EV["Evaluate + ablate<br/>NDCG · MRR · MAP · Gini · coverage · price error"]
        EV --> ART[("outputs/<br/>models · metrics · plots · flows.json")]
    end
    subgraph ON["ONLINE  ·  src/engine.py"]
        ENG["Engine<br/>retriever · FeatureBuilder · rankers · reranker"]
    end
    ART --> ENG
    ENG --> API["Flask API + Swagger<br/>/rank /retrieve /compare /metrics /health"]
    ENG --> UI["Streamlit control plane<br/>6 tabs"]
    API --> CL["Clients / curl / UI playground"]
    UI --> USR["Shopper · data scientist · engineer"]
```

### Component map

| Layer | Module | Responsibility |
|---|---|---|
| Config / utils | `configs/config.yaml`, `src/utils/` | funnel sizes, hyper-parameters, GPU/AMP helpers, JSON logging, seeding |
| Data | `src/data/synthetic_generator.py` | catalog, personas, sessions, biased clicks, hidden-relevance oracle (`hidden_logit`) |
| Features | `src/data/feature_pipeline.py` | 42 cross-features, session vectors, `build_offline_rows`, shared online `FeatureBuilder` |
| Retrieval (S1) | `src/retrieval/{encoder,hybrid_retriever}.py` | BGE embeddings, BM25, GPU cosine, RRF, session quota |
| Models (S3) | `src/models/{xgb_ranker,lgbm_ranker,dcn_v2,ensemble}.py` | three rankers + rank-normalised ensemble |
| Re-rank (S4) | `src/models/reranker.py` | stock filter, margin floor, category cap, MMR |
| Evaluation | `src/evaluation/{metrics,visualizer}.py` | NDCG/MRR/MAP, coverage, Gini, price alignment, plots |
| Serving | `src/engine.py`, `src/api/`, `src/ui/` | funnel orchestration, REST + Swagger, 6-tab Streamlit |
| Flows | `src/flows.py`, `scripts/run_flows.py` | four scenarios × two real queries with per-stage metrics |
| QA | `tests/`, `scripts/verify_e2e.py` | 22 pytest tests, 19 end-to-end checks |

### Online request sequence

```mermaid
sequenceDiagram
    participant C as Client / UI
    participant A as Flask API
    participant R as Hybrid retriever (S1)
    participant F as FeatureBuilder (S2)
    participant M as Ranker (S3)
    participant G as Reranker (S4)
    C->>A: POST /api/v1/rank {query, user_id, session clicks, model, lambda}
    A->>R: query text + session click ids
    R-->>A: 500 candidates (bm25, dense, rrf, session-quota flag)
    A->>F: candidates + user profile + session vector
    F-->>A: 500 x 42 feature matrix (position clamped to 1)
    A->>M: score all 500
    M-->>A: top-50 by score
    A->>G: guardrails + MMR(lambda)
    G-->>A: top-K items
    A-->>C: items, explanations, popularity baseline, stage latencies (X-Inference-Time-Ms)
```

### Training and data flow (steps)

1. **Generate** catalog, users, sessions and logged impressions. A popularity-heavy "production ranker" orders the page, so position correlates with popularity; clicks follow `P(click) = P(examine | position) × P(relevant)`.
2. **Encode and index**: BGE-small embeddings (FP16 on CUDA) for items and queries; BM25 over item text; a frozen GPU embedding matrix.
3. **Split** by time and grouped by `query_id` (70 / 15 / 15), asserted leak-free.
4. **Build features** with the same code used at serving time: item CTR statistics from the train split only (leave-one-out for train rows), user × category history strictly from earlier queries, IPS-debiased CTR.
5. **Train** XGBoost (`rank:ndcg`, CUDA), LightGBM (`lambdarank`, CPU fallback) and DCN-v2 (LambdaLoss, AMP) on graded labels 0-3, with `display_position` as a training feature.
6. **Evaluate** on the held-out test queries against the unbiased hidden relevance, run the position-bias ablation, benchmark latency, export plots.
7. **Replay flows**: eight real test queries through the live funnel with per-stage metrics (`flows.json`).

## Stage-by-stage flows

### Stage 1 · Hybrid retrieval (15,000 → 500)

```mermaid
flowchart LR
    Q["Query text"] --> BM["BM25 over item text"]
    Q --> DE["Encode query<br/>GPU cosine vs 15k items"]
    BM --> RRF["RRF fusion<br/>score = 1/(60+rank_bm25) + 1/(60+rank_dense)"]
    DE --> RRF
    RRF --> TOP["Top-450 fused"]
    SC["Last-5 clicked items"] --> MEAN["Mean embedding"]
    MEAN --> NN["50 nearest items<br/>(session-affinity quota)"]
    TOP --> MRG["Merge + dedupe"]
    NN --> MRG
    MRG --> OUT["500 candidates<br/>bm25 · dense · rrf · ranks · from_session_quota"]
```

1. Tokenise the query and score all 15,000 items with BM25 (exact tokens, brands, attributes).
2. Encode the query and compute cosine similarity against the frozen FP16 item matrix on the GPU (semantic matches).
3. Fuse the two ranked lists with Reciprocal Rank Fusion (k = 60), which needs no score calibration.
4. Add up to 50 items nearest the mean embedding of the last five clicked items, so a drifting session can pull in relevant items the query alone would miss.
5. Deduplicate and return 500 candidates with their raw scores and ranks.

Retrieval is deliberately recall-oriented and personalization-blind (except the quota): price fit and taste are Stage 2-3's job.

### Stage 2 · Real-time feature store and crossing (500 × 42)

```mermaid
flowchart LR
    CAND["500 candidates"] --> QI["Query-item<br/>bm25, dense, rrf, category/brand/attr match"]
    USER["User profile<br/>AOV, price sensitivity, discount/brand/category affinity"] --> PX["Price x user<br/>price/AOV, abs log ratio, discount x affinity"]
    SESS["Session clicks"] --> SF["Session<br/>cosine to mean click emb, length, category/brand fraction"]
    ITEM["Item stats (train only)"] --> IF["Item<br/>popularity, raw CTR, IPS-debiased CTR, margin, stock"]
    HIST["Earlier queries only"] --> PH["Point-in-time<br/>user x category CTR / clicks"]
    QI --> MAT["Float32 matrix 500 x 42"]
    PX --> MAT
    SF --> MAT
    IF --> MAT
    PH --> MAT
    MAT --> SC["StandardScaler<br/>(feature_scaler.joblib)"]
```

1. Join each candidate with its retrieval scores, the user's profile and the item's statistics.
2. Cross user and item: price ÷ AOV, |ln(price/AOV)|, discount × discount-affinity, price-sensitivity × price gap.
3. Add session features: cosine similarity between item and mean clicked embedding, session length, category and brand fractions.
4. Attach leakage-safe history: item CTR from the train split (leave-one-out for train rows) and user × category CTR from strictly earlier queries.
5. Standardise with the fitted scaler. Position is set to 1 at inference.

### Stage 3 · LTR scoring (500 → 50)

```mermaid
flowchart LR
    X["500 x 42 features"] --> L["LightGBM<br/>lambdarank"]
    X --> XG["XGBoost<br/>rank:ndcg, CUDA"]
    X --> D["DCN-v2<br/>LambdaLoss, CUDA AMP"]
    EMB["query / session / item<br/>embeddings"] --> D
    L --> N["Per-query rank-normalise"]
    XG --> N
    D --> N
    N --> ENS["Ensemble = mean"]
    L --> SEL["Select model_type"]
    XG --> SEL
    D --> SEL
    ENS --> SEL
    SEL --> T50["Top-50 by score"]
```

1. The request's `model_type` selects the scorer (`lgbm`, `xgb`, `dcn_v2`, `ensemble`, or the `popularity` baseline).
2. The ensemble converts each model's scores into per-query percentile ranks and averages them, so scales never need calibrating.
3. Keep the top 50 for the final stage.

### Stage 4 · Guardrails and MMR diversity (50 → top-K)

```mermaid
flowchart LR
    T50["Top-50 scored"] --> ST["Drop stock < 1"]
    ST --> MG["Drop margin < 8%<br/>(relaxed if page would starve)"]
    MG --> MMR["MMR greedy pick<br/>(1-lambda) x relevance - lambda x max cosine to chosen"]
    MMR --> CAP["Category cap 4<br/>(only when lambda > 0)"]
    CAP --> OUT["Top-K list (10)"]
```

1. Remove out-of-stock items, then items below the margin floor (relaxed automatically if too few survive).
2. Greedy Maximal Marginal Relevance trades relevance against similarity to items already chosen; `diversity_lambda` 0 = pure relevance, 1 = maximum diversity.
3. Cap items per category (lifted if it blocks filling the page) and return the top-K with explanations and the popularity baseline for comparison.

## Models and how they differ

| Model | Family / objective | Device | Strengths | Weaknesses |
|---|---|---|---|---|
| Popularity | sort by item popularity | CPU | trivial, strong on position-biased logs | ignores user, price and session; Gini 0.99 |
| Hybrid (RRF) | BM25 + dense fusion | GPU dense | best coverage and lowest Gini; relevant to the query | no personalization; poor price fit |
| LightGBM | GBDT, `lambdarank` (LambdaMART) | **CPU** here (GPU wheel unavailable) | strong on tabular crosses, best price alignment, lowest GBDT Gini | needs the position feature handled carefully |
| XGBoost | GBDT, `rank:ndcg` | CUDA, hist | fast, GPU-trained | noisier pair sampling on graded click labels; lowest NDCG of the three |
| DCN-v2 | Deep & Cross Network v2, list-wise LambdaLoss | CUDA, AMP fp16 | best single model on NDCG@20 and all logged metrics; text-embedding towers; fastest to serve | most sensitive to objective; popular-item concentration with BCE |
| Ensemble | mean of per-query rank-normalised scores | - | best NDCG@5 / @10 and near-best price alignment (0.654) | ~15 ms slower than DCN-v2 alone (runs all three) |

DCN-v2 detail: 3 full-rank cross layers (`x_{l+1} = x0 ⊙ (W x_l + b) + x_l`) in parallel with a 256-128-64 MLP over scaled tabular features, plus 32-d towers for query, session-mean and item embeddings (and the query⊙item interaction), user-id (16-d), category (8-d) and training-only position (8-d) embeddings. AdamW with a one-cycle schedule, gradient clipping, AMP, best-val-NDCG@10 checkpoint. Losses: `bce` (point-wise), `listnet`, `approxndcg`, `lambdaloss` (default).

## Results and model comparison

Held-out time-split test, 3.7k queries, RTX 3090. `*_true` metrics use the unbiased hidden relevance grade; `logged` metrics use the position-biased labels. Best personalised value per column in **bold**.

### Overall metrics

| Model | NDCG@5 true | NDCG@10 true | NDCG@20 true | NDCG@10 logged | MRR | MAP | Coverage | Gini ↓ | Price err ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Popularity baseline | 0.205 | 0.256 | 0.322 | 0.156 | 0.251 | 0.155 | 0.045 | 0.990 | 1.107 |
| Hybrid retrieval (RRF) | 0.474 | 0.495 | 0.549 | 0.114 | 0.200 | 0.134 | 0.745 | 0.601 | 1.084 |
| LightGBM | 0.734 | 0.743 | 0.775 | 0.253 | 0.389 | 0.232 | **0.381** | **0.858** | **0.651** |
| XGBoost | 0.613 | 0.667 | 0.721 | 0.241 | 0.353 | 0.218 | 0.346 | 0.892 | 0.715 |
| DCN-v2 (LambdaLoss) | 0.761 | 0.780 | **0.823** | **0.303** | 0.434 | 0.270 | 0.336 | 0.909 | 0.710 |
| Ensemble | **0.782** | **0.793** | 0.822 | 0.279 | 0.395 | 0.245 | 0.328 | 0.897 | 0.654 |
| DCN-v2 (point-wise BCE, ablation) | 0.715 | 0.735 | 0.786 | 0.301 | **0.446** | **0.275** | 0.246 | 0.938 | 0.791 |

![NDCG comparison](outputs/plots/ndcg_comparison.png)

### Improvement over the popularity baseline

| Model | NDCG@10 true | Δ vs popularity | Price-align err | Δ | Coverage × |
|---|---|---|---|---|---|
| LightGBM | 0.743 | **2.9×** | 0.651 | −41% | 8.5× |
| XGBoost | 0.667 | 2.6× | 0.715 | −35% | 7.7× |
| DCN-v2 | 0.780 | 3.0× | 0.710 | −36% | 7.5× |
| Ensemble | 0.793 | **3.1×** | 0.654 | −41% | 7.3× |

### Detailed explanation

- **Personalization works.** Every learned ranker triples unbiased NDCG@10 over popularity (0.256 → 0.67-0.79) and moves recommended prices toward each user's AOV (error 1.11 → 0.65-0.72).
- **DCN-v2 vs GBDTs.** DCN-v2 beats both tree models on NDCG@5/10/20 true and on every logged metric; its text-embedding towers and list-wise loss capture query-item and session semantics the 42 hand-built features only approximate. LightGBM is close (0.743) and best on price alignment; XGBoost trails because `rank:ndcg` pair sampling is noisier on graded click labels.
- **Ensemble.** Averaging rank-normalised scores adds +0.013 NDCG@10 over DCN-v2 and gives the best NDCG@5/10 and near-best price alignment, at ~15 ms extra latency. It does not win logged-label metrics, where DCN-v2 alone is stronger.
- **Objective matters.** List-wise LambdaLoss (0.780) beats point-wise BCE (0.735); BCE concentrates on popular items (Gini 0.94, coverage 24.6%).
- **Honest caveats.** Exposure Gini (0.86-0.91) is far below the baseline's 0.99 but **above** plain hybrid retrieval (0.60): the logged candidate pools are popularity-skewed and popularity does carry real signal. The popularity baseline looks deceptively good on *logged* labels (0.156 vs hybrid 0.114) because the log's display order was itself popularity-driven; that is why the unbiased `*_true` metrics are the primary evidence.

### Position-bias ablation (true NDCG@10)

| Variant | XGBoost | DCN-v2 |
|---|---|---|
| No position handling | 0.619 | 0.808 |
| Position feature, clamped to 1 at inference (default) | **0.667** | 0.780 |
| Position feature, real positions at inference (leak) | 0.630 | 0.798 |

Position correction helps XGBoost (+0.048) but not DCN-v2 on this synthetic log (−0.028): it is not a free win. Clamp-to-1 stays the default because it is the principled choice (serving has no display position), and the ablation is reported openly. See also `outputs/plots/feature_importance.png`, `price_alignment_distribution.png`, `popularity_bias_curve.png`, `dcn_training_curves.png`.

### Serving latency (cold retrieval, mean ms, 60 test queries, GPU)

| Model | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Total mean | Total p95 |
|---|---|---|---|---|---|---|
| Popularity | 16.9 | 1.7 | 0.0 | 0.9 | 19.5 | 24.6 |
| LightGBM | 27.2 | 2.7 | 0.3 | 3.2 | 33.3 | 39.4 |
| XGBoost | 26.5 | 2.5 | 0.8 | 2.8 | 32.6 | 37.7 |
| DCN-v2 | 17.7 | 1.9 | 3.7 | 1.1 | 24.4 | 29.7 |
| Ensemble | 26.1 | 2.6 | 6.8 | 3.0 | 38.5 | 46.4 |

Stage 1 dominates because every request is cold (query encoding + BM25 over 15k items); a warm query needs about 3 ms. Detail: `outputs/metrics/latency_benchmarks.json`.

## End-to-end flows (Tab 6)

Four scenarios × two real held-out test queries each, replayed through the live funnel (DCN-v2, MMR 0.3, top-10). Relevance is judged by the simulator's noise-free hidden relevance for **any** catalog item (relevant = P(rel) ≥ 0.30), so stage metrics are comparable with the popularity baseline on the *same* 500-candidate pool. Generate with `python scripts/run_flows.py` (also runs at the end of the pipeline) → `outputs/metrics/flows.json`.

```mermaid
flowchart LR
    TQ["Held-out test query<br/>+ user + session clicks"] --> S1["S1 Retrieval<br/>relevant share of pool<br/>intent-category precision"]
    S1 --> S2["S2 Features<br/>mean price/AOV · share in 0.7-1.4x AOV<br/>session similarity"]
    S2 --> S3["S3 LTR<br/>NDCG@10 per model<br/>precision@50 vs popularity"]
    S3 --> S4["S4 Guardrails + MMR<br/>precision@10 · true relevance<br/>price error · dropped items"]
    S4 --> OV["Overall flow metrics<br/>+ latency per stage"]
```

| Flow | Story |
|---|---|
| A | **Budget hunter**: popular items are too expensive; the ranker should pull prices toward AOV |
| B | **Luxury buyer**: cheap bestsellers are wrong; surface premium items near AOV |
| C | **Mid-session intent drift**: shopper browsed another category, then searched a new one; query features must beat stale session history |
| D | **Deal seeker**: discounted items should rise for high discount-affinity users, within stock/margin guardrails |

### Per-example metrics

| Ex. | Query | User | Session clicks | S1: relevant in pool vs catalog base rate | S2: mean price/AOV | S3: NDCG@10 pop → DCN-v2 | S3: precision@50 pop → DCN-v2 | S4: precision@10 pop → final | S4: price err pop → final | Total ms |
|---|---|---|---|---|---|---|---|---|---|---|
| A1 | Glyph eyewear | budget_hunter (AOV $41) | 4 | 20% vs 5.6% | 7.57 | 0.18 → 0.72 | 16% → 98% | 10% → 90% | 2.22 → 0.36 | 323 |
| A2 | lightweight treadmill | budget_hunter (AOV $68) | 1 | 28% vs 3.1% | 1.72 | 0.27 → 0.76 | 40% → 92% | 40% → 80% | 0.49 → 0.12 | 42 |
| B1 | Ember watch | luxury_buyer (AOV $694) | 1 | 12% vs 2.3% | 0.40 | 0.14 → 0.56 | 6% → 70% | 0% → 70% | 1.03 → 0.29 | 28 |
| B2 | skillet | luxury_buyer (AOV $625) | 3 | 28% vs 2.9% | 0.13 | 0.08 → 0.66 | 40% → 82% | 30% → 90% | 2.40 → 1.34 | 34 |
| C1 | eco rucksack | deal_seeker (AOV $127) | 4 (drift) | 68% vs 6.2% | 0.69 | 0.16 → 0.69 | 74% → 98% | 70% → 100% | 0.92 → 0.15 | 22 |
| C2 | boots | luxury_buyer (AOV $526) | 3 (drift) | 52% vs 5.3% | 0.20 | 0.28 → 0.64 | 58% → 96% | 80% → 100% | 1.88 → 0.97 | 33 |
| D1 | smartphone | deal_seeker (AOV $94) | 3 | 47% vs 3.9% | 4.93 | 0.39 → 0.90 | 56% → 96% | 60% → 100% | 1.68 → 0.49 | 25 |
| D2 | Cobalt backpack | deal_seeker (AOV $196) | 4 | 19% vs 6.2% | 1.07 | 0.22 → 0.75 | 18% → 88% | 10% → 100% | 0.76 → 0.74 | 27 |

(A1's 323 ms includes one-time warm-up.)

### Stage-level metrics by flow (mean of the two examples)

| Metric | Flow A | Flow B | Flow C | Flow D | All 8 |
|---|---|---|---|---|---|
| S1 relevant share of 500-pool | 24% | 20% | 60% | 33% | 34% |
| S1 catalog base rate | 4.4% | 2.6% | 5.7% | 5.1% | 4.4% |
| S2 mean price / AOV (pool) | 4.64 | 0.27 | 0.45 | 3.00 | 2.09 |
| S2 share within 0.7-1.4× AOV | 22% | 12% | 15% | 8% | 14% |
| S3 precision@50, popularity order | 28% | 23% | 66% | 37% | 38% |
| S3 precision@50, DCN-v2 | 95% | 76% | 97% | 92% | 90% |
| S4 precision@10, popularity | 25% | 15% | 75% | 35% | 38% |
| S4 precision@10, final | 85% | 80% | 100% | 100% | 91% |
| S4 price-align err, popularity | 1.36 | 1.72 | 1.40 | 1.22 | 1.42 |
| S4 price-align err, final | 0.24 | 0.82 | 0.56 | 0.61 | 0.56 |
| Latency S1 / S2 / S3 / S4 (ms) | 153 / 11 / 16 / 2 | 23 / 2 / 4 / 2 | 20 / 1 / 4 / 2 | 19 / 1 / 4 / 2 | 54 / 4 / 7 / 2 |

### Model comparison across flows (NDCG@10 true on each flow's logged impressions, mean of 2 examples)

| Model | Flow A | Flow B | Flow C | Flow D | Overall (8) | Δ vs popularity |
|---|---|---|---|---|---|---|
| Popularity | 0.23 | 0.11 | 0.22 | 0.30 | 0.22 | - |
| Hybrid (RRF) | 0.26 | 0.26 | 0.32 | 0.37 | 0.30 | +0.09 |
| LightGBM | 0.49 | 0.67 | 0.73 | 0.87 | 0.69 | +0.47 |
| XGBoost | 0.51 | 0.64 | 0.69 | 0.74 | 0.65 | +0.43 |
| DCN-v2 | **0.74** | 0.61 | 0.67 | 0.83 | 0.71 | +0.49 |
| Ensemble | 0.63 | **0.71** | **0.77** | **0.89** | **0.75** | +0.54 |

The ranking is consistent with the overall table (Ensemble > DCN-v2 > LightGBM > XGBoost >> hybrid > popularity), but per-flow winners vary because each flow has only two queries: DCN-v2 leads the budget-hunter flow, while the Ensemble is the most robust across the other three. Treat per-flow values as illustrations, and the 3.7k-query table as the benchmark.

**Reading the stages:** Stage 1 lifts relevant-item density from a ~4% catalog base rate to ~34% of the pool (retrieval is lexical/semantic, so it cannot see price or session taste); Stage 3 is where personalization happens (precision@50 from 38% under popularity ordering to 90%); Stage 4 keeps that gain after stock/margin filtering and MMR (precision@10 38% → 91%) while repairing price alignment (1.42 → 0.56).
**Overall (8 examples, mean):** precision@10 38% → 91%, price-alignment error 1.42 → 0.56, NDCG@10 0.22 → 0.71.

## Streamlit screenshots
Captured headlessly by `python scripts/verify_e2e.py` into `outputs/screenshots/`. Tabs: 1 Live Search Simulator · 2 Funnel Inspector · 3 Benchmarks & Debiasing · 4 Features & Position Bias · 5 Pipeline & API Playground · 6 End-to-End Flows.

| | |
|---|---|
| ![Tab 1](outputs/screenshots/tab1.png) | ![Tab 2](outputs/screenshots/tab2.png) |
| ![Tab 3](outputs/screenshots/tab3.png) | ![Tab 4](outputs/screenshots/tab4.png) |
| ![Tab 5](outputs/screenshots/tab5.png) | ![Flow A](outputs/screenshots/tab6_flowA.png) |
| ![Flow B](outputs/screenshots/tab6_flowB.png) | ![Flow C](outputs/screenshots/tab6_flowC.png) |
| ![Flow D](outputs/screenshots/tab6_flowD.png) | |

## Design notes
- **Data**: 15k items (Pareto popularity, $10-800), 5k users in 5 personas, 25k queries with 50-100 impressions each (1.87M rows; click 4.1%, add-to-cart 1.7%, purchase 0.9%). Graded labels 0-3. 30% of sessions drift intent mid-session.
- **Features** use one code path for training and serving; `debiased_ctr` divides clicks by summed examination propensity (IPS-style).
- **Position bias**: `display_position` is a model input in training (XGB/LGBM column, DCN embedding) and is **clamped to 1 at inference**.
- **GPU use**: sentence-transformers FP16 on CUDA; dense retrieval as a PyTorch CUDA matmul (FAISS optional); XGBoost `device=cuda`; DCN-v2 AMP. LightGBM tries `device=gpu` and falls back to multi-core CPU: **on this machine the installed wheel has no GPU tree learner, so it ran on CPU** (logged and reported in `/health`).

## Outputs
`outputs/models/` (`xgb_ranker.json`, `lgbm_ranker.txt`, `dcn_v2.pt`, `feature_scaler.joblib`, `hybrid_index/`) · `outputs/metrics/` (`model_comparison.{json,csv}`, `latency_benchmarks.json`, `position_ablation.json`, `feature_importance.json`, `dcn_history.json`, `flows.json`) · `outputs/plots/` (`ndcg_comparison`, `popularity_bias_curve`, `dcn_training_curves`, `feature_importance`, `price_alignment_distribution`) · `outputs/screenshots/` · `outputs/logs/` (`pipeline.log`, `api.log`). Data/models/logs are git-ignored; regenerate with the pipeline.

## API
`GET /health` · `POST /api/v1/retrieve` · `POST /api/v1/rank` · `POST /api/v1/compare` · `GET /api/v1/metrics` (+ helpers `/api/v1/users`, `/api/v1/items`). All responses carry `X-Inference-Time-Ms`.
```bash
curl -s localhost:5000/api/v1/rank -H 'Content-Type: application/json' \
  -d '{"query":"running shoes","user_id":7,"session_clicked_item_ids":[120,431],"model_type":"dcn_v2","diversity_lambda":0.3,"top_k":10}'
```

## Presentation
`presentation/Personalized_LTR_Platform_Deck.pptx` (and `.pdf`): 44 slides covering the end-to-end flow, every model, overall / flow-level / stage-level metrics, the Streamlit story, appendix, glossary and abbreviations. See `presentation/README.md`.

## Known limitations
Synthetic data only, so gains are an upper bound until validated on real logs and A/B tests; offline candidates are the logged impressions while serving uses the 500-candidate retriever pool (mild train/serve shift); personalised exposure Gini remains above plain hybrid retrieval; position correction is not a free win for DCN-v2; LightGBM ran on CPU here; the UI loads the engine in-process and uses the HTTP API only in the Tab 5 playground.
