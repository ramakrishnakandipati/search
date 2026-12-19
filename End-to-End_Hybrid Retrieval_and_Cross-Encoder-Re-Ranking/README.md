# Hybrid Retrieval + Cross-Encoder Re-Ranking Engine (GPU)

A 3-stage enterprise search pipeline: **BM25 || BGE dense -> RRF fusion (with dynamic bypass) -> FP16 Cross-Encoder -> optional LightGBM business LTR**. It ships with a Flask API, a 6-tab Streamlit workbench, ONNX Runtime export, a local Qwen3-VL integration (synthetic data, query rewriting, LLM-as-a-Judge) and a 97-slide presentation deck (`presentation/`).

## Contents
1. [Overview and headline results](#1-overview-and-headline-results)
2. [Architecture](#2-architecture) - system view, offline build, online request lifecycle, candidate funnel
3. [Stage-by-stage flows](#3-stage-by-stage-flows) - one diagram and step list per stage
4. [Metrics](#4-metrics) - definitions, overall, by query type, latency, stage and flow level
5. [Model comparison](#5-model-comparison) - every model, with explanation and trade-offs
6. [Quickstart](#quickstart) - [Artifacts](#artifacts-outputs) - [CUDA / FAISS](#cuda--faiss-notes) - [Qwen3](#local-qwen3-configuration) - [API](#api-port-5070-swagger-at-apidocs)
7. [End-to-end flows A-H](#end-to-end-flows-1000-docs-100-eval-queries) - 2 worked examples each, stage and flow metrics
8. [Streamlit workbench, deck, design notes](#streamlit-tabs)

---

## 1. Overview and headline results

**The problem.** Lexical search (BM25) is unbeatable on part numbers but blind to meaning ("silent cordless keypad" shares no words with "quiet wireless keyboard"). Dense embeddings handle meaning but blur near-identical strings (`MN-6464-PRO` vs `MN-8471-PRO`) and cannot read a query and a document *together*. A Cross-Encoder can, but is too slow to run over a whole catalog. The pipeline therefore spends compute progressively: cheap retrievers over everything, a cheap fusion, an expensive re-ranker over only 20 documents.

| Stage | Component | Sees | Job | Median cost |
|---|---|---|---|---|
| 0 | Pre-filter | whole catalog | Drop ineligible items (stock, price, category, brand) | ~0 ms |
| 1a | BM25 (rank-bm25) | whole catalog | Exact tokens, SKUs, rare terms | 4.5 ms |
| 1b | BGE-large-en-v1.5 FP16 + FAISS | whole catalog | Meaning, synonyms | 17.6 ms |
| 2 | RRF (k=60) + dynamic bypass | ~118 candidates | Merge two rankings; skip Stage 3 when the answer is certain | 0.12 ms |
| 3 | Cross-Encoder `bge-reranker-v2-m3` FP16 | top 20 | Joint query-document relevance | 30.6 ms |
| 3b | LightGBM LambdaMART (optional) | top 20 | Blend relevance with CTR / CVR / margin | 2.6 ms |

### Measured results (1000 docs, 100 queries, RTX 3090, `bge-reranker-v2-m3`)

| Strategy | Recall@20 | Recall@100 | MRR@10 | NDCG@10 | Biz-NDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| BM25 | 0.683 | 0.937 | 0.731 | 0.720 | 0.661 | 4.5 | 5.5 |
| Dense (BGE-large) | 0.763 | 0.996 | 0.868 | 0.837 | 0.764 | 17.6 | 23.3 |
| Hybrid RRF | 0.764 | 0.995 | 0.852 | 0.817 | 0.744 | 17.7 | 23.4 |
| Hybrid + CE | 0.764 | 0.995 | 0.931 | 0.901 | 0.830 | 48.4 | 56.8 |
| Hybrid + CE (dynamic bypass) | 0.764 | 0.995 | 0.941 | 0.908 | 0.838 | 46.8 | 56.1 |
| Hybrid + CE + LTR | 0.764 | 0.995 | 0.907 | 0.886 | 0.855 | 50.9 | 59.7 |

How to read this honestly:
* On this synthetic corpus **Dense alone beats RRF on NDCG@10** (0.837 vs 0.817); RRF's value here is recall robustness (it repairs BM25's misses) rather than top-10 precision. The Cross-Encoder then adds about +0.08 NDCG@10.
* Recall@20 is capped because the Cross-Encoder only re-orders the Stage-2 top-K: reranked lists keep the RRF tail so Recall@100 is unchanged.
* **LTR trades pure relevance for business value** (NDCG -0.015, Biz-NDCG +0.025). CTR/CVR/margin are **synthetic**, so Biz-NDCG measures what the ranker was trained to do, not real revenue.
* Bypass rate was 25% (exact-SKU queries; exact matches are pinned to rank 1).
* ONNX (FP32, CUDA EP) was **slower** than PyTorch FP16 (batch 20: 34.9 vs 17.9 ms). The FP16 ONNX graph had inconsistent types, so the exporter validates it and falls back to FP32. Logit parity: max abs diff 0.006.
* Ground truth is synthetic (attribute-matching rules), so absolute numbers do not transfer to real catalogs. If the local LLM is online during generation, ~15 semantic queries are paraphrased, so the dataset is then not bit-reproducible.

---

## 2. Architecture

### 2.1 System view

```mermaid
flowchart TB
  subgraph Surfaces
    API[Flask REST API<br/>port 5070 + Swagger]
    UI[Streamlit workbench<br/>port 8560, 6 tabs]
    CLI[scripts/*.py]
  end
  subgraph Engine["SearchEngine (src/pipeline.py) - loaded once, thread-safe"]
    PF[Pre-filter mask]
    S1["Stage 1 retrievers<br/>BM25 and BGE+FAISS in parallel"]
    S2[Stage 2 RRF + bypass]
    S3[Stage 3 Cross-Encoder<br/>PyTorch FP16 / ONNX RT]
    S3B[Stage 3b LightGBM LTR]
    PF --> S1 --> S2 --> S3 --> S3B
  end
  subgraph Art["outputs/models + outputs/data"]
    A1[bm25.pkl]
    A2[dense.faiss]
    A3[docstore.parquet]
    A4[lgbm_meta_ranker.txt]
    A5[cross_encoder.onnx]
  end
  LLM[(Local Qwen3-VL<br/>OpenAI-compatible)]
  API --> Engine
  UI --> Engine
  UI -. API mode .-> API
  CLI --> Engine
  Art --> Engine
  LLM -. rewrite / generate / judge .-> Engine
```

All surfaces share one config (`configs/config.yaml`) and one engine class, so the API, UI and batch benchmark exercise identical code paths.

**Step-by-step: what each layer does**
1. **Surfaces** accept a request (REST JSON, a Streamlit widget, or a CLI call) and translate it to one `SearchEngine.search()` / `compare()` call.
2. **SearchEngine** owns the loaded indexes and models. It is created once (the first request pays the model load, several seconds) and guarded by a lock around GPU work.
3. **Artifacts** are files produced by the offline build and read at startup; the engine never recomputes embeddings for documents online.
4. **Qwen3-VL** is optional and out of the hot path: it rewrites queries (if enabled), generates synthetic data and audits rankings. When unreachable, deterministic fallbacks keep everything runnable.

### 2.2 Offline build (`scripts/run_end_to_end.py`, ~2 min for 1000 docs / 100 queries)

```mermaid
flowchart LR
  G[1 Generate catalog<br/>+ graded qrels] --> I[2 Build BM25 + FAISS<br/>+ docstore]
  I --> T[3 Train LTR on<br/>disjoint queries]
  I --> X[4 Export ONNX<br/>+ parity check]
  T --> E[5 Ablation +<br/>latency benchmark]
  X --> E
  E --> F[6 Flows A-H<br/>+ plots]
  F --> O[outputs/metrics, plots]
```

1. **Generate** a deterministic multi-category catalog (8 categories, SKU families with near-miss siblings) and four query types with graded relevance 0/1/3. Qwen3 paraphrases a few queries if online.
2. **Index**: SKU-preserving tokenizer -> `BM25Okapi`; BGE-large FP16 embeddings (L2-normalised) -> FAISS; metadata -> `docstore.parquet`.
3. **Train LTR**: for each training query, score the Stage-2 top-20 with the Cross-Encoder, build 10 features, fit LambdaMART grouped by query. Training queries use a different seed and disjoint text from evaluation queries (no leakage).
4. **Export ONNX** with dynamic batch/sequence axes; validate that ONNX Runtime can load it, compare logits with PyTorch; fall back from FP16 to FP32 if the graph is invalid.
5. **Evaluate** six strategies on every query: Recall@20/100, MRR@10, NDCG@10, Biz-NDCG@10, plus per-stage p50/p95/p99 latency.
6. **Flows and plots**: eight flows with stage/flow metrics and worked examples; four 200-dpi plots.

### 2.3 Online request lifecycle

```mermaid
sequenceDiagram
  participant C as Client
  participant E as SearchEngine
  participant B as BM25
  participant D as Dense+FAISS
  participant R as RRF + bypass
  participant X as Cross-Encoder
  participant L as LTR
  C->>E: query + filters + options
  E->>E: optional Qwen3 rewrite, build allow-mask
  par Stage 1 in parallel
    E->>B: masked scores, top-N
    E->>D: embed query, search, top-N
  end
  B-->>R: ranking 1
  D-->>R: ranking 2
  R->>R: fuse, dedupe, bypass check
  alt bypass (exact SKU or large margin)
    R-->>C: pinned / fused top-K
  else re-rank
    R->>X: top-20 (query, doc) pairs
    X-->>L: logits + probabilities
    L-->>C: final top-K + telemetry
  end
```

### 2.4 The candidate funnel

| Step | Candidates | Detail |
|---|---|---|
| Catalog | 1,000 | Title + description indexed |
| After pre-filter | <= catalog | Applied as a boolean mask before scoring |
| Stage 1 output | <= 100 + 100 | BM25 top-N and dense top-N (N = `stage1_top_n`) |
| Stage 2 output | ~118 unique -> **20** | RRF merges and dedupes; `stage2_top_k` goes to Stage 3 |
| Stage 3 output | 20 scored | Logits + sigmoid probability (25% of eval queries bypass) |
| Final | 10 | `final_top_k`, with scores, rank deltas and latency breakdown |

Why it works: Recall@100 of the pool is 99.5%, so almost every relevant document is already inside it; the re-ranker only has to *order* 20 documents. The 568 M-parameter model never sees more than 20 documents per query.

---

## 3. Stage-by-stage flows

### Stage 0 - Data and tokenizer

```mermaid
flowchart LR
  A[Attribute rules<br/>category, brand, specs] --> B[Catalog 1000 docs<br/>SKU families]
  B --> C[Query generator<br/>4 types]
  C --> D[Graded qrels 0/1/3]
  T[RTX-5090-OC] --> K[rtx-5090-oc + rtx + 5090 + oc]
```
1. Products get SKU, brand, price, stock, CTR, CVR, margin and attribute phrases in the description.
2. SKUs come in families (same number, different suffix) so near-miss distractors exist.
3. Queries: `exact_sku`, `semantic` (synonyms), `multi_constraint` (adds a price cap), `hard_negative` (3 attributes must match). Grades: 3 = all attributes (and price) match, 1 = off by one attribute, 0 = unrelated.
4. The tokenizer emits the whole SKU **and** its parts, so an exact part number matches one rare token (high IDF) while sibling SKUs still match the parts, but score lower.

### Stage 0b - Metadata pre-filter

```mermaid
flowchart LR
  F[filters: category, brand,<br/>in_stock, max_price] --> M[Boolean allow-mask<br/>over docstore]
  M --> B[BM25 scores masked to -inf]
  M --> D[FAISS over-fetch until<br/>k eligible hits]
  B --> OUT[only eligible docs reach RRF / CE]
  D --> OUT
```
1. Build a boolean mask over the docstore from the request filters (validated; wrong types return HTTP 400).
2. BM25: scores of masked docs are set to -inf. FAISS cannot filter natively on HNSW, so the search over-fetches (4x then widening) until k eligible hits are found, deterministic and unit-tested.
3. Result: out-of-stock or over-budget items never consume GPU time.

### Stage 1a - BM25 (lexical)

```mermaid
flowchart LR
  Q[query] --> T[SKU-preserving tokenizer] --> S[BM25Okapi scoring] --> M[apply mask] --> TOP[top-N + rank]
```
`score(d,q) = sum_t IDF(t) * tf*(k1+1) / (tf + k1*(1 - b + b*|d|/avgdl))` rewards rare terms. Best at identifiers (NDCG@10 1.000 on exact SKUs), weakest at meaning (0.626 on semantic queries). 4.5 ms p50 on CPU.

### Stage 1b - Dense retrieval (BGE-large + FAISS)

```mermaid
flowchart LR
  Q[query + BGE instruction prefix] --> E[BGE-large FP16<br/>1024-d, L2-normalised] --> F[FAISS inner product<br/>GPU flat or CPU HNSW M=32] --> TOP[top-N + rank]
```
1. Documents are embedded once offline; only the query is embedded online (instruction prefix "Represent this sentence for searching relevant passages: ").
2. Inner product of unit vectors = cosine similarity.
3. Strong at synonyms and vocabulary gaps (Recall@100 0.996), weaker at near-identical strings (exact SKU NDCG 0.951). 17.6 ms p50 here (GPU embedding + CPU HNSW).

### Stage 2 - Reciprocal Rank Fusion

```mermaid
flowchart LR
  R1[BM25 ranking] --> F["RRF(d) = sum 1/(60 + rank)"]
  R2[Dense ranking] --> F
  F --> D[dedupe, tie-break by doc id] --> TOP[top stage2_top_k]
```
Worked example: doc X is BM25 #3 and dense #1 -> 1/63 + 1/61 = 0.0323; doc Y is BM25 #1 only -> 1/61 = 0.0164. Being found by both retrievers beats a single #1. It merges **ranks, not scores**, so BM25 (~35) and cosine (~0.65) need no calibration. Cost 0.12 ms. Output ordering is deterministic and invariant to the order of the input lists (tested).

### Stage 2b - Dynamic bypass

```mermaid
flowchart LR
  F[fused list] --> Q1{"exact SKU<br/>in docstore?"}
  Q1 -- yes --> P[pin SKU docs to #1, skip CE]
  Q1 -- no --> Q2{"top1 - top2 above<br/>0.005?"}
  Q2 -- yes --> S[skip CE, return fused order]
  Q2 -- no --> CE[run Cross-Encoder]
```
Exact-SKU queries are already solved by lexical matching, so the 30 ms Cross-Encoder adds only risk. Result: bypass rate 25%, MRR@10 0.931 -> 0.941, NDCG@10 0.901 -> 0.908, p50 -1.6 ms. Telemetry carries `stage3_bypassed` and the reason. The margin rule rarely fires at k=60 because RRF gaps are tiny; tune `bypass_margin_threshold` on real traffic.

### Stage 3 - Cross-Encoder re-ranking

```mermaid
flowchart LR
  P["top-20 (query, doc) pairs"] --> TK[joint tokenization, max 256] --> M[bge-reranker-v2-m3 FP16<br/>length-sorted batches] --> L[raw logit] --> S[sigmoid -> probability]
```
1. Each (query, document) pair is encoded **together**, so the model sees both texts at once: it distinguishes "144Hz" from "60Hz" and honours negation, which embeddings blur.
2. Length-sorted batching minimises padding; `torch.inference_mode()`, FP16 on CUDA.
3. Logits order the results; the sigmoid probability is human-readable confidence.
4. Gain over RRF: NDCG@10 +0.083, MRR@10 +0.079 (largest on multi-constraint +0.15 and hard negatives +0.09). Median 30.6 ms for 20 pairs.
5. Fallback chain if the model can't load: `bge-reranker-large` -> `ms-marco-MiniLM-L-6-v2`.

### Stage 3 (alt) - ONNX Runtime path

```mermaid
flowchart LR
  PT[PyTorch model] --> EX[export opset 17<br/>dynamic batch + seq axes] --> V{ORT loads?}
  V -- FP16 graph invalid --> FP32[export FP32]
  V -- ok --> ONNX[cross_encoder.onnx + .data]
  FP32 --> ONNX --> RUN[ONNX Runtime CUDA / CPU EP] --> PAR[logit parity check]
```
Max |delta logit| 0.006 vs PyTorch; top-1 agreement 100%. Throughput is **lower** here (batch 20: 574 vs 1118 pairs/s) because the valid graph is FP32 while PyTorch runs FP16; ONNX is useful where PyTorch cannot be deployed. Models over 2 GB are stored as `.onnx` + one `.onnx.data` file.

### Stage 3b - LightGBM business meta-ranker

```mermaid
flowchart LR
  C[top-20 + CE scores] --> FE[10 features] --> L[LambdaMART<br/>200 trees, grouped by query] --> B[final score] --> R[re-sorted top-K]
```
Features: `ce_logit, ce_prob, rrf_score, bm25_rank_inv, dense_rank_inv, exact_sku_match, ctr_30d, cvr_30d, profit_margin, price_ratio_to_query_avg`. Feature gain: `ce_prob` 0.29, `ce_logit` 0.23, `rrf_score` 0.15; business features 0.03-0.08 each. Labels: graded relevance x2, +1 for perfect matches with above-median business value. Cost 2.6 ms. Effect: NDCG@10 -0.014, **Biz-NDCG +0.025**.

### Qwen3-VL workflows (local LLM, off the hot path)

```mermaid
flowchart LR
  subgraph Qwen3
    G[1 Generate products + hard negatives]
    W[2 Query rewrite / expansion]
    J[3 LLM-as-a-Judge 0-3 + rationale]
  end
  G --> DATA[(catalog / qrels)]
  W --> S1[Stage 1 query]
  J --> AUD[audit of RRF vs CE top-5]
```
1. **Generator** writes products and hard-negative distractors as JSON (offline: deterministic template generator).
2. **Rewriter** adds synonyms before Stage 1 (offline: synonym map). Measured: NDCG@10 +0.005 but p50 +193 ms (flow E), so it is optional.
3. **Judge** grades the top-5 of RRF and of the Cross-Encoder 0-3 with one-line rationale: mean grade 1.72 -> 2.22, agreement with ground truth 94%.
4. Calls use exponential backoff and a cached reachability probe (an offline server costs one timeout, not one per query); every response carries a `source` field.

---

## 4. Metrics

### 4.1 Definitions

| Metric | Definition | Notes |
|---|---|---|
| Recall@K | relevant items in top-K / all relevant | relevant = qrel grade >= 2 |
| MRR@10 | mean of 1/rank of first relevant item (0 if none in top-10) | rewards one good answer early |
| NDCG@10 | DCG / ideal DCG, gain = 2^grade - 1, discount 1/log2(rank+1) | uses graded 0/1/3 |
| Biz-NDCG@10 | NDCG with each item's gain x (1 + business score) | business score = percentile of margin and CTR x CVR (synthetic) |
| p50 / p95 / p99 | percentiles of per-query wall time | warm-up excluded, one request at a time |
| Bypass rate | share of queries that skip Stage 3 | |

### 4.2 Overall (all 100 queries) - see table in section 1

Stage deltas: BM25 -> Dense **+0.117** NDCG; Dense -> RRF **-0.020**; RRF -> +CE **+0.083**; +CE -> +bypass **+0.007**; +CE -> +LTR **-0.014** NDCG but **+0.025** Biz-NDCG.

### 4.3 NDCG@10 by query type (flow-level view of A-D)

| Strategy | A Exact SKU | B Semantic | C Multi-constraint | D Hard negative |
|---|---|---|---|---|
| BM25 | **1.000** | 0.626 | 0.579 | 0.674 |
| Dense | 0.951 | 0.894 | 0.753 | 0.750 |
| Hybrid RRF | 0.984 | 0.801 | 0.735 | 0.750 |
| Hybrid + CE | 0.969 | **0.911** | 0.886 | **0.836** |
| Hybrid + CE (bypass) | 0.999 | 0.911 | 0.886 | 0.836 |
| Hybrid + CE + LTR | 0.998 | 0.882 | 0.866 | 0.800 |

Reading: lexical wins identifiers; dense wins vocabulary gaps; the Cross-Encoder wins wherever attributes interact (C, D); bypass makes A safe.

### 4.4 Stage-level latency (p50 / p95 / p99 ms)

| Stage | p50 | p95 | p99 | Share of hybrid+CE p50 |
|---|---|---|---|---|
| 1a BM25 | 4.51 | 5.46 | 6.54 | parallel with 1b |
| 1b Dense | 17.56 | 23.30 | 32.66 | 36% |
| 2 RRF | 0.12 | 0.15 | 0.17 | <1% |
| 3 Cross-Encoder | 30.56 | 36.88 | 39.28 | 63% |
| 3b LTR | 2.63 | 3.21 | 3.48 | - |
| End-to-end hybrid + CE + LTR | 50.9 | 59.7 | 71.2 | - |

Stage 1 runs BM25 and dense in parallel, so its wall time is the max of the two, not the sum.

### 4.5 Stage-level and flow-level metrics
Stage-level (NDCG@10 / MRR@10 after each stage, per flow cohort) and flow-level metrics (recall, MRR, NDCG, Biz-NDCG, bypass rate, p50/p95, gain vs RRF) for flows A-H are generated from `outputs/metrics/flows_report.json` in [section 7](#end-to-end-flows-1000-docs-100-eval-queries). Summary:

| Flow | Cohort | Production-path NDCG@10 | Gain vs RRF | Bypass | e2e p50 |
|---|---|---|---|---|---|
| A Exact SKU | 25 | 0.999 | +0.015 | 100% | 61 ms |
| B Semantic | 25 | 0.911 | +0.110 | 0% | 73 ms |
| C Multi-constraint + filter | 25 | 0.886 | +0.151 | 0% | 62 ms |
| D Hard negative | 25 | 0.836 | +0.086 | 0% | 60 ms |
| F Business LTR | 100 | 0.886 (Biz 0.855) | +0.069 | 25% | 62 ms |
| E Qwen3 expansion | 25 | 0.903 (delta +0.005) | - | - | 61 -> 254 ms |
| G LLM judge | 12 | judge grade 1.72 -> 2.22, agreement 94.2% | - | - | - |
| H ONNX | 20 | top-1 agreement 100% | - | - | ONNX 0.57x speed |

(Flow latencies are slightly higher than section 1 because flows run with extra instrumentation.)

---

## 5. Model comparison

All rows are measured on identical queries and candidates (`python scripts/compare_models.py` -> `outputs/metrics/model_comparison.json`).

### 5.1 Model catalog

| Model / component | Stage | Kind | Size | Runs on | Role |
|---|---|---|---|---|---|
| BM25Okapi (rank-bm25) | 1a | lexical | index only | CPU | exact tokens, SKUs |
| BAAI/bge-large-en-v1.5 | 1b | bi-encoder | 335 M, 1024-d | GPU FP16 | semantic retrieval |
| FAISS HNSW / GPU flat | 1b | ANN index | graph over vectors | CPU (GPU if faiss-gpu) | nearest neighbours |
| RRF (k=60) | 2 | rank fusion | no params | CPU | merge BM25 + dense |
| BAAI/bge-reranker-v2-m3 | 3 | cross-encoder | 568 M | GPU FP16 / ONNX | re-rank top-20 (default) |
| LightGBM LambdaMART | 3b | learning-to-rank | 200 trees | CPU | business blend |
| qwen3-vl-30b-a3b-instruct | LLM | MoE LLM, 30 B (3 B active) | | local server | generate, rewrite, judge |

### 5.2 Cross-Encoder candidates (same RRF top-20)

| Re-ranker | NDCG@10 | MRR@10 | Biz-NDCG | Params | p50 / 20 pairs | VRAM | A | B | C | D |
|---|---|---|---|---|---|---|---|---|---|---|
| none (RRF only) | 0.817 | 0.852 | 0.744 | - | - | - | 0.984 | 0.801 | 0.735 | 0.750 |
| ms-marco-MiniLM-L-6-v2 | 0.864 | 0.882 | 0.793 | 23 M | 7.6 ms | 0.06 GB | **0.998** | 0.832 | 0.805 | 0.821 |
| bge-reranker-large | 0.887 | 0.890 | 0.813 | 560 M | 16.8 ms | 1.07 GB | 0.968 | 0.910 | 0.868 | 0.802 |
| **bge-reranker-v2-m3 (default)** | **0.901** | **0.931** | **0.830** | 568 M | 16.7 ms | 1.09 GB | 0.969 | **0.911** | **0.886** | **0.837** |

* v2-m3 is the quality leader on every attribute-heavy type, and has the best MRR (0.931), i.e. the right item first.
* MiniLM is 2.2x faster at 0.037 lower NDCG@10: the "fast first run" option, and as good on exact SKUs (where the lexical rank already carries the answer).
* bge-reranker-large sits between them in quality at v2-m3's cost; its role is the automatic fallback.
* (Micro-benchmark latency here is the model alone; the 30.6 ms in section 4.4 includes tokenization and pipeline overhead.)

### 5.3 Bi-encoder candidates

| Model | Dim | Params | Dense NDCG@10 | Hybrid NDCG@10 | Dense Recall@100 | Query p50 | Index build | VRAM |
|---|---|---|---|---|---|---|---|---|
| **bge-large-en-v1.5 (default)** | 1024 | 335 M | **0.837** | 0.817 | 0.996 | 14.0 ms | 0.7 s | 0.79 GB |
| bge-small-en-v1.5 | 384 | 33 M | 0.768 | 0.806 | 0.990 | 7.6 ms | 0.2 s | 0.13 GB |

The small model loses 0.070 dense NDCG@10 but only 0.012 in the hybrid, because BM25 compensates for a weaker embedder; after Cross-Encoder re-ranking the retriever difference matters even less. Spend GPU budget on the Cross-Encoder first.

### 5.4 Strategy comparison across the pipeline

| Strategy | Cost (p50) | Best at | Weak at | Choose when |
|---|---|---|---|---|
| BM25 | 4.5 ms | part numbers | synonyms, attributes | identifier lookups only |
| Dense | 17.6 ms | meaning | near-identical strings | no exact-ID traffic |
| Hybrid RRF | 17.7 ms | recall robustness | top-10 ordering | candidate generation |
| + Cross-Encoder | 48 ms | multi-attribute, hard negatives | cost | quality matters (default) |
| + Dynamic bypass | 47 ms | ID queries, latency | margin rule rarely fires | always on |
| + LTR | 51 ms | revenue-aware order | pure NDCG (-0.014) | business signals are real |

### 5.5 Qwen3-VL versus its offline fallback (same cohorts as flows E and G)

| Workflow | Qwen3-VL (live) | Offline fallback | Reading |
|---|---|---|---|
| Query rewrite NDCG@10 delta | +0.005 | +0.018 | fallback synonym map shares the generator's vocabulary, so its number is optimistic |
| Query rewrite added p50 | +193 ms | +0.02 ms | LLM call dominates |
| Judge agreement with qrels | 94% | 65% (RRF) / 52% (CE) | token-overlap heuristic is a weak grader |
| Judge mean grade RRF -> CE | 1.72 -> 2.22 | 1.35 -> 1.33 | only the LLM judge reproduces the true ordering |

The fallbacks keep every flow runnable without a GPU-hosted LLM; they are a safety net, not a substitute for the judge.

### 5.6 Which model for which job

| Need | Choose | Because |
|---|---|---|
| Max ranking quality | bge-large + BM25 -> RRF -> bge-reranker-v2-m3 | NDCG@10 0.901, MRR 0.931 |
| Tight latency budget | same retrieval + MiniLM-L6 re-ranker | 7.6 vs 16.7 ms, -0.037 NDCG |
| Part-number lookups | BM25 + bypass | exact token; CE adds nothing |
| Revenue-aware ranking | add LightGBM LTR | Biz-NDCG +0.025 for ~2 ms |
| No PyTorch in production | ONNX export | parity within 0.006 logits (slower here) |
| Quality audits at scale | Qwen3 judge | 94% agreement with ground truth |

---

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env                       # set LOCAL_LLM_BASE_URL if not 1234
python scripts/run_end_to_end.py --num-docs 1000 --num-queries 100   # ~2 min incl. first-time model download
python -m pytest -v
python -m src.flows                        # (also run by the script above) writes metrics/flows_report.json
python scripts/render_flows_md.py          # refresh the flows section of this README
python scripts/capture_screenshots.py      # refresh outputs/screenshots/
python -m api.app                          # http://127.0.0.1:5070/apidocs
streamlit run ui/streamlit_app.py --server.port 8560
```

The API default port is 5070 because Chromium-based browsers refuse to open 5060/5061 (reserved SIP ports), which would break Swagger UI.

`run_end_to_end.py` flags: `--skip-onnx`, `--skip-flows`, `--seed`, `--outputs DIR`. Switch rerankers in `configs/config.yaml` (`models.cross_encoder`; `cross-encoder/ms-marco-MiniLM-L-6-v2` is the fast option). If the configured model can't be downloaded, the loader falls back along `cross_encoder_fallbacks` and logs a warning.

## Artifacts (`outputs/`)
`data/` catalog.parquet/.jsonl, qrels.jsonl, ltr_train_qrels.jsonl, llm_judge_log.jsonl · `models/` bm25.pkl, dense.faiss, docstore.parquet, lgbm_meta_ranker.txt, cross_encoder.onnx (+ `.onnx.data`, ~2.2 GB) · `metrics/` eval_metrics.json/.csv, latency_benchmark.json, flows_report.json, verify_apps.json · `screenshots/` Streamlit tabs, flows A-H, Swagger · `plots/` four PNGs · `logs/` pipeline.log, api.log. Every JSON/CSV/parquet write also leaves a timestamped copy in `history/` (plain copies; Windows symlinks need admin).

## CUDA / FAISS notes
* Dense and cross-encoder run in FP16 under `torch.inference_mode()` on CUDA (set `HRE_DTYPE=bf16` for bfloat16).
* FAISS: if `faiss.StandardGpuResources` exists (faiss-gpu on Linux/conda, e.g. `conda install -c pytorch -c nvidia faiss-gpu`), the index is an exact `IndexFlatIP` moved to GPU. Otherwise it is CPU `IndexHNSWFlat` (M=32). **The GPU FAISS path is implemented but was not exercised here: pip has no Windows faiss-gpu wheels, so all measurements above use CPU HNSW.**
* LightGBM trains on CPU by default; set `ltr.device_type: gpu` if your build supports it (falls back automatically).
* Metadata filters build a boolean allow-mask: BM25 scores are masked and FAISS over-fetches until k eligible hits are found, so ineligible items never reach the Cross-Encoder.

## Local Qwen3 configuration
`.env`: `LOCAL_LLM_BASE_URL` (LM Studio `http://127.0.0.1:1234`, Ollama `:11434`, vLLM `:8000`; `/v1` is appended automatically), `LOCAL_LLM_API_KEY=not-needed`, `LOCAL_LLM_MODEL=qwen3-vl-30b-a3b-instruct`. Calls use exponential-backoff retries. If the server is unreachable the client returns nothing and each workflow uses a deterministic fallback (template generator, synonym-expansion rewriter, token-overlap heuristic judge), with `source` fields saying which path ran. Tests force the offline path.

## API (port 5070, Swagger at `/apidocs`)
```bash
curl localhost:5070/health
curl -X POST localhost:5070/api/v1/search -H 'Content-Type: application/json' -d '{
  "query":"quiet mechanical keyboard for macbook pro under 180","stage1_top_n":100,"stage2_top_k":20,"final_top_k":10,"rrf_k":60,
  "filters":{"in_stock":true,"max_price":180.0,"category":null},"use_ltr_meta_ranker":true,"use_onnx":false,
  "enable_dynamic_bypass":true,"enable_llm_query_expansion":false}'
curl -X POST localhost:5070/api/v1/compare  -H 'Content-Type: application/json' -d '{"query":"wireless gaming mouse","final_top_k":5}'
curl -X POST localhost:5070/api/v1/evaluate -H 'Content-Type: application/json' -d '{"num_queries":50,"with_onnx":false}'
curl -X POST localhost:5070/api/v1/index/rebuild -H 'Content-Type: application/json' -d '{"num_docs":500}'
curl -X POST localhost:5070/api/v1/llm/judge -H 'Content-Type: application/json' -d '{"query":"quiet wireless mac keyboard","top_k":5}'
```
Search responses include `bm25_rank, dense_rank, rrf_score, ce_score, ce_prob, ltr_score, final_score, rrf_rank -> final_rank (rank_delta)`, `stage3_bypassed`, and `latency_ms` (`stage1_bm25_ms, stage1_dense_ms, stage2_rrf_ms, stage3_ce_ms, stage3_ltr_ms, total_ms`). `/index/rebuild` and `/evaluate` return 409 if another job is running. The first search after startup is slow (several seconds) while the cross-encoder loads.

<!-- FLOWS:START (generated by scripts/render_flows_md.py) -->

## End-to-end flows (1000 docs, 100 eval queries)

Eight flows exercise the pipeline in different ways. Each has two worked examples taken from the evaluation queries (so every result shows its ground-truth grade 0-3), stage-level metrics measured on that flow's whole query cohort, and flow-level (overall) metrics. Reproduce with `python -m src.flows`; browse them in Streamlit tab 6.

### Overall system metrics (all queries, every stage)

| strategy | recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| BM25 | 0.683 | 0.937 | 0.731 | 0.720 | 0.661 | 4.6 | 5.7 |
| Dense | 0.763 | 0.996 | 0.868 | 0.837 | 0.764 | 28.0 | 30.9 |
| Hybrid RRF | 0.764 | 0.995 | 0.852 | 0.817 | 0.744 | 28.2 | 31.1 |
| Hybrid + CE | 0.764 | 0.995 | 0.931 | 0.901 | 0.830 | 59.5 | 68.1 |
| Hybrid + CE (bypass) | 0.764 | 0.995 | 0.941 | 0.908 | 0.838 | 58.1 | 66.2 |
| Hybrid + CE + LTR | 0.764 | 0.995 | 0.907 | 0.886 | 0.855 | 62.2 | 71.2 |

NDCG@10 by query type:

| strategy | exact_sku | hard_negative | multi_constraint | semantic |
|---|---|---|---|---|
| BM25 | 1.000 | 0.674 | 0.579 | 0.626 |
| Dense | 0.951 | 0.750 | 0.753 | 0.894 |
| Hybrid RRF | 0.984 | 0.750 | 0.735 | 0.801 |
| Hybrid + CE | 0.969 | 0.836 | 0.886 | 0.911 |
| Hybrid + CE + LTR | 0.998 | 0.800 | 0.866 | 0.882 |

![Overall metrics](outputs/screenshots/streamlit_tab6_end_to_end_flows.png)

### Flow A: Exact SKU lookup

A part number is typed verbatim. BM25 matches the intact SKU token, RRF ranks it first and the dynamic bypass skips the GPU Cross-Encoder and pins the exact hit to rank 1.

```mermaid
flowchart LR
  query["Query"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  bypass["Dynamic bypass"]
  results["Results"]
  ce["Stage 3 Cross-Encoder (skipped)"]:::skip
  query --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> bypass
  bypass --> results
  rrf -.-> ce
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | p50 ms | note |
|---|---|---|---|---|---|---|---|
| Stage 1a BM25 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 4.5 | avg 100 candidates |
| Stage 1b Dense | 1.000 | 1.000 | 0.940 | 0.951 | 0.951 | 27.7 | avg 100 candidates |
| Stage 2 RRF | 1.000 | 1.000 | 0.980 | 0.984 | 0.984 | 0.1 | top-20 forwarded to Stage 3 |
| Stage 3 Cross-Encoder | 1.000 | 1.000 | 0.960 | 0.969 | 0.969 | 30.4 | bypass would skip it for 100% of queries |

**Flow-level metrics:**

| recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | bypass rate | e2e p50 ms | e2e p95 ms | queries | ndcg@10 gain vs RRF |
|---|---|---|---|---|---|---|---|---|---|
| 1.000 | 1.000 | 1.000 | 0.999 | 0.999 | 100.0% | 61.1 | 66.6 | 25 | +0.015 |

**Example 1: `MN-6464-PRO`** (type `exact_sku`)

- **Query**: “MN-6464-PRO” (type: exact_sku)
- **Stage 1a BM25** (4.7 ms): 100 candidates; first relevant at rank 1
  - `MN-6464-PRO` grade 3, score 35.3124
  - `MN-8043-PRO` grade 0, score 10.6714
  - `MN-7189-PRO` grade 0, score 10.6714
- **Stage 1b Dense** (27.2 ms): 100 candidates; first relevant at rank 1
  - `MN-6464-PRO` grade 3, score 0.6539
  - `MN-8471-PRO` grade 0, score 0.6339
  - `MN-9071-PRO` grade 0, score 0.6151
- **Stage 2 RRF** (0.14 ms): 140 fused; first relevant at rank 1
  - `MN-6464-PRO` grade 3, score 0.0328
  - `MN-8471-PRO` grade 0, score 0.0308
  - `MN-9071-PRO` grade 0, score 0.0304
- **Dynamic bypass**: BYPASS (exact_sku) -> Cross-Encoder skipped, exact SKU pinned to #1
- **Stage 3 Cross-Encoder** (27.5 ms): 20 pairs scored; first relevant at rank 1 (computed for comparison; production would skip)
  - `MN-6464-PRO` grade 3, score 0.997
  - `MN-6241PRO` grade 0, score 0.3961
  - `MN-4475-PRO` grade 0, score 0.1409
- **Final top-5**: first relevant at rank 1; relevant in top-5: 1
  - `MN-6464-PRO` grade 3
  - `MN-8471-PRO` grade 0
  - `MN-9071-PRO` grade 0

**Example 2: `GP-2479OC`** (type `exact_sku`)

- **Query**: “GP-2479OC” (type: exact_sku)
- **Stage 1a BM25** (4.8 ms): 100 candidates; first relevant at rank 1
  - `GP-2479OC` grade 3, score 26.5672
  - `GP-2479PRO` grade 0, score 12.659
  - `GP-2479B` grade 0, score 11.719
- **Stage 1b Dense** (20.7 ms): 100 candidates; first relevant at rank 1
  - `GP-2479OC` grade 3, score 0.6863
  - `GP-2479PRO` grade 0, score 0.6537
  - `GP-4770OC` grade 0, score 0.6032
- **Stage 2 RRF** (0.119 ms): 146 fused; first relevant at rank 1
  - `GP-2479OC` grade 3, score 0.0328
  - `GP-2479PRO` grade 0, score 0.0323
  - `GP-2479B` grade 0, score 0.0315
- **Dynamic bypass**: BYPASS (exact_sku) -> Cross-Encoder skipped, exact SKU pinned to #1
- **Stage 3 Cross-Encoder** (37.3 ms): 20 pairs scored; first relevant at rank 1 (computed for comparison; production would skip)
  - `GP-2479OC` grade 3, score 0.9974
  - `GP-2479PRO` grade 0, score 0.993
  - `GP-2479B` grade 0, score 0.7385
- **Final top-5**: first relevant at rank 1; relevant in top-5: 1
  - `GP-2479OC` grade 3
  - `GP-2479PRO` grade 0
  - `GP-2479B` grade 0

![Flow A](outputs/screenshots/streamlit_flow_A.png)

### Flow B: Semantic / synonym query

The shopper uses different words than the catalog ('silent cordless keypad'). Dense retrieval bridges the vocabulary gap, RRF merges it with lexical hits and the Cross-Encoder re-orders the top-20.

```mermaid
flowchart LR
  query["Query"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  ce["Stage 3 Cross-Encoder"]
  results["Results"]
  query --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> ce
  ce --> results
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | p50 ms | note |
|---|---|---|---|---|---|---|---|
| Stage 1a BM25 | 0.471 | 0.889 | 0.672 | 0.626 | 0.533 | 4.8 | avg 86 candidates |
| Stage 1b Dense | 0.635 | 1.000 | 0.933 | 0.894 | 0.769 | 28.1 | avg 100 candidates |
| Stage 2 RRF | 0.602 | 0.985 | 0.876 | 0.801 | 0.679 | 0.1 | top-20 forwarded to Stage 3 |
| Stage 3 Cross-Encoder | 0.602 | 0.985 | 0.980 | 0.911 | 0.784 | 38.6 | bypass would skip it for 0% of queries |

**Flow-level metrics:**

| recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | bypass rate | e2e p50 ms | e2e p95 ms | queries | ndcg@10 gain vs RRF |
|---|---|---|---|---|---|---|---|---|---|
| 0.602 | 0.985 | 0.980 | 0.911 | 0.784 | 0.0% | 73.0 | 84.6 | 25 | +0.110 |

**Example 1: `27 inch QHD monitor`** (type `semantic`)

- **Query**: “27 inch QHD monitor” (type: semantic)
- **Stage 1a BM25** (4.0 ms): 100 candidates; first relevant at rank 1
  - `MN-7922` grade 3, score 9.6309
  - `MN-1393A` grade 3, score 9.4729
  - `MN-4919B` grade 3, score 9.4729
- **Stage 1b Dense** (27.7 ms): 100 candidates; first relevant at rank 1
  - `MN-6353-B` grade 3, score 0.7025
  - `MN-7060` grade 1, score 0.6982
  - `MN-1724-OC` grade 3, score 0.6978
- **Stage 2 RRF** (0.105 ms): 114 fused; first relevant at rank 1
  - `MN-7922` grade 3, score 0.0315
  - `MN-5521-A` grade 3, score 0.0299
  - `MN-7922B` grade 3, score 0.0296
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (30.8 ms): 20 pairs scored; first relevant at rank 1
  - `MN-6353-B` grade 3, score 0.9783
  - `MN-6353-MAX` grade 3, score 0.9779
  - `MN-6353-OC` grade 3, score 0.9764
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `MN-6353-B` grade 3
  - `MN-6353-MAX` grade 3
  - `MN-6353-OC` grade 3

**Example 2: `gaming wired mouse`** (type `semantic`)

- **Query**: “gaming wired mouse” (type: semantic)
- **Stage 1a BM25** (3.8 ms): 100 candidates; first relevant at rank 1
  - `MS-7401` grade 3, score 6.3483
  - `MS-5979` grade 3, score 6.3483
  - `MS-3262` grade 3, score 6.3483
- **Stage 1b Dense** (26.2 ms): 100 candidates; first relevant at rank 1
  - `MS-4365-PRO` grade 3, score 0.764
  - `MS-5631B` grade 3, score 0.7629
  - `MS-9561B` grade 3, score 0.7621
- **Stage 2 RRF** (0.093 ms): 108 fused; first relevant at rank 1
  - `MS-5631B` grade 3, score 0.0296
  - `MS-8433B` grade 3, score 0.0293
  - `MS-9561B` grade 3, score 0.029
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (31.6 ms): 20 pairs scored; first relevant at rank 1
  - `MS-3526` grade 3, score 0.9958
  - `MS-2531PRO` grade 3, score 0.9957
  - `MS-4365A` grade 3, score 0.9956
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `MS-3526` grade 3
  - `MS-2531PRO` grade 3
  - `MS-4365A` grade 3

![Flow B](outputs/screenshots/streamlit_flow_B.png)

### Flow C: Multi-constraint query + metadata pre-filter

Free text plus a structured price cap. The max_price constraint is applied as a pre-filter before Stage 1, so over-budget items never reach the Cross-Encoder.

```mermaid
flowchart LR
  query["Query"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  ce["Stage 3 Cross-Encoder"]
  results["Results"]
  query --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> ce
  ce --> results
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | p50 ms | note |
|---|---|---|---|---|---|---|---|
| Stage 1a BM25 | 0.600 | 0.947 | 0.594 | 0.579 | 0.514 | 4.6 | avg 78 candidates |
| Stage 1b Dense | 0.654 | 0.985 | 0.840 | 0.753 | 0.666 | 28.3 | avg 100 candidates |
| Stage 2 RRF | 0.703 | 0.995 | 0.762 | 0.735 | 0.647 | 0.1 | top-20 forwarded to Stage 3 |
| Stage 3 Cross-Encoder | 0.703 | 0.995 | 0.947 | 0.886 | 0.801 | 30.5 | bypass would skip it for 0% of queries |

**Flow-level metrics:**

| recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | bypass rate | e2e p50 ms | e2e p95 ms | queries | ndcg@10 gain vs RRF |
|---|---|---|---|---|---|---|---|---|---|
| 0.703 | 0.995 | 0.947 | 0.886 | 0.801 | 0.0% | 62.4 | 68.9 | 25 | +0.151 |

**Example 1: `fps cordless pointing device under 110`** (type `multi_constraint`)

- **Query**: “fps cordless pointing device under 110” (type: multi_constraint), filters: {'max_price': 110.0}
- **Stage 1a BM25** (4.9 ms): 0 candidates; first relevant at rank None
- **Stage 1b Dense** (31.0 ms): 100 candidates; first relevant at rank 1
  - `MS-9570` grade 3, score 0.621
  - `MS-9570B` grade 3, score 0.6177
  - `MS-4261B` grade 1, score 0.6137
- **Stage 2 RRF** (0.067 ms): 100 fused; first relevant at rank 1
  - `MS-9570` grade 3, score 0.0164
  - `MS-9570B` grade 3, score 0.0161
  - `MS-4261B` grade 1, score 0.0159
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (29.9 ms): 20 pairs scored; first relevant at rank 1
  - `MS-8685` grade 3, score 0.0131
  - `MS-9570` grade 3, score 0.0116
  - `MS-7655A` grade 3, score 0.0116
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `MS-8685` grade 3
  - `MS-9570` grade 3
  - `MS-7655A` grade 3

**Example 2: `wireless macbook keyboard under 110`** (type `multi_constraint`)

- **Query**: “wireless macbook keyboard under 110” (type: multi_constraint), filters: {'max_price': 110.0}
- **Stage 1a BM25** (4.7 ms): 100 candidates; first relevant at rank 1
  - `KB-7229` grade 3, score 6.9296
  - `KB-8751` grade 3, score 6.9296
  - `KB-8744` grade 3, score 6.8376
- **Stage 1b Dense** (28.0 ms): 100 candidates; first relevant at rank 1
  - `KB-8869-MAX` grade 3, score 0.7455
  - `KB-7267OC` grade 3, score 0.7334
  - `KB-8974A` grade 3, score 0.7296
- **Stage 2 RRF** (0.109 ms): 113 fused; first relevant at rank 1
  - `KB-8751` grade 3, score 0.0311
  - `KB-6091` grade 3, score 0.0308
  - `KB-7267OC` grade 3, score 0.0304
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (31.2 ms): 20 pairs scored; first relevant at rank 1
  - `KB-6091` grade 3, score 0.173
  - `KB-1169-B` grade 3, score 0.1615
  - `KB-5016-A` grade 3, score 0.1577
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `KB-6091` grade 3
  - `KB-1169-B` grade 3
  - `KB-5016-A` grade 3

![Flow C](outputs/screenshots/streamlit_flow_C.png)

### Flow D: Hard-negative distractor query

Three attributes must all match, and the catalog is full of items matching two of three. This is where lexical and dense retrieval blur and the Cross-Encoder earns its latency.

```mermaid
flowchart LR
  query["Query"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  ce["Stage 3 Cross-Encoder"]
  results["Results"]
  query --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> ce
  ce --> results
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | p50 ms | note |
|---|---|---|---|---|---|---|---|
| Stage 1a BM25 | 0.662 | 0.911 | 0.658 | 0.674 | 0.596 | 4.2 | avg 91 candidates |
| Stage 1b Dense | 0.762 | 1.000 | 0.759 | 0.750 | 0.669 | 27.4 | avg 100 candidates |
| Stage 2 RRF | 0.753 | 1.000 | 0.790 | 0.750 | 0.666 | 0.1 | top-20 forwarded to Stage 3 |
| Stage 3 Cross-Encoder | 0.753 | 1.000 | 0.836 | 0.836 | 0.767 | 30.0 | bypass would skip it for 0% of queries |

**Flow-level metrics:**

| recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | bypass rate | e2e p50 ms | e2e p95 ms | queries | ndcg@10 gain vs RRF |
|---|---|---|---|---|---|---|---|---|---|
| 0.753 | 1.000 | 0.836 | 0.836 | 0.767 | 0.0% | 60.1 | 67.9 | 25 | +0.086 |

**Example 1: `SATA 1TB SSD`** (type `hard_negative`)

- **Query**: “SATA 1TB SSD” (type: hard_negative)
- **Stage 1a BM25** (4.4 ms): 78 candidates; first relevant at rank 1
  - `SD-4077OC` grade 3, score 8.6249
  - `SD-7305OC` grade 3, score 8.6249
  - `SD-6739B` grade 3, score 8.6249
- **Stage 1b Dense** (17.5 ms): 100 candidates; first relevant at rank 1
  - `SD-5584MAX` grade 3, score 0.797
  - `SD-3958-B` grade 3, score 0.7892
  - `SD-3958-MAX` grade 3, score 0.7891
- **Stage 2 RRF** (0.107 ms): 107 fused; first relevant at rank 1
  - `SD-5584MAX` grade 3, score 0.0318
  - `SD-4077OC` grade 3, score 0.0315
  - `SD-1402-A` grade 3, score 0.0305
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (32.1 ms): 20 pairs scored; first relevant at rank 1
  - `SD-1891-MAX` grade 3, score 0.9653
  - `SD-3165B` grade 3, score 0.9651
  - `SD-7305OC` grade 3, score 0.9625
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `SD-1891-MAX` grade 3
  - `SD-3165B` grade 3
  - `SD-7305OC` grade 3

**Example 2: `16 inch business 32 gig notebook computer`** (type `hard_negative`)

- **Query**: “16 inch business 32 gig notebook computer” (type: hard_negative)
- **Stage 1a BM25** (5.5 ms): 100 candidates; first relevant at rank 6
  - `LT-6052` grade 1, score 7.2098
  - `LT-6818` grade 1, score 7.2098
  - `LT-4079-A` grade 1, score 7.1046
- **Stage 1b Dense** (18.4 ms): 100 candidates; first relevant at rank 1
  - `LT-3308A` grade 3, score 0.7501
  - `LT-8365-PRO` grade 1, score 0.7455
  - `LT-8365-A` grade 1, score 0.7454
- **Stage 2 RRF** (0.111 ms): 144 fused; first relevant at rank 1
  - `LT-3308A` grade 3, score 0.0315
  - `LT-8365-A` grade 1, score 0.0306
  - `LT-3481OC` grade 1, score 0.0303
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (30.4 ms): 20 pairs scored; first relevant at rank 1
  - `LT-2752-OC` grade 3, score 0.9915
  - `LT-7532-MAX` grade 3, score 0.99
  - `LT-7532-PRO` grade 3, score 0.9894
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `LT-2752-OC` grade 3
  - `LT-7532-MAX` grade 3
  - `LT-7532-PRO` grade 3

![Flow D](outputs/screenshots/streamlit_flow_D.png)

### Flow E: Qwen3 query expansion

The local Qwen3-VL rewrites the query with synonyms before Stage 1 (offline fallback: a synonym map). Compared against the same queries without expansion.

```mermaid
flowchart LR
  query["Query"]
  llm_rewrite["Qwen3 rewrite"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  ce["Stage 3 Cross-Encoder"]
  results["Results"]
  query --> llm_rewrite
  llm_rewrite --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> ce
  ce --> results
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | p50 ms | recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | note |
|---|---|---|---|---|---|---|---|
| Stage 0 Qwen3 rewrite | 219.3 |  |  |  |  |  | 95% of queries changed; LLM online=True |
| Stage 1a BM25 (baseline) | 4.2 | 0.551 | 0.911 | 0.790 | 0.719 | 0.610 |  |
| Stage 1a BM25 (+ expansion) | 4.1 | 0.485 | 0.998 | 0.672 | 0.646 | 0.543 |  |
| Stage 1b Dense (baseline) | 27.0 | 0.647 | 1.000 | 0.950 | 0.893 | 0.768 |  |
| Stage 1b Dense (+ expansion) | 15.0 | 0.638 | 1.000 | 0.975 | 0.875 | 0.752 |  |
| Stage 2 RRF (baseline) | 0.1 | 0.638 | 0.981 | 0.885 | 0.809 | 0.690 |  |
| Stage 2 RRF (+ expansion) | 0.1 | 0.588 | 1.000 | 0.871 | 0.820 | 0.693 |  |
| Stage 3 Cross-Encoder (baseline) | 30.0 | 0.638 | 0.981 | 0.975 | 0.898 | 0.782 |  |
| Stage 3 Cross-Encoder (+ expansion) | 16.7 | 0.588 | 1.000 | 0.933 | 0.903 | 0.786 |  |

**Flow-level metrics:**

| recall@20 (expanded) | recall@100 (expanded) | mrr@10 (expanded) | ndcg@10 (expanded) | biz_ndcg@10 (expanded) | ndcg@10 delta vs baseline | recall@100 delta | e2e p50 ms (expanded) | e2e p50 ms (baseline) | queries |
|---|---|---|---|---|---|---|---|---|---|
| 0.588 | 1.000 | 0.933 | 0.903 | 0.786 | +0.005 | +0.019 | 253.6 | 60.8 | 20 |

**Example 1: `27 inch QHD monitor`** (type `semantic`)

- **Query**: “27 inch QHD monitor” (type: semantic)
- **Qwen3 rewrite** (1113.7 ms): -> “27-inch QHD display monitor”
- **Stage 1a BM25** (5.2 ms): 100 candidates; first relevant at rank 1
  - `MN-7922` grade 3, score 9.6309
  - `MN-1393A` grade 3, score 9.4729
  - `MN-4919B` grade 3, score 9.4729
- **Stage 1b Dense** (16.9 ms): 100 candidates; first relevant at rank 1
  - `MN-6353-B` grade 3, score 0.705
  - `MN-7060` grade 1, score 0.7025
  - `MN-1724-OC` grade 3, score 0.6993
- **Stage 2 RRF** (0.073 ms): 113 fused; first relevant at rank 1
  - `MN-7922` grade 3, score 0.0318
  - `MN-7922B` grade 3, score 0.0301
  - `MN-5521-A` grade 3, score 0.0296
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (17.1 ms): 20 pairs scored; first relevant at rank 1
  - `MN-6353-B` grade 3, score 0.9783
  - `MN-6353-MAX` grade 3, score 0.9779
  - `MN-6353-OC` grade 3, score 0.9764
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `MN-6353-B` grade 3
  - `MN-6353-MAX` grade 3
  - `MN-6353-OC` grade 3
- First relevant rank after Cross-Encoder: baseline #1 vs expanded #1

**Example 2: `16-inch creator laptop`** (type `semantic`)

- **Query**: “16-inch creator laptop” (type: semantic)
- **Qwen3 rewrite** (216.6 ms): -> “16-inch professional designer laptop”
- **Stage 1a BM25** (4.2 ms): 100 candidates; first relevant at rank 13
  - `LT-3689PRO` grade 1, score 5.5228
  - `LT-6052` grade 1, score 5.5228
  - `LT-5272OC` grade 1, score 5.5228
- **Stage 1b Dense** (14.7 ms): 100 candidates; first relevant at rank 1
  - `LT-5232-PRO` grade 3, score 0.701
  - `LT-3546A` grade 3, score 0.6902
  - `LT-8365-PRO` grade 1, score 0.6901
- **Stage 2 RRF** (0.957 ms): 121 fused; first relevant at rank 1
  - `LT-5232A` grade 3, score 0.0278
  - `LT-3522B` grade 3, score 0.0277
  - `LT-3522OC` grade 3, score 0.0273
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (17.0 ms): 20 pairs scored; first relevant at rank 1
  - `LT-2752-PRO` grade 3, score 0.9948
  - `LT-3546A` grade 3, score 0.9933
  - `LT-3932-A` grade 3, score 0.9913
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `LT-2752-PRO` grade 3
  - `LT-3546A` grade 3
  - `LT-3932-A` grade 3
- First relevant rank after Cross-Encoder: baseline #1 vs expanded #1

![Flow E](outputs/screenshots/streamlit_flow_E.png)

### Flow F: Business LTR meta-ranking

LightGBM LambdaMART fuses the Cross-Encoder logit with RRF rank signals and CTR / CVR / margin, trading a little pure relevance for business value.

```mermaid
flowchart LR
  query["Query"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  ce["Stage 3 Cross-Encoder"]
  ltr["Stage 3b LTR"]
  results["Results"]
  query --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> ce
  ce --> ltr
  ltr --> results
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | p50 ms | note |
|---|---|---|---|---|---|---|---|
| Stage 1a BM25 | 0.683 | 0.937 | 0.731 | 0.720 | 0.661 | 4.4 | avg 89 candidates |
| Stage 1b Dense | 0.763 | 0.996 | 0.868 | 0.837 | 0.764 | 27.6 | avg 100 candidates |
| Stage 2 RRF | 0.764 | 0.995 | 0.852 | 0.817 | 0.744 | 0.1 | top-20 forwarded to Stage 3 |
| Stage 3 Cross-Encoder | 0.764 | 0.995 | 0.931 | 0.901 | 0.830 | 31.6 | bypass would skip it for 25% of queries |
| Stage 3b LTR | 0.764 | 0.995 | 0.907 | 0.886 | 0.855 | 2.7 | business-aware re-score |

**Flow-level metrics:**

| recall@20 | recall@100 | mrr@10 | ndcg@10 | biz_ndcg@10 | bypass rate | e2e p50 ms | e2e p95 ms | queries | ndcg@10 gain vs RRF |
|---|---|---|---|---|---|---|---|---|---|
| 0.764 | 0.995 | 0.907 | 0.886 | 0.855 | 25.0% | 62.1 | 68.7 | 100 | +0.069 |

**Example 1: `27 inch QHD monitor`** (type `semantic`)

- **Query**: “27 inch QHD monitor” (type: semantic)
- **Stage 1a BM25** (4.6 ms): 100 candidates; first relevant at rank 1
  - `MN-7922` grade 3, score 9.6309
  - `MN-1393A` grade 3, score 9.4729
  - `MN-4919B` grade 3, score 9.4729
- **Stage 1b Dense** (31.2 ms): 100 candidates; first relevant at rank 1
  - `MN-6353-B` grade 3, score 0.7025
  - `MN-7060` grade 1, score 0.6982
  - `MN-1724-OC` grade 3, score 0.6978
- **Stage 2 RRF** (0.114 ms): 114 fused; first relevant at rank 1
  - `MN-7922` grade 3, score 0.0315
  - `MN-5521-A` grade 3, score 0.0299
  - `MN-7922B` grade 3, score 0.0296
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (32.8 ms): 20 pairs scored; first relevant at rank 1
  - `MN-6353-B` grade 3, score 0.9783
  - `MN-6353-MAX` grade 3, score 0.9779
  - `MN-6353-OC` grade 3, score 0.9764
- **Stage 3b LTR** (2.6 ms): LightGBM re-score; first relevant at rank 1
  - `MN-5352PRO` grade 3, score 5.4051
  - `MN-6353-MAX` grade 3, score 4.7745
  - `MN-2463-OC` grade 3, score 4.654
- **Final top-5**: first relevant at rank 1; relevant in top-5: 5
  - `MN-5352PRO` grade 3
  - `MN-6353-MAX` grade 3
  - `MN-2463-OC` grade 3

**Example 2: `fps cordless pointing device under 110`** (type `multi_constraint`)

- **Query**: “fps cordless pointing device under 110” (type: multi_constraint), filters: {'max_price': 110.0}
- **Stage 1a BM25** (4.6 ms): 0 candidates; first relevant at rank None
- **Stage 1b Dense** (29.5 ms): 100 candidates; first relevant at rank 1
  - `MS-9570` grade 3, score 0.621
  - `MS-9570B` grade 3, score 0.6177
  - `MS-4261B` grade 1, score 0.6137
- **Stage 2 RRF** (0.071 ms): 100 fused; first relevant at rank 1
  - `MS-9570` grade 3, score 0.0164
  - `MS-9570B` grade 3, score 0.0161
  - `MS-4261B` grade 1, score 0.0159
- **Dynamic bypass**: no bypass -> Cross-Encoder runs
- **Stage 3 Cross-Encoder** (32.2 ms): 20 pairs scored; first relevant at rank 1
  - `MS-8685` grade 3, score 0.0131
  - `MS-9570` grade 3, score 0.0116
  - `MS-7655A` grade 3, score 0.0116
- **Stage 3b LTR** (2.6 ms): LightGBM re-score; first relevant at rank 2
  - `MS-1756-B` grade 1, score -0.6236
  - `MS-9570` grade 3, score -0.7287
  - `MS-1158OC` grade 3, score -0.7975
- **Final top-5**: first relevant at rank 2; relevant in top-5: 4
  - `MS-1756-B` grade 1
  - `MS-9570` grade 3
  - `MS-1158OC` grade 3

![Flow F](outputs/screenshots/streamlit_flow_F.png)

### Flow G: LLM-as-a-Judge audit

Qwen3 grades the top-5 of Hybrid RRF and of the Cross-Encoder 0-3 with rationales, as an independent check on the re-ranker (offline fallback: a token-overlap heuristic).

```mermaid
flowchart LR
  query["Query"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  ce["Stage 3 Cross-Encoder"]
  results["Results"]
  judge["Qwen3 judge"]
  query --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> ce
  ce --> results
  results --> judge
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | judge_mean_grade | qrel_precision@5 | judge_vs_qrel_agreement | note |
|---|---|---|---|---|
| Stage 2 RRF top-5 | 1.717 | 0.583 | 98.3% | judged |
| Stage 3 Cross-Encoder top-5 | 2.217 | 0.733 | 90.0% | judged |

**Flow-level metrics:**

| judge grade RRF | judge grade CE | judge grade gain (CE-RRF) | qrel P@5 gain (CE-RRF) | judge/qrel agreement | queries | grader |
|---|---|---|---|---|---|---|
| 1.717 | 2.217 | +0.500 | +0.150 | 94.2% | 12 | qwen3-vl-30b-a3b-instruct |

**Example 1: `MN-6464-PRO`** (type `exact_sku`)

- **Query**: “MN-6464-PRO” (type: exact_sku)
- **Judge: hybrid rrf top-5**: mean grade 0.60 (qwen3-vl-30b-a3b-instruct)
  - `MN-6464-PRO` grade 3 (The product title matches the query exactly in terms of model number (MN-6464-PRO) and inc)
  - `MN-8471-PRO` grade 0 (The model number differs (MN-8471-PRO vs MN-6464-PRO), so it is irrelevant to the query.)
  - `MN-9071-PRO` grade 0 (The model number differs (MN-9071-PRO vs MN-6464-PRO), making it irrelevant to the query.)
- **Judge: hybrid ce top-5**: mean grade 0.60 (qwen3-vl-30b-a3b-instruct)
  - `MN-6464-PRO` grade 3 (The product title matches the query exactly in model number (MN-6464-PRO) and includes rel)
  - `MN-6241PRO` grade 0 (The model number is MN-6241PRO, which does not match the query MN-6464-PRO; different prod)
  - `MN-4475-PRO` grade 0 (The model number is MN-4475-PRO, which does not match the query MN-6464-PRO; different pro)

**Example 2: `27 inch QHD monitor`** (type `semantic`)

- **Query**: “27 inch QHD monitor” (type: semantic)
- **Judge: hybrid rrf top-5**: mean grade 2.60 (qwen3-vl-30b-a3b-instruct)
  - `MN-7922` grade 3 (The product is a 27-inch QHD (1440p) monitor with a 60Hz refresh rate, matching the query')
  - `MN-5521-A` grade 3 (The product is a 27-inch QHD (1440p) monitor with a 60Hz refresh rate, meeting the query r)
  - `MN-7922B` grade 3 (This is a 27-inch QHD (1440p) monitor at 60Hz, fully matching the query's criteria.)
- **Judge: hybrid ce top-5**: mean grade 1.00 (qwen3-vl-30b-a3b-instruct)
  - `MN-6353-B` grade 2 (The product is a 27-inch QHD (1440p) monitor with a 144Hz refresh rate, matching the query)
  - `MN-6353-MAX` grade 2 (This product is also a 27-inch QHD (1440p) monitor with a 144Hz refresh rate. The 'MAX' va)
  - `MN-6353-OC` grade 1 (While this is a 27-inch QHD (1440p) monitor, it only supports 60Hz, which does not meet th)

![Flow G](outputs/screenshots/streamlit_flow_G.png)

### Flow H: ONNX Runtime serving

The same Stage-3 scoring through the exported ONNX graph on CUDA Runtime, checked against PyTorch FP16 for ranking agreement and throughput.

```mermaid
flowchart LR
  query["Query"]
  filter["Metadata pre-filter"]
  bm25["Stage 1a BM25"]
  dense["Stage 1b BGE dense"]
  rrf["Stage 2 RRF"]
  onnx["Stage 3 ONNX CE"]
  results["Results"]
  query --> filter
  filter --> bm25
  filter --> dense
  bm25 --> rrf
  dense --> rrf
  rrf --> onnx
  onnx --> results
  classDef skip stroke-dasharray: 4 3,fill:#eee,color:#888
```

**Stage-level metrics** (whole cohort):

| stage | ndcg@10 | p50 ms | p95 ms | pairs/s | note |
|---|---|---|---|---|---|
| Stage 3 CE PyTorch FP16 | 0.948 | 18.6 | 30.2 | 1073.212 | 20 pairs / query |
| Stage 3 CE ONNX (CUDA) | 0.948 | 32.7 | 35.9 | 611.391 | exported graph |

**Flow-level metrics:**

| top-1 agreement | top-5 overlap | max |dlogit| | ONNX speed vs PyTorch (x) | ndcg@10 delta (ONNX-PyTorch) | queries |
|---|---|---|---|---|---|
| 100.0% | 100.0% | 0.011 | 0.570 | +0.000 | 20 |

**Example 1: `MN-6464-PRO`** (type `exact_sku`)

- **Query**: “MN-6464-PRO” (type: exact_sku)
- **Stage 3 PyTorch FP16**: 20 pairs in 18.0 ms
  - `MN-6464-PRO` grade 3, score 5.809
  - `MN-6241PRO` grade 0, score -0.422
  - `MN-4475-PRO` grade 0, score -1.808
- **Stage 3 ONNX Runtime**: 20 pairs in 34.2 ms; max |dlogit| 0.0080
  - `MN-6464-PRO` grade 3, score 5.807
  - `MN-6241PRO` grade 0, score -0.418
  - `MN-4475-PRO` grade 0, score -1.806

**Example 2: `27 inch QHD monitor`** (type `semantic`)

- **Query**: “27 inch QHD monitor” (type: semantic)
- **Stage 3 PyTorch FP16**: 20 pairs in 19.6 ms
  - `MN-6353-B` grade 3, score 3.811
  - `MN-6353-MAX` grade 3, score 3.789
  - `MN-6353-OC` grade 3, score 3.723
- **Stage 3 ONNX Runtime**: 20 pairs in 34.5 ms; max |dlogit| 0.0026
  - `MN-6353-B` grade 3, score 3.811
  - `MN-6353-MAX` grade 3, score 3.789
  - `MN-6353-OC` grade 3, score 3.725

![Flow H](outputs/screenshots/streamlit_flow_H.png)

<!-- FLOWS:END -->

## Streamlit tabs
1 Live search + telemetry · 2 Four-column stage diff with rank movement and overlap · 3 Metrics, plots, "Run Benchmark Now" · 4 Qwen3 studio (generate products/hard negatives, RRF vs CE judge audit) · 5 Index management and GPU diagnostics · **6 End-to-end flows** (overall metrics, then Flows A-H with a diagram, stage-level metrics, flow-level metrics and two worked examples each). A sidebar toggle runs the engine in-process or against the Flask API.

Screenshots are captured by `python scripts/capture_screenshots.py` (starts the API and Streamlit, asserts key endpoints, drives Playwright) into `outputs/screenshots/`.

| | |
|---|---|
| ![Live search](outputs/screenshots/streamlit_tab1_live_search.png) | ![Stage diff](outputs/screenshots/streamlit_tab2_stage_diff.png) |
| ![Evaluation](outputs/screenshots/streamlit_tab3_evaluation.png) | ![Qwen3 studio](outputs/screenshots/streamlit_tab4_qwen3_studio.png) |
| ![Diagnostics](outputs/screenshots/streamlit_tab5_index_diagnostics.png) | ![Swagger](outputs/screenshots/swagger_apidocs.png) |

## Presentation deck
`presentation/Hybrid_Retrieval_Reranking_Deck.pptx` (+ `.pdf`): 97 slides covering the end-to-end flow, all models and comparisons, overall / flow-level / stage-level metrics, flows A-H, a 10-scene Streamlit story, appendix and glossary. Rebuild steps are in `presentation/README.md`. `scripts/compare_models.py` produces the model-comparison data used in section 5.

## Repository map
| Path | Role |
|---|---|
| `configs/config.yaml` | all model names and hyper-parameters |
| `src/config.py, logger.py` | settings, CUDA device manager, output paths, JSON logging |
| `src/data_generator.py` | catalog, graded qrels, Qwen3 product generator |
| `src/indexing/` | SKU-preserving BM25, BGE + FAISS index |
| `src/retrieval/` | RRF + bypass, parallel Stage 1 with pre-filter |
| `src/reranking/` | FP16 Cross-Encoder, ONNX export/runner, LightGBM LTR |
| `src/pipeline.py` | `SearchEngine`: search, compare, health, telemetry |
| `src/evaluation/` | metrics, benchmark and plots, LLM judge |
| `src/flows.py` | eight end-to-end flows with stage/flow metrics |
| `api/app.py`, `ui/streamlit_app.py` | Flask + Swagger API, 6-tab workbench |
| `scripts/` | end-to-end run, model comparison, flows README renderer, screenshots |
| `tests/` | 23 tests: RRF math, bypass, metrics, pipeline, filters, API, flows |

## Design notes
* **Tokenizer:** full SKUs are kept as one token (`rtx-5090-oc`) and also split into parts, so exact part numbers match in BM25 while near-miss variants still score lower.
* **Bypass:** exact SKU in the docstore (pinned to rank 1) or `top1 - top2 > bypass_margin_threshold` (default 0.005 in `config.yaml`; with k=60 RRF gaps are tiny, so tune this).
* **LTR:** LambdaMART over 10 features, trained on queries disjoint from the evaluation set.
* **Evaluation:** a qrel grade of 2 or more counts as relevant for Recall/MRR; NDCG uses gain 2^grade-1. Each query's structured constraints (for example max price) are applied as pre-filters during evaluation.
* **Limitations:** synthetic catalog and ground truth; synthetic business signals; CPU FAISS measured here; ONNX slower than PyTorch FP16; Qwen3 query expansion did not improve ranking; 100 queries (25 per type), so differences below ~0.01-0.02 NDCG are within noise.
