# Hybrid Retrieval + Cross-Encoder Re-Ranking Engine (GPU)

A 3-stage enterprise search pipeline: **BM25 || BGE dense -> RRF fusion (with dynamic bypass) -> FP16 Cross-Encoder -> optional LightGBM business LTR**. It ships with a Flask API, a 6-tab Streamlit workbench, ONNX Runtime export, and a local Qwen3-VL integration (synthetic data, query rewriting, LLM-as-a-Judge).

## Measured results (1000 docs, 100 queries, RTX 3090, `bge-reranker-v2-m3`)

| Strategy | Recall@20 | Recall@100 | MRR@10 | NDCG@10 | Biz-NDCG@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| BM25 | 0.683 | 0.937 | 0.731 | 0.720 | 0.661 | 4.5 | 5.5 |
| Dense (BGE-large) | 0.763 | 0.996 | 0.868 | 0.837 | 0.764 | 17.6 | 23.3 |
| Hybrid RRF | 0.764 | 0.995 | 0.852 | 0.817 | 0.744 | 17.7 | 23.4 |
| Hybrid + CE | 0.764 | 0.995 | 0.931 | 0.901 | 0.830 | 48.4 | 56.8 |
| Hybrid + CE (dynamic bypass) | 0.764 | 0.995 | 0.941 | 0.908 | 0.838 | 46.8 | 56.1 |
| Hybrid + CE + LTR | 0.764 | 0.995 | 0.907 | 0.886 | 0.855 | 50.9 | 59.7 |

How to read this honestly:
* On this synthetic corpus **Dense alone beats RRF on NDCG@10** (0.837 vs 0.817); RRF's value here is recall robustness (it fixes BM25's misses) rather than top-10 precision. The Cross-Encoder then adds about +0.08 NDCG@10.
* Recall@20 is capped by the Cross-Encoder only re-ordering the Stage-2 top-K: reranked lists keep the RRF tail so Recall@100 is unchanged.
* **LTR trades pure relevance for business value** (NDCG -0.015, Biz-NDCG +0.025). Business signals (CTR/CVR/margin) are **synthetic**, and the LTR label gives a bonus to high-value perfect matches, so Biz-NDCG is a measure of what the ranker was trained to do, not real revenue.
* Bypass rate was 25% (exact-SKU queries; exact matches are pinned to rank 1).
* ONNX (FP32, CUDA EP) was **slower** than PyTorch FP16 (batch 20: 34.9 ms vs 17.9 ms). The FP16 ONNX graph produced inconsistent types, so the exporter validates it and falls back to FP32. Logit parity: max abs diff 0.006.
* Ground truth is synthetic (attribute-matching rules), so absolute numbers are not comparable to real catalogs. If the local LLM is online during generation, ~15 semantic queries are paraphrased by Qwen3, so the dataset is then not bit-reproducible.

## Architecture

```mermaid
flowchart LR
  Q[Query] --> RW{Qwen3 rewrite?}
  RW --> F[Metadata pre-filter<br/>category, brand, in_stock, max_price]
  F --> B[Stage 1a BM25<br/>SKU-preserving tokens]
  F --> D[Stage 1b BGE-large FP16<br/>FAISS GPU flat / CPU HNSW]
  B --> R[Stage 2 RRF k=60]
  D --> R
  R --> BY{Bypass?<br/>exact SKU or RRF margin}
  BY -- yes --> OUT[Results]
  BY -- no --> CE[Stage 3 Cross-Encoder FP16<br/>PyTorch or ONNX Runtime]
  CE --> LTR{Stage 3b LightGBM LTR?}
  LTR --> OUT
```

```mermaid
flowchart TB
  G[data_generator] --> I[indexing: bm25.pkl, dense.faiss, docstore.parquet]
  I --> T[train LTR on disjoint queries]
  I --> X[ONNX export + parity check]
  T --> E[ablation + latency]
  X --> E
  E --> M[outputs/metrics] & P[outputs/plots]
```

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

## Design notes
* **Tokenizer:** full SKUs are kept as one token (`rtx-5090-oc`) and also split into parts, so exact part numbers match in BM25 while near-miss variants still score lower.
* **Bypass:** exact SKU in the docstore (pinned to rank 1) or `top1 - top2 > bypass_margin_threshold` (default 0.005 in `config.yaml`; with k=60 RRF gaps are tiny, so tune this).
* **LTR:** LambdaMART over 10 features (`ce_logit, ce_prob, rrf_score, bm25_rank_inv, dense_rank_inv, exact_sku_match, ctr_30d, cvr_30d, profit_margin, price_ratio_to_query_avg`), trained on queries disjoint from the evaluation set.
* **Evaluation:** a qrel grade of 2 or more counts as relevant for Recall/MRR; NDCG uses gain 2^grade-1. Each query's structured constraints (for example max price) are applied as pre-filters during evaluation.
