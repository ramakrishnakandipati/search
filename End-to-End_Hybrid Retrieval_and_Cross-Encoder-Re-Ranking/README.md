# Hybrid Retrieval + Cross-Encoder Re-Ranking Engine (GPU)

A 3-stage enterprise search pipeline: **BM25 || BGE dense -> RRF fusion (with dynamic bypass) -> FP16 Cross-Encoder -> optional LightGBM business LTR**. It ships with a Flask API, a 5-tab Streamlit workbench, ONNX Runtime export, and a local Qwen3-VL integration (synthetic data, query rewriting, LLM-as-a-Judge).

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
python -m api.app                          # http://127.0.0.1:5060/apidocs
streamlit run ui/streamlit_app.py --server.port 8560
```

`run_end_to_end.py` flags: `--skip-onnx`, `--seed`, `--outputs DIR`. Switch rerankers in `configs/config.yaml` (`models.cross_encoder`; `cross-encoder/ms-marco-MiniLM-L-6-v2` is the fast option). If the configured model can't be downloaded, the loader falls back along `cross_encoder_fallbacks` and logs a warning.

## Artifacts (`outputs/`)
`data/` catalog.parquet/.jsonl, qrels.jsonl, ltr_train_qrels.jsonl, llm_judge_log.jsonl · `models/` bm25.pkl, dense.faiss, docstore.parquet, lgbm_meta_ranker.txt, cross_encoder.onnx (+ `.onnx.data`, ~2.2 GB) · `metrics/` eval_metrics.json/.csv, latency_benchmark.json · `plots/` four PNGs · `logs/` pipeline.log, api.log. Every JSON/CSV/parquet write also leaves a timestamped copy in `history/` (plain copies; Windows symlinks need admin).

## CUDA / FAISS notes
* Dense and cross-encoder run in FP16 under `torch.inference_mode()` on CUDA (set `HRE_DTYPE=bf16` for bfloat16).
* FAISS: if `faiss.StandardGpuResources` exists (faiss-gpu on Linux/conda, e.g. `conda install -c pytorch -c nvidia faiss-gpu`), the index is an exact `IndexFlatIP` moved to GPU. Otherwise it is CPU `IndexHNSWFlat` (M=32). **The GPU FAISS path is implemented but was not exercised here: pip has no Windows faiss-gpu wheels, so all measurements above use CPU HNSW.**
* LightGBM trains on CPU by default; set `ltr.device_type: gpu` if your build supports it (falls back automatically).
* Metadata filters build a boolean allow-mask: BM25 scores are masked and FAISS over-fetches until k eligible hits are found, so ineligible items never reach the Cross-Encoder.

## Local Qwen3 configuration
`.env`: `LOCAL_LLM_BASE_URL` (LM Studio `http://127.0.0.1:1234`, Ollama `:11434`, vLLM `:8000`; `/v1` is appended automatically), `LOCAL_LLM_API_KEY=not-needed`, `LOCAL_LLM_MODEL=qwen3-vl-30b-a3b-instruct`. Calls use exponential-backoff retries. If the server is unreachable the client returns nothing and each workflow uses a deterministic fallback (template generator, synonym-expansion rewriter, token-overlap heuristic judge), with `source` fields saying which path ran. Tests force the offline path.

## API (port 5060, Swagger at `/apidocs`)
```bash
curl localhost:5060/health
curl -X POST localhost:5060/api/v1/search -H 'Content-Type: application/json' -d '{
  "query":"quiet mechanical keyboard for macbook pro under 180","stage1_top_n":100,"stage2_top_k":20,"final_top_k":10,"rrf_k":60,
  "filters":{"in_stock":true,"max_price":180.0,"category":null},"use_ltr_meta_ranker":true,"use_onnx":false,
  "enable_dynamic_bypass":true,"enable_llm_query_expansion":false}'
curl -X POST localhost:5060/api/v1/compare  -H 'Content-Type: application/json' -d '{"query":"wireless gaming mouse","final_top_k":5}'
curl -X POST localhost:5060/api/v1/evaluate -H 'Content-Type: application/json' -d '{"num_queries":50,"with_onnx":false}'
curl -X POST localhost:5060/api/v1/index/rebuild -H 'Content-Type: application/json' -d '{"num_docs":500}'
curl -X POST localhost:5060/api/v1/llm/judge -H 'Content-Type: application/json' -d '{"query":"quiet wireless mac keyboard","top_k":5}'
```
Search responses include `bm25_rank, dense_rank, rrf_score, ce_score, ce_prob, ltr_score, final_score, rrf_rank -> final_rank (rank_delta)`, `stage3_bypassed`, and `latency_ms` (`stage1_bm25_ms, stage1_dense_ms, stage2_rrf_ms, stage3_ce_ms, stage3_ltr_ms, total_ms`). `/index/rebuild` and `/evaluate` return 409 if another job is running. The first search after startup is slow (several seconds) while the cross-encoder loads.

## Streamlit tabs
1 Live search + telemetry · 2 Four-column stage diff with rank movement and overlap · 3 Metrics, plots, "Run Benchmark Now" · 4 Qwen3 studio (generate products/hard negatives, RRF vs CE judge audit) · 5 Index management and GPU diagnostics. A sidebar toggle runs the engine in-process or against the Flask API.

## Design notes
* **Tokenizer:** full SKUs are kept as one token (`rtx-5090-oc`) and also split into parts, so exact part numbers match in BM25 while near-miss variants still score lower.
* **Bypass:** exact SKU in the docstore (pinned to rank 1) or `top1 - top2 > bypass_margin_threshold` (default 0.005 in `config.yaml`; with k=60 RRF gaps are tiny, so tune this).
* **LTR:** LambdaMART over 10 features (`ce_logit, ce_prob, rrf_score, bm25_rank_inv, dense_rank_inv, exact_sku_match, ctr_30d, cvr_30d, profit_margin, price_ratio_to_query_avg`), trained on queries disjoint from the evaluation set.
* **Evaluation:** a qrel grade of 2 or more counts as relevant for Recall/MRR; NDCG uses gain 2^grade-1. Each query's structured constraints (for example max price) are applied as pre-filters during evaluation.
