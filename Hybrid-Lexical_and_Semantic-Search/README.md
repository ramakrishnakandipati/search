# GPU Hybrid Lexical + Semantic Search Platform

Dual-index fusion for product search: a **sparse lexical branch** (BM25 with SKU-aware tokens, and/or GPU SPLADE) and a
**dense branch** (BGE-large bi-encoder on CUDA FP16 + FAISS) are retrieved in parallel and merged with **Reciprocal Rank
Fusion**. A regex query router shifts the fusion weights for part numbers, and an optional cross-encoder reranker
(`bge-reranker-large`) re-scores the top candidates. Served by a Flask REST API (Swagger at `/apidocs`) and a 5-tab Streamlit UI.

Why: dense vectors match intent (*"footwear for muddy trails"* → trail running shoes) but blur near-identical codes
(`PRT-4092-A/B/C`) and rare brands; lexical search is exact on codes but blind to paraphrase. Fusing both fixes each other's misses.

## Architecture

```mermaid
flowchart LR
    Q[Query] --> R{Query router<br/>SKU regex}
    R -->|weights| F
    Q --> BM[BM25<br/>SKU-aware tokens]
    Q --> SP[SPLADE<br/>CUDA FP16, CSR index]
    Q --> BG[BGE-large<br/>CUDA FP16] --> FA[(FAISS<br/>FlatIP / HNSW)]
    BM --> ZG[Zero-hit guard]
    SP --> ZG
    ZG --> F[Weighted RRF]
    FA --> F
    F --> RR[Cross-encoder rerank<br/>optional]
    RR --> OUT[Hits + explainability<br/>+ stage latencies]
    F --> OUT
    CAT[(Catalog JSONL)] -.build/upsert.-> BM & SP & BG
```

RRF: `score(d) = w_sparse/(k + rank_sparse(d)) + w_dense/(k + rank_dense(d))`, k = 60. **Zero-hit guard:** documents with a
sparse score ≤ 0 never receive a sparse contribution. **Router:** SKU/part-number-like query → sparse 2.0 / dense 0.5;
natural language → sparse 1.0 / dense 1.2; explicit weights always override.

## Repository layout

| Path | Purpose |
|---|---|
| `config/settings.yaml`, `src/config.py` | Models, FAISS params, RRF defaults, paths (YAML + `HYBRID_<SECTION>__<KEY>` env overrides) |
| `src/gpu_utils.py` | Device selection, FP16, VRAM telemetry, OOM retry with `torch.cuda.empty_cache()` |
| `src/tokenizer.py` | Part-number tokenizer (`prt-4092-b` **and** `prt4092b`), SKU detector |
| `src/sparse_retriever.py` | `BM25Retriever` (rank_bm25) and GPU `SPLADERetriever` (CSR inverted index) |
| `src/dense_retriever.py` | BGE encoder (query prefix, L2 norm) + FAISS manager (Flat/HNSW, GPU→CPU fallback) |
| `src/fusion.py` | RRF with zero-hit guard, `QueryRouter` |
| `src/reranker.py` | Lazy FP16 cross-encoder; degrades to RRF order if unavailable |
| `src/pipeline.py` | `HybridSearchPipeline`: build / save / load / search / compare / upsert / inspect |
| `src/evaluator.py` | Recall@5/20, MRR@10, NDCG@10 by slice + 200-DPI charts |
| `data/generate_catalog.py` | 2,670-product synthetic catalog + 400 labelled queries |
| `api/app.py`, `api/schemas.py` | Flask API, Pydantic validation, Swagger, rotating JSON logs |
| `ui/streamlit_app.py` | 5-tab dashboard |
| `scripts/run_e2e.py` | One-command generate → build → evaluate → verify API |
| `tests/` | 27 tests (tokenizer, fusion, API) using fake encoders — no GPU or downloads needed |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA build of PyTorch
pip install -r requirements.txt
# Optional (Linux + CUDA): pip install faiss-gpu  -> used automatically; otherwise faiss-cpu is used
```

First run downloads `naver/splade-cocondenser-ensembledistil`, `BAAI/bge-large-en-v1.5` and (when the reranker is used)
`BAAI/bge-reranker-large` from Hugging Face (~3 GB). Without a GPU everything runs on CPU in FP32.

## Run

```bash
python scripts/run_e2e.py              # generate data -> build indexes -> evaluate -> verify API (≈1–2 min on a GPU)
python scripts/run_e2e.py --index-type hnsw --no-rerank
pytest -q                              # unit + API tests (no model downloads)
python -m api.app                      # Flask API on http://127.0.0.1:5000 (Swagger: /apidocs)
streamlit run ui/streamlit_app.py      # UI on http://localhost:8501
```

The API and UI load persisted indexes from `outputs/indexes/` (≈0.1–0.3 s); model weights load in a background thread
(or on first use), so the first search/rerank after a cold start is slower (reranker cold start ≈5 s).

## API (curl)

```bash
# health + GPU telemetry
curl localhost:5000/api/v1/health
curl localhost:5000/health/gpu

# build / rebuild indexes (dataset_path must be inside the project; omit body to use data/catalog.jsonl)
curl -X POST localhost:5000/api/v1/index/build -H 'Content-Type: application/json' \
  -d '{"dataset_path":"data/catalog.jsonl","index_type":"flat"}'

# live upsert (searchable immediately; an existing doc_id is replaced)
curl -X POST localhost:5000/api/v1/index/upsert -H 'Content-Type: application/json' \
  -d '{"documents":[{"sku":"NEW-9001-X","brand":"Krova","title":"Krova Thermal Flask NEW-9001-X","description":"keeps soup hot on glacier trips"}]}'

# hybrid search
curl -X POST localhost:5000/api/v1/search -H 'Content-Type: application/json' \
  -d '{"query":"footwear for muddy trails","top_k":5,"candidate_pool":100,"sparse_mode":"both","rrf_k":60,"auto_route":true,"use_reranker":true}'
curl -X POST localhost:5000/api/v1/search -H 'Content-Type: application/json' \
  -d '{"query":"PRT-4092-B","sparse_weight":2.0,"dense_weight":0.5}'     # manual override

# side-by-side sparse / dense / hybrid
curl -X POST localhost:5000/api/v1/search/compare -H 'Content-Type: application/json' \
  -d '{"query":"Krova ultralight stove","top_k":5}'

# offline evaluation (writes outputs/metrics/eval_report.json + plots)
curl -X POST localhost:5000/api/v1/evaluate -H 'Content-Type: application/json' \
  -d '{"use_reranker":true,"max_queries":100}'
```

`sparse_mode` is `bm25`, `splade` or `both` (equal-weight RRF of the two, then fused with dense). Each hit carries
`rrf_score`, `sparse_score/rank`, `dense_score/rank`, `rerank_score`, `matched_tokens` and a `badge`
(`Sparse #1 + Dense #14 -> RRF #1`); responses include `routing` and `timings` (`sparse_ms, dense_ms, rrf_ms, rerank_ms, total_ms`).
Errors are JSON `{"error": {"code", "message", "details"}}`: 400 validation, 503 index not built.

## Streamlit tabs

1. **Hybrid Search** – presets, sparse engine / RRF k / weights / auto-route / reranker controls, rank badges, stage latencies.
2. **Retrieval Comparator** – sparse-only vs dense-only vs hybrid; ✨ marks results the hybrid rescued.
3. **Token Inspector** – tokenizer breakdown of part numbers and top SPLADE expansion terms/weights.
4. **IR Benchmark** – run/load the evaluation, metric tables per slice, saved charts.
5. **Catalog & GPU** – ingest a product and query it at once; CUDA memory and index statistics.

## Measured results

Run on an RTX 3090 (FP16, torch 2.15 + CUDA 13.2), faiss-cpu FlatIP, 2,670 products, 400 queries
(194 exact SKU, 110 rare brand, 96 semantic intent), candidate pool 100, rerank top-30. Hybrid rows use the BM25 branch
with the auto router. Persisted indexes reload in ~0.1–0.3 s; a typical hybrid query takes ~25–40 ms (warm, no reranker).

**NDCG@10**

| Method | Exact SKU | Rare Brand | Semantic Intent | Overall |
|---|---:|---:|---:|---:|
| BM25 | 0.996 | 0.995 | 0.507 | 0.878 |
| SPLADE | 0.856 | 1.000 | 0.852 | 0.894 |
| BGE dense | 0.484 | 0.997 | 0.947 | 0.737 |
| Hybrid RRF (BM25) | 0.971 | 1.000 | 0.785 | 0.934 |
| Hybrid RRF (SPLADE) | 0.774 | 1.000 | 0.901 | 0.867 |
| Hybrid + Reranker | 0.980 | 1.000 | 0.924 | 0.972 |

**RECALL@5**

| Method | Exact SKU | Rare Brand | Semantic Intent | Overall |
|---|---:|---:|---:|---:|
| BM25 | 1.000 | 1.000 | 0.167 | 0.800 |
| SPLADE | 0.917 | 1.000 | 0.283 | 0.788 |
| BGE dense | 0.572 | 1.000 | 0.320 | 0.629 |
| Hybrid RRF (BM25) | 0.990 | 1.000 | 0.262 | 0.818 |
| Hybrid RRF (SPLADE) | 0.897 | 1.000 | 0.302 | 0.782 |
| Hybrid + Reranker | 1.000 | 1.000 | 0.310 | 0.834 |

**RECALL@20**

| Method | Exact SKU | Rare Brand | Semantic Intent | Overall |
|---|---:|---:|---:|---:|
| BM25 | 1.000 | 1.000 | 0.562 | 0.895 |
| SPLADE | 0.964 | 1.000 | 0.874 | 0.952 |
| BGE dense | 0.686 | 1.000 | 0.958 | 0.838 |
| Hybrid RRF (BM25) | 1.000 | 1.000 | 0.831 | 0.960 |
| Hybrid RRF (SPLADE) | 0.974 | 1.000 | 0.920 | 0.968 |
| Hybrid + Reranker | 1.000 | 1.000 | 0.911 | 0.979 |

**MRR@10**

| Method | Exact SKU | Rare Brand | Semantic Intent | Overall |
|---|---:|---:|---:|---:|
| BM25 | 0.994 | 0.991 | 0.494 | 0.873 |
| SPLADE | 0.830 | 1.000 | 0.850 | 0.881 |
| BGE dense | 0.445 | 0.996 | 0.969 | 0.722 |
| Hybrid RRF (BM25) | 0.961 | 1.000 | 0.794 | 0.932 |
| Hybrid RRF (SPLADE) | 0.718 | 1.000 | 0.917 | 0.843 |
| Hybrid + Reranker | 0.973 | 1.000 | 0.951 | 0.975 |

**What this shows (and doesn't).**
- Overall, hybrid beats every single index, and the reranker adds more.
- Hybrid rescues each branch's weak spot: dense alone gets 0.484 NDCG@10 on exact SKUs (sibling revisions blur together) and
  BM25 alone 0.507 on semantic intent.
- Plain RRF does **not** match the best single index on every slice: it trails BM25 on exact SKU (0.971 vs 0.996) and BGE on
  semantic intent (0.785 vs 0.947) because the weaker branch dilutes the ranking. SPLADE+dense fusion is stronger on
  semantic queries (`sparse_mode: both|splade`); the reranker closes most of the gap.
- The catalog and queries are **template-generated**, so absolute numbers are optimistic (e.g. rare-brand queries are
  saturated). Treat them as a regression benchmark, not a prediction of real-world quality.

## Edge cases handled

Blank query (API 400 / pipeline empty result), zero sparse matches (dense-only fallback + note), single-document catalogs,
duplicate `doc_id` on build, upsert replacing a document (tombstoning the old slot), CUDA OOM (cache cleared and batch
size halved), missing GPU (CPU/FP32), missing `faiss-gpu` (CPU index), reranker load failure (RRF order + warning).

## Notes / limitations

- `faiss-gpu` has no Windows wheel; GPU FAISS is only used where installed (the GPU path is untested here — all
  measurements above use faiss-cpu; the GPU work is the SPLADE/BGE/reranker encoders).
- Upserts over HNSW append to the graph; tombstoned (replaced) documents are filtered at query time and only
  physically dropped by a rebuild.
- `/api/v1/index/build` runs synchronously and holds the pipeline lock.
