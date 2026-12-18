# GPU Hybrid Lexical + Semantic Search Platform

Dual-index fusion for product search: a **sparse lexical branch** (BM25 with SKU-aware tokens, and/or GPU SPLADE) and a
**dense branch** (BGE-large bi-encoder on CUDA FP16 + FAISS) are retrieved in parallel and merged with **Reciprocal Rank
Fusion**. A regex query router shifts the fusion weights for part numbers, and an optional cross-encoder reranker
(`bge-reranker-large`) re-scores the top candidates. Served by a Flask REST API (Swagger at `/apidocs`) and a 6-tab Streamlit UI.

Why: dense vectors match intent (*"footwear for muddy trails"* → trail running shoes) but blur near-identical codes
(`PRT-4092-A/B/C`) and rare brands; lexical search is exact on codes but blind to paraphrase. Fusing both fixes each other's misses.

## Contents

[Architecture](#architecture) · [Repository layout](#repository-layout) · [Setup](#setup) · [Run](#run) · [API](#api-curl) · [Streamlit tabs](#streamlit-tabs) · [End-to-end flows](#end-to-end-flows) · [Measured results](#measured-results) · [Model comparison](#model-comparison) · [Edge cases](#edge-cases-handled) · [Limitations](#notes--limitations) · [Presentation](#presentation)

## Architecture

### 1 · System context

Who talks to what. The Streamlit app runs the pipeline in-process; the REST API serves any other client. Both use the same
`HybridSearchPipeline`, which owns the models and the persisted indexes.

```mermaid
flowchart TB
    subgraph Clients
      UI["Streamlit dashboard<br/>6 tabs"]
      CU["curl / services / Swagger UI"]
    end
    subgraph Service["Flask API  (api/app.py)"]
      V["Pydantic validation<br/>JSON errors, request ids, logs"]
    end
    subgraph Core["Core  (src/)"]
      P["HybridSearchPipeline<br/>build, save, load, search,<br/>compare, upsert"]
      FL["flows.py<br/>flows A-E"]
      EV["evaluator.py<br/>IR metrics"]
    end
    subgraph Models["Models and indexes"]
      BM["BM25"]
      SP["SPLADE (GPU)"]
      BG["BGE-large (GPU)"]
      FX[("FAISS")]
      RR["bge-reranker-large (GPU)"]
    end
    ST[("outputs/indexes<br/>catalog, tokens, CSR, vectors")]
    UI --> P
    CU --> V --> P
    P --> BM & SP & BG
    BG --> FX
    P --> RR
    P <--> ST
    FL --> P
    EV --> P
```

### 2 · Query path (what happens on every search)

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as API / UI
    participant R as Router
    participant S as Sparse (BM25 or SPLADE)
    participant D as Dense (BGE + FAISS)
    participant F as RRF fusion
    participant X as Cross-encoder
    C->>A: query, top_k, mode, use_reranker
    A->>R: is the query SKU-like?
    R-->>A: weights (SKU 2.0 / 0.5, natural 1.0 / 1.2)
    par parallel retrieval, 100 candidates each
        A->>S: lexical search
        S-->>A: ranked docs, score greater than 0 only
    and
        A->>D: encode query, nearest neighbours
        D-->>A: ranked docs
    end
    A->>F: both rankings and weights
    F-->>A: fused ranking (zero-hit guard applied)
    opt use_reranker
        A->>X: query and top 30 fused docs
        X-->>A: relevance scores, new order
    end
    A-->>C: hits with ranks, scores, matched tokens, badge and stage timings
```

| Step | Component | What it does | Typical cost |
|---|---|---|---|
| 1 | Validation | Rejects blank / oversized / unknown-field requests (HTTP 400) | under 0.1 ms |
| 2 | Query router | SKU / part-number regex sets the fusion weights; explicit weights always win | under 0.1 ms |
| 3 | Sparse retrieval | BM25 over SKU-aware tokens, or SPLADE sparse dot product on GPU | ~1.5 ms (BM25) |
| 4 | Dense retrieval | Encode query with the BGE instruction prefix, FAISS inner-product search | ~13 ms |
| 5 | Zero-hit guard + RRF | Drops sparse score 0, then `w_s/(60+rank_s) + w_d/(60+rank_d)` | ~0.1 ms |
| 6 | Rerank (optional) | Cross-encoder re-scores the top 30 fused candidates | ~37 ms |
| 7 | Response | Per-hit ranks, scores, matched tokens, badge, routing and stage timings | – |

Steps 3 and 4 run in parallel threads, so their latency overlaps. Exact per-stage numbers for this machine are in the
[overall metrics](#overall-metrics) table.

### 3 · Index build and persistence

```mermaid
flowchart LR
    C[("catalog.jsonl")] --> TK["SKU-aware tokenizer<br/>prt-4092-b, prt4092b, prt, 4092"]
    TK --> BM["BM25 corpus<br/>bm25_tokens.json"]
    C --> E1["SPLADE encode<br/>GPU FP16, batch 32"]
    E1 --> CSR["CSR matrix<br/>about 137 terms per doc"]
    C --> E2["BGE encode<br/>GPU FP16, batch 64, L2 norm"]
    E2 --> VEC["embeddings.npy"]
    VEC --> FX[("FAISS Flat or HNSW")]
    BM & CSR & FX --> DISK[("outputs/indexes")]
    DISK -. reload about 0.1 s .-> RUN["running pipeline"]
```

Encoding batches halve automatically on CUDA out-of-memory. Live `upsert` appends to all three indexes under a lock; replaced
documents are **tombstoned** (filtered at query time) and physically removed by the next rebuild.

### 4 · Fusion logic in detail

```mermaid
flowchart TD
    Q["Query text"] --> K{"Matches SKU regex?"}
    K -->|yes| W1["sparse 2.0 / dense 0.5"]
    K -->|no| W2["sparse 1.0 / dense 1.2"]
    O{"Weights passed<br/>in the request?"} -->|yes| W3["use them"]
    W1 --> O
    W2 --> O
    SP["Sparse ranking"] --> G{"score greater than 0?"}
    G -->|no| X["no sparse contribution"]
    G -->|yes| RS["w_sparse / (60 + rank_sparse)"]
    DN["Dense ranking"] --> RD["w_dense / (60 + rank_dense)"]
    W3 --> WT["final weights"]
    O -->|no| WT
    RS & X & RD --> SUM["sum per document"]
    WT --> SUM
    SUM --> TOP["sort, top_k or top 30 to reranker"]
```

Worked example for `PRT-4092-B`: sparse rank 1, dense rank 17, SKU weights → `2.0/61 + 0.5/77 = 0.03928`. With natural-language weights
(1.0 / 1.2) the dense branch would pull other parts above it. For `footwear for muddy trails` BM25 finds nothing, so the result
is carried by the dense branch alone.

### 5 · Layers and responsibilities

| Layer | Modules | Responsibility |
|---|---|---|
| Presentation | `ui/streamlit_app.py`, Swagger `/apidocs` | Search, comparator, token inspector, benchmark, catalog + GPU, end-to-end flows |
| API | `api/app.py`, `api/schemas.py` | Routes, Pydantic validation, JSON errors, CORS, request ids, rotating JSON logs |
| Orchestration | `src/pipeline.py`, `src/flows.py`, `src/evaluator.py` | Build / persist / search / upsert, flows A–E, IR metrics |
| Retrieval | `src/tokenizer.py`, `sparse_retriever.py`, `dense_retriever.py`, `fusion.py`, `reranker.py` | The models and the fusion rule |
| Infrastructure | `src/config.py`, `src/gpu_utils.py`, `config/settings.yaml` | YAML + env config, CUDA / FP16 helpers, VRAM telemetry, OOM retry |

### 6 · Fallbacks

| Situation | Behaviour |
|---|---|
| No CUDA | CPU and FP32 |
| `faiss-gpu` missing | CPU FAISS index (reported by `/health/gpu`) |
| CUDA out of memory | Cache cleared, batch size halved, retried |
| Reranker cannot load | RRF order returned with a warning |
| No lexical match | Zero-hit guard: dense branch alone |
| Search before build | HTTP 503 |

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
| `src/flows.py` | End-to-end flows A–E: stage metrics, worked examples, overall scorecard |
| `ui/streamlit_app.py` | 6-tab dashboard (5 spec tabs + End-to-End Flow) |
| `scripts/run_e2e.py` | One-command generate → build → evaluate → verify API → run flows |
| `scripts/capture_screenshots.py` | Headless-Chromium screenshots of Swagger + every UI tab → `outputs/screenshots/` |
| `tests/` | 33 tests (tokenizer, fusion, API, flows) using fake encoders — no GPU or downloads needed |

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
python scripts/run_e2e.py              # generate -> build -> evaluate -> verify API -> run flows (≈1.5 min on a GPU)
python scripts/run_e2e.py --index-type hnsw --no-rerank
pytest -q                              # unit + API tests (no model downloads)
python -m api.app                      # Flask API on http://127.0.0.1:5000 (Swagger: /apidocs)
streamlit run ui/streamlit_app.py      # UI on http://localhost:8501
python scripts/capture_screenshots.py  # needs: pip install playwright && playwright install chromium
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

# end-to-end flows: GET for read-only flows, POST for live_ingestion / all (they upsert on a snapshot, then roll back)
curl localhost:5000/api/v1/flows
curl localhost:5000/api/v1/flows/index_build          # data_generation | index_build | hybrid_search | evaluation
curl -X POST localhost:5000/api/v1/flows/live_ingestion
curl -X POST "localhost:5000/api/v1/flows/all?use_reranker=true"

# offline evaluation (writes outputs/metrics/eval_report.json + plots)
curl -X POST localhost:5000/api/v1/evaluate -H 'Content-Type: application/json' \
  -d '{"use_reranker":true,"max_queries":100}'
```

`sparse_mode` is `bm25`, `splade` or `both` (equal-weight RRF of the two, then fused with dense). Each hit carries
`rrf_score`, `sparse_score/rank`, `dense_score/rank`, `rerank_score`, `matched_tokens` and a `badge`
(`Sparse #1 + Dense #14 -> RRF #1`); responses include `routing` and `timings` (`sparse_ms, dense_ms, rrf_ms, rerank_ms, total_ms`).
Errors are JSON `{"error": {"code", "message", "details"}}`: 400 validation, 503 index not built.

## Streamlit tabs

Screenshots of every tab are in [`outputs/screenshots/`](outputs/screenshots) (regenerate with `scripts/capture_screenshots.py`).

1. **Hybrid Search** – presets, sparse engine / RRF k / weights / auto-route / reranker controls, rank badges, stage latencies.
2. **Retrieval Comparator** – sparse-only vs dense-only vs hybrid; ✨ marks results the hybrid rescued.
3. **Token Inspector** – tokenizer breakdown of part numbers and top SPLADE expansion terms/weights.
4. **IR Benchmark** – run/load the evaluation, metric tables per slice, saved charts.
5. **Catalog & GPU** – ingest a product and query it at once; CUDA memory and index statistics.
6. **End-to-End Flow** – flows A–E with per-stage metrics, worked examples and the overall scorecard (see [End-to-end flows](#end-to-end-flows)).

| | |
|---|---|
| ![Hybrid search](outputs/screenshots/01_hybrid_search_sku.png) | ![Comparator](outputs/screenshots/02_retrieval_comparator.png) |
| **1 · Hybrid search** — exact SKU, rank badges, stage latencies | **2 · Comparator** — ✨ marks results rescued by fusion |
| ![Token inspector](outputs/screenshots/03_token_inspector.png) | ![Benchmark](outputs/screenshots/04_ir_benchmark.png) |
| **3 · Token inspector** | **4 · IR benchmark** |
| ![Catalog and GPU](outputs/screenshots/05_catalog_gpu.png) | ![Swagger](outputs/screenshots/00_swagger_overview.png) |
| **5 · Catalog & GPU telemetry** | **Swagger UI** at `/apidocs` (now includes `/api/v1/flows`) |

Full-page capture of the end-to-end tab: [`06_end_to_end_flow_full.png`](outputs/screenshots/06_end_to_end_flow_full.png). Real API responses used for the
screenshots are in [`sample_api_responses.json`](outputs/screenshots/sample_api_responses.json).

<!-- FLOWS:START -->
## End-to-end flows

Five flows cover the platform from raw data to live ingestion. Each one reports **metrics at every stage** and includes **worked examples** (at least two each); an overall scorecard ties them together. They are computed by `src/flows.py`, shown in the Streamlit tab **6 · End-to-End Flow**, exposed over HTTP (`GET /api/v1/flows/<name>`, `POST /api/v1/flows/all`) and saved to `outputs/metrics/flows_report.json` (by `scripts/run_e2e.py` and `scripts/capture_screenshots.py`). Numbers below are from that report (RTX 3090, FP16, faiss-cpu flat, 2,670 products).

```mermaid
flowchart LR
  A[A · Data & benchmark] --> B[B · Index build & persistence]
  B --> C[C · Hybrid search & ablation]
  C --> D[D · Offline evaluation]
  E[E · Live ingestion] -. updates .-> B
  E -. searchable now .-> C
```

![Overall metrics and flows](outputs/screenshots/06_overall_metrics.png)

### Overall metrics

| Catalog | Benchmark | Index build | Reload | Mean query (with rerank) | p95 query | Upsert | Query right after upsert |
|---|---|---|---|---|---|---|---|
| 2,670 products | 400 queries | 5.89 s | 0.1 s | 51.28 ms | 58.01 ms | 43.6 ms | 14.3 ms |

Mean latency per stage (ms): sparse 1.55 · dense 12.91 · RRF 0.14 · rerank 37.09 · total 51.28. Without the reranker a hybrid query takes about 14.2 ms; the reranker scores the top-30 fused candidates.

| Method (overall, 400 queries) | NDCG@10 | Recall@20 | MRR@10 |
|---|---:|---:|---:|
| BGE dense | 0.737 | 0.838 | 0.722 |
| BM25 | 0.878 | 0.895 | 0.873 |
| Hybrid + Reranker | 0.972 | 0.979 | 0.975 |
| Hybrid RRF (BM25) | 0.934 | 0.960 | 0.932 |
| Hybrid RRF (SPLADE) | 0.867 | 0.968 | 0.843 |
| SPLADE | 0.894 | 0.952 | 0.881 |

Per-query fusion check on 120 sampled queries: hybrid matches the better of BM25/dense on 113, beats the weaker branch on 44, and is worse than the better branch on 7.

Checks: ✅ indexes reload in < 2 s · ✅ exact-SKU examples rank the part #1 after fusion · ✅ hybrid overall NDCG@10 beats every single index · ✅ ingested documents are searchable immediately · ✅ data_generation: >= 2 worked examples · ✅ index_build: >= 2 worked examples · ✅ hybrid_search: >= 2 worked examples · ✅ evaluation: >= 2 worked examples · ✅ live_ingestion: >= 2 worked examples

### A · Synthetic data & benchmark generation

```mermaid
flowchart LR
  S["Seeded RNG<br/>data/generate_catalog.py"] --> P["1 Catalog synthesis<br/>industrial + consumer products"]
  P --> H["2 SKU hard negatives<br/>sibling revisions -A/-B/-C + OEM codes"]
  H --> Q["3 Benchmark labelling<br/>exact SKU, rare brand, semantic"]
  P --> C[("catalog.jsonl")]
  H --> C
  Q --> QF[("queries.jsonl")]
```

**Steps**

1. A seeded generator builds the catalog (industrial parts plus consumer products) so every run is reproducible.
2. Each part gets sibling revisions (`-A/-B/-C`) and shared OEM cross-reference codes: these are the **hard negatives** that blur in a dense model.
3. Queries are labelled in three slices: exact SKU (six spelling variants), rare brand, and semantic intent (little or no word overlap).

![Flow A](outputs/screenshots/06a_flow_data_generation.png)

| Stage | Metrics |
|---|---|
| 1 · Catalog synthesis | avg description words **25.5**; brands **18**; consumer products **720**; distinct sku formats **8**; industrial parts **1950**; products **2670**; rare brand share pct **51.9**; unique skus **2670** |
| 2 · SKU hard negatives | avg revisions per group **3.0**; oem cross ref codes **3900**; sibling groups **650**; top sku formats **AAA-AA9999 ×705, AAA-9999-A ×327, AA999-AAA9 ×327, 99A-9999/A ×324** |
| 3 · Benchmark labelling | avg relevant exact sku **1.000**; avg relevant rare brand **1.89**; avg relevant semantic intent **15.0**; exact sku queries **194**; exact sku variants **exact ×60, oem_xref ×40, stripped_lower ×26, spaced ×23, stripped ×23, lower ×22**; queries **400**; rare brand queries **110**; semantic intent queries **96** |

**Examples**

- *Catalog document* `PRT-4092-B` — Vexilon Hydraulic Seal Kit PRT-4092-B (OEM OEM-VX-40920, SHW234462); SKU format AAA-9999-A; shares OEM code OEM-VX-40920 with its sibling revisions.
- *Catalog document* `XJ900-REV2` — Krova Servo Motor XJ900-REV2 (OEM OEM-KR-90002, SHW672375); SKU format AA999-AAA9; shares OEM code OEM-KR-90002 with its sibling revisions.
- *Exact SKU · PRT-4092-B* — variant `exact`, 1 relevant doc(s), e.g. Vexilon Hydraulic Seal Kit PRT-4092-B.
- *Exact SKU · XJ900REV2* — variant `stripped`, 1 relevant doc(s), e.g. Krova Servo Motor XJ900-REV2.
- *Rare Brand · Quillon limit switch* — variant `brand_noun`, 3 relevant doc(s), e.g. Quillon Limit Switch ED077-REV1.
- *Rare Brand · Brannoch rod wiper seal* — variant `brand_noun`, 3 relevant doc(s), e.g. Brannoch Rod Wiper Seal QO916-REV1.
- *Semantic Intent · footwear for muddy trails* — variant `paraphrase`, 15 relevant doc(s), e.g. Norrlandia Trail Running Shoes Lite 7.
- *Semantic Intent · make river water safe to drink* — variant `paraphrase`, 15 relevant doc(s), e.g. Orbit Water Filter Pump Core 9.

### B · Dual-index build & persistence

```mermaid
flowchart LR
  C[("catalog.jsonl")] --> T["1 SKU-aware tokenizer"]
  T --> BM["2 BM25 index (CPU)"]
  C --> SP["3 SPLADE encode (GPU FP16)<br/>CSR sparse matrix"]
  C --> BG["4 BGE-large encode (GPU FP16)<br/>L2-normalised vectors"]
  BG --> FX[("FAISS Flat / HNSW")]
  BM --> D["5 Persist to outputs/indexes<br/>reload in about 0.1 s"]
  SP --> D
  FX --> D
```

**Steps**

1. The SKU-aware tokenizer emits the hyphenated form, the stripped form and the parts, so `PRT-4092-B` and `PRT4092B` meet on a shared token.
2. BM25 is built on those tokens (CPU, a fraction of a second).
3. SPLADE encodes every product on the GPU in FP16 and stores a sparse CSR matrix (about 137 non-zero terms per product).
4. BGE-large encodes every product into a 1024-d vector, L2-normalised, and FAISS indexes it (Flat by default, HNSW optional).
5. All artifacts are persisted; a restart loads them in about 0.1 s without re-encoding.

![Flow B](outputs/screenshots/06b_flow_index_build.png)

| Stage | Metrics |
|---|---|
| 1 · SKU-aware tokenization | avg tokens per doc **46.0**; code like tokens **9204**; documents **2670** |
| 2 · BM25 index | build seconds **0.150**; title to doc recall@1 **1.000**; vocabulary **12463** |
| 3 · SPLADE index (GPU) | avg nonzero terms per doc **136.8**; build seconds **2.54**; docs **2670**; sparsity pct **99.55**; vocab dim **30522** |
| 4 · BGE + FAISS index (GPU) | backend **faiss-cpu/flat**; build seconds **3.2**; dim **1024**; precision **FP16**; title to doc recall@1 **0.875**; vectors **2670** |
| 5 · Persistence & reload | artifacts **5**; disk mb **13.89**; reload seconds **0.100**; tombstoned slots **0** |

**Examples**

- *Tokenizer* `PRT-4092-B  vs  PRT4092B`: indexed as `prt-4092-b, prt4092b, prt, 4092`; a user typing the other spelling gets `prt4092b` → shared token `prt4092b`.
- *Tokenizer* `XJ900-REV2  vs  XJ900REV2`: indexed as `xj900-rev2, xj900rev2, xj900, rev2`; a user typing the other spelling gets `xj900rev2` → shared token `xj900rev2`.
- *SPLADE expansion* “footwear for muddy trails”: muddy (2.492), foot (1.8724), trail (1.7307), trails (1.7005), mud (1.3321), ##wear (1.3144).
- *SPLADE expansion* “stops oil leaking from a hydraulic cylinder”: oil (2.4085), hydraulic (2.1182), stop (1.8591), cylinder (1.7362), leaking (1.6832), leak (1.6715).

### C · Hybrid search & ablation

```mermaid
flowchart LR
  Q["Query"] --> R{"Route<br/>SKU regex"}
  Q --> SB["Sparse branch<br/>BM25 / SPLADE"]
  Q --> DB["Dense branch<br/>BGE + FAISS"]
  SB --> ZG["Zero-hit guard"]
  ZG --> F["RRF fusion<br/>weights from router"]
  DB --> F
  R -->|"weights"| F
  F --> RR["Cross-encoder rerank<br/>top 30"]
  RR --> OUT["Hits with ranks, scores,<br/>badges, timings"]
```

**Steps**

1. The router checks the query against a SKU / part-number regex and picks fusion weights (SKU: sparse 2.0 / dense 0.5; natural: 1.0 / 1.2; explicit weights win).
2. Sparse and dense retrieval run in parallel threads, each returning a candidate pool of 100.
3. The zero-hit guard removes documents with sparse score 0, so a query with no lexical match is carried by the dense branch alone.
4. Weighted RRF merges the two rankings: `w_sparse/(60+rank_s) + w_dense/(60+rank_d)`.
5. Optionally the cross-encoder rescores the top 30 fused candidates; the response carries per-hit ranks, scores, matched tokens, a badge and stage timings.

![Flow C](outputs/screenshots/06c_flow_hybrid_search.png)

| Stage | Metrics |
|---|---|
| Per-stage latency · mean ms | dense **12.91**; rerank **37.09**; rrf **0.140**; sparse **1.55**; total **51.28** |
| Per-stage latency · p95 ms | dense **15.77**; rerank **43.51**; rrf **0.200**; sparse **2.95**; total **58.01** |
| Ground truth ranked #1, by stage | RRF fusion **0.917**; dense (BGE) **0.833**; rerank **0.944**; sparse (BM25) **0.833** |
| Ground truth in top-10, by stage | RRF fusion **0.944**; dense (BGE) **0.889**; rerank **1.000**; sparse (BM25) **0.833** |

Stage latency and “ground truth ranked #1/top-10” are measured over 36 stratified labelled queries with the production-shaped path (top-30 candidates reranked). **Examples** (rank of the labelled relevant document after each stage):

| Query | Slice | Route | Rank trace | Total ms |
|---|---|---|---|---:|
| `PRT-4092-B` | Exact SKU | sku | Sparse #1 → Dense #17 → RRF #1 → Rerank #1 | 58.01 |
| `XJ900REV2` | Exact SKU | sku | Sparse #1 → Dense #1 → RRF #1 → Rerank #1 | 59.14 |
| `footwear for muddy trails` | Semantic Intent | natural | Sparse — → Dense #1 → RRF #1 → Rerank #1 | 50.04 |
| `make river water safe to drink` | Semantic Intent | natural | Sparse #1 → Dense #1 → RRF #1 → Rerank #1 | 43.64 |
| `Vexilon solenoid valve` | Rare Brand | natural | Sparse #1 → Dense #1 → RRF #1 → Rerank #1 | 57.27 |
| `Krova robot vacuum` | Rare Brand | natural | Sparse #1 → Dense #1 → RRF #1 → Rerank #1 | 46.92 |

The first example is the case fusion exists for: dense search puts the exact part number at #17 (similar sibling parts crowd it out), BM25 has it at #1, and the router's 2.0/0.5 weights keep it at #1 after fusion. In “footwear for muddy trails” BM25 finds nothing (zero-hit guard → no sparse contribution) and the dense branch carries the result. The reranker adds about 37 ms for 30 candidates.

### D · Offline IR evaluation

```mermaid
flowchart LR
  QF[("400 labelled queries")] --> M1["BM25"]
  QF --> M2["SPLADE"]
  QF --> M3["BGE dense"]
  QF --> M4["Hybrid RRF (BM25)"]
  QF --> M5["Hybrid RRF (SPLADE)"]
  QF --> M6["Hybrid + Reranker"]
  M1 & M2 & M3 & M4 & M5 & M6 --> SC["Recall@5/20, MRR@10, NDCG@10<br/>per slice"]
  SC --> OUT[("eval_report.json + plots")]
  SC --> MINE["Per-query mining:<br/>hybrid vs each branch"]
```

**Steps**

1. The 400 labelled queries run through six methods: three single indexes, two hybrids and the hybrid with reranker.
2. Recall@5, Recall@20, MRR@10 and NDCG@10 are computed per slice and overall, then written to `eval_report.json` and 200-DPI charts.
3. A per-query pass on a sample compares the hybrid rank with each branch to show where fusion rescues and where it regresses.

![Flow D](outputs/screenshots/06d_flow_evaluation.png)

| Stage | Metrics |
|---|---|
| 1 · Benchmark (eval_report.json) | catalog size **2670**; eval seconds **38.8**; exact sku **194**; queries **400**; rare brand **110**; semantic intent **96** |
| 2 · Quality ladder (overall NDCG@10) | BGE dense **0.737**; BM25 **0.878**; Hybrid + Reranker **0.972**; Hybrid RRF (BM25) **0.934**; Hybrid RRF (SPLADE) **0.867**; SPLADE **0.894** |
| 3 · Hybrid vs each branch (per-query, mined sample) | beats weaker branch **44**; matches better branch **113**; queries mined **120**; worse than better branch **7** |

**Mined examples** (rank of the first relevant document):

| Case | Slice | Query | BM25 | Dense | Hybrid |
|---|---|---|---:|---:|---:|
| hybrid rescues the weaker branch | Exact SKU | `ed093-rev3` | 1 | 20 | 1 |
| hybrid rescues the weaker branch | Rare Brand | `Dravenko check valve` | 1 | 2 | 1 |
| hybrid rescues the weaker branch | Semantic Intent | `footwear for muddy trails` | — | 1 | 1 |
| hybrid worse than the better branch | Semantic Intent | `light for reading at night without tiring eyes` | — | 1 | 27 |
| hybrid worse than the better branch | Semantic Intent | `battery pack to recharge my phone on the road` | — | 1 | 16 |

The “worse” cases are honest regressions: for paraphrase queries BM25 has no useful match, so its noisy ranking drags the fused rank down from #1 (dense). This per-query mining runs without the reranker, so it does not show whether stage 2 recovers them. The full per-slice tables are in [Measured results](#measured-results).

### E · Live ingestion & query

```mermaid
flowchart LR
  N["New or revised product"] --> V["1 Validate and normalise"]
  V --> U["2 Upsert in place<br/>BM25 refit, SPLADE row, FAISS add"]
  U --> T["Tombstone old doc_id"]
  U --> Q["3 Query immediately<br/>found at rank 1"]
  Q --> RB["4 Roll back to snapshot<br/>catalog unchanged"]
```

**Steps**

1. A new or revised document is validated and normalised (SKU, brand, OEM codes).
2. BM25, SPLADE and FAISS are updated in place under a lock; a replaced `doc_id` is tombstoned so the old revision can never be returned.
3. Queries run immediately, including the exact SKU and a stripped spelling, and must return the new product at rank 1.
4. The flow ran on a snapshot and rolls back, so the benchmark catalog is unchanged afterwards.

![Flow E](outputs/screenshots/06e_flow_live_ingestion.png)

| Stage | Metrics |
|---|---|
| 1 · Validate & normalise | documents ingested **3**; replaced **1** |
| 2 · Update BM25 / SPLADE / dense in place | mean bm25 ms **23.7**; mean dense ms **11.3**; mean splade ms **8.6**; mean upsert ms **43.6** |
| 3 · Query immediately | found at rank 1 **6/6**; mean query ms **14.3**; scenarios passed **3/3** |
| 4 · Roll back to snapshot | catalog after rollback **2670**; catalog before **2670**; tombstones after rollback **0** |

The flow runs on a snapshot of the index and rolls it back afterwards, so running it never changes your catalog. **Examples:**

| Scenario | Queries | Rank before → after | Upsert (bm25 / splade / dense) | Passed |
|---|---|---|---|---|
| New part number: Krova Pressure Relief Valve FLW-4410-Z | `FLW-4410-Z`; `flw4410z` | — → 1; — → 1 | 47.2 ms (23.85 / 9.75 / 13.64) | ✅ |
| New product, semantic query: Tavrix Glacier Soup Flask | `flask for hot soup on a glacier`; `keep my soup warm on an ice expedition` | — → 1; — → 1 | 42.1 ms (23.99 / 7.81 / 10.3) | ✅ |
| Revise an existing doc (replace): Krova Pressure Relief Valve FLW-4411-Z | `FLW-4410-Z`; `FLW-4411-Z` | 1 → 1; 1 → 1 | 41.4 ms (23.14 / 8.29 / 9.98) | ✅ |

(In the third scenario the doc_id already exists, so “before” is its old rank; the stale revision is tombstoned and never returned.)

<!-- FLOWS:END -->

## Measured results

Run on an RTX 3090 (FP16, torch 2.15 + CUDA 13.2), faiss-cpu FlatIP, 2,670 products, 400 queries
(194 exact SKU, 110 rare brand, 96 semantic intent), candidate pool 100, rerank top-30. Hybrid rows use the BM25 branch
with the auto router. Persisted indexes reload in ~0.1–0.3 s; a warm hybrid query takes ~15–20 ms without the reranker and ~50–55 ms with it (top-30 reranked).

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

<!-- MODELS:START -->
## Model comparison

Six retrieval methods are compared on the same 400 labelled queries (194 exact SKU, 110 rare brand, 96 semantic intent) over 2,670 products. Hybrid rows use the automatic SKU router; the reranker scores the top-30 fused candidates.

### 1 · What each model is

| Component | Type | How it matches | Parameters | FP16 weights | Runs on | Strength | Weakness |
|---|---|---|---:|---:|---|---|---|
| BM25 | Lexical | Exact tokens weighted by rarity and length (SKU-aware tokens) | none | none | CPU | Part numbers, brands, speed | No paraphrase |
| SPLADE | Learned sparse | BERT MLM head scores every vocabulary term; expands to related words | 109.5 M | 209 MB | GPU | Lexical plus some meaning | Codes become word-pieces |
| BGE-large-en-v1.5 | Dense bi-encoder | 1024-d vector, cosine / inner product in FAISS | 335.1 M | 639 MB | GPU | Paraphrase and intent | Near-identical part numbers |
| RRF + router | Rank fusion | Merges ranks; SKU queries weight sparse, prose weights dense | none | none | CPU | No score calibration | Weak branch can add noise |
| bge-reranker-large | Cross-encoder | Reads query and product together, outputs a relevance score | 559.9 M | 1068 MB | GPU | Best ordering of the top 30 | Added latency, one more model |

### 2 · Quality by query slice (NDCG@10)

| Method | Exact SKU | Rare brand | Semantic intent | Overall |
|---|---:|---:|---:|---:|
| BM25 | **0.996** | 0.995 | 0.507 | 0.878 |
| SPLADE | 0.856 | **1.000** | 0.852 | 0.894 |
| BGE dense | 0.484 | 0.997 | **0.947** | 0.737 |
| Hybrid RRF (BM25) | 0.971 | **1.000** | 0.785 | 0.934 |
| Hybrid RRF (SPLADE) | 0.774 | **1.000** | 0.901 | 0.867 |
| Hybrid + Reranker | 0.980 | **1.000** | 0.924 | **0.972** |

Bold = best in column. **Reading the table:** no single index wins every slice. BM25 is near-perfect on SKUs and weakest on paraphrases; BGE is the opposite; SPLADE sits in between. Rare-brand queries are saturated (about 1.0 for every method) and do not discriminate.

### 3 · Success rates (share of queries)

Top-1 / top-10 = the relevant product ranks first / within the top 10. Miss@20 = no relevant product in the first 20 (lower is better).

| Method | SKU top-1 | SKU top-10 | SKU miss@20 | Semantic top-1 | Semantic top-10 | Semantic miss@20 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 99.0% | 100.0% | 0.0% | 47.9% | 54.2% | 35.4% |
| SPLADE | 76.3% | 93.3% | 3.6% | 84.4% | 87.5% | 8.3% |
| BGE dense | 36.6% | 60.8% | 31.4% | 95.8% | 100.0% | 0.0% |
| Hybrid RRF (BM25) | 93.8% | 100.0% | 0.0% | 77.1% | 83.3% | 6.2% |
| Hybrid RRF (SPLADE) | 58.8% | 94.8% | 2.6% | 90.6% | 92.7% | 3.1% |
| Hybrid + Reranker | 95.9% | 100.0% | 0.0% | 94.8% | 96.9% | 2.1% |

### 4 · What fusion rescues and what it costs

| Slice | Queries | Rescued from a dense miss | Rescued from a BM25 miss | Lost vs BM25 | Lost vs dense |
|---|---:|---:|---:|---:|---:|
| Exact SKU | 194 | 76 | 0 | 0 | 0 |
| Rare brand | 110 | 0 | 0 | 0 | 0 |
| Semantic intent | 96 | 0 | 28 | 0 | 16 |

Fusion repairs 76 exact-SKU queries that dense search misses and 28 semantic queries that BM25 misses, at the price of 16 semantic queries where BM25 noise pushes a correct dense hit down. That is why plain RRF trails BM25 on exact SKUs and dense on semantic queries, and why the reranker (which re-reads the top 30) lifts both slices.

### 5 · Cost: latency, build and storage

| Method | Mean query ms | p95 ms | Build / encode throughput | Index on disk | Needs GPU |
|---|---:|---:|---|---:|---|
| BM25 | 1.08 | 1.97 | 29,455 docs/s | 1.23 MB | no |
| SPLADE | 7.89 | 10.94 | 1,553 docs/s | 1.18 MB | yes |
| BGE dense + FAISS | 12.3 | 16.31 | 1,273 docs/s | 10.43 MB | yes |
| Hybrid RRF (BM25) | 18.08 | 21.4 | BM25 + BGE | sum of both | yes |
| Hybrid RRF (SPLADE) | 21.83 | 25.34 | SPLADE + BGE | sum of both | yes |
| Hybrid + Reranker | 56.12 | 69.14 | no extra build | none | yes |

Peak VRAM over the whole run was 3.41 GB of 24 GB. The reranker alone takes 30.36 ms for 30 documents; the dense branch dominates an un-reranked hybrid query (GPU query encoding).

### 6 · FAISS index type

| Index | Build ms | Search ms (mean / p95) | Top-10 overlap with exact |
|---|---:|---|---:|
| IndexFlatIP (default) | 2.6 | 0.25 / 0.32 | 1.000 (exact) |
| IndexHNSWFlat (M=32, efSearch=128) | 480.3 | 0.17 / 0.2 | 0.997 |

At this catalog size both searches finish in well under a millisecond, so Flat (exact) is the default; HNSW only pays off at much larger scale.

### 7 · Which configuration to choose

| Need | Choose | Why |
|---|---|---|
| Lowest cost, CPU only, part-number catalog | BM25 | 1.08 ms, exact-SKU NDCG@10 0.996; weak on paraphrase (0.507) |
| Balanced default | Hybrid RRF (BM25) | 18.08 ms, overall 0.934; one GPU encoder, no reranker |
| Maximise recall | Hybrid RRF (SPLADE) | best un-reranked Recall@20 (0.968) but lower NDCG@10 (0.867) |
| Best ranking quality | Hybrid + Reranker | overall 0.972, best on every overall metric; 56.12 ms |

<!-- MODELS:END -->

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

## Presentation

An 85-slide deck (PPTX + PDF) covering the end-to-end flow, all models compared with metrics at every stage,
overall / flow / stage scorecards, a Streamlit screenshot story, an appendix and a glossary lives in
[`presentation/`](presentation/README.md).
