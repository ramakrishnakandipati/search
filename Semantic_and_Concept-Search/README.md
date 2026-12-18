# Semantic & Concept Search

GPU-accelerated retail search that closes the **vocabulary gap**: `"footwear for muddy trails"` finds
`Salomon Speedcross 6 Trail Running Shoes` with no keyword in common.

* **Dense retrieval** - `BAAI/bge-large-en-v1.5` (SentenceTransformers, bf16/fp16 on CUDA), asymmetric query prefix
* **ANN** - FAISS `IndexHNSWFlat` (M=32, efConstruction=200, inner product on L2-normalised vectors); GPU flat index used automatically when `faiss-gpu` is present, otherwise CPU HNSW
* **Local LLM** - `qwen3-coder-30b-a3b-instruct` over an OpenAI-compatible endpoint: catalog enrichment, synthetic training pairs, query parsing. **Every LLM step has a deterministic rule-based fallback**, so the whole system works with the server off.
* **Baselines** - BM25 (`rank_bm25`), BGE dense, Hybrid RRF (k=60) with metadata filters
* **Fine-tuning** - `MultipleNegativesRankingLoss` (InfoNCE), AMP, gradient accumulation
* **Flask API** (Swagger at `/apidocs`) and a **6-tab Streamlit UI** (tab 0 is the end-to-end flow); all artifacts land in `outputs/`

## Architecture

### System architecture

```mermaid
flowchart TB
  subgraph UI["Presentation layer"]
    ST["Streamlit UI (6 tabs)"]
    SW["Swagger /apidocs"]
  end
  subgraph API["Service layer - api/app.py"]
    FL["Flask REST /api/v1<br/>health, search, index/build, enrich,<br/>evaluate, artifacts, train, flow, logs"]
    VAL["pydantic validation + request telemetry"]
  end
  subgraph CORE["Core pipeline - src/pipeline.py (SearchPipeline)"]
    GEN["data_generator"]
    ENR["llm_enricher"]
    ENC["embeddings: BGEEncoder"]
    IDX["vector_index: FAISS HNSW"]
    RET["hybrid_retriever: BM25 / dense / RRF"]
    TRN["trainer: MNRL"]
    EVA["evaluator + visualizer"]
  end
  subgraph EXT["Models and runtimes"]
    GPU["CUDA GPU: BGE-large (bf16/fp16)"]
    LLM["Qwen3-Coder server (optional, OpenAI-compatible)"]
  end
  subgraph STORE["Artifact store"]
    OUT[("outputs/: models, plots, metrics, logs, screenshots")]
    DATA[("data/: raw, enriched, eval")]
  end
  ST --> FL
  SW --> FL
  FL --> VAL --> CORE
  ENC --> GPU
  TRN --> GPU
  ENR -.->|"if online, else rules"| LLM
  GEN --> DATA
  ENR --> DATA
  IDX --> OUT
  TRN --> OUT
  EVA --> OUT
  FL --> OUT
```

How to read it:

1. **Presentation layer** - the Streamlit app (and Swagger) never touch models directly; they call the REST API. If the API is down, the app falls back to an in-process `SearchPipeline`.
2. **Service layer** - Flask validates every request (pydantic; HTTP 400 with details), logs it to `outputs/logs/api_requests.jsonl`, and delegates to a single lazily-built, lock-protected `SearchPipeline`.
3. **Core pipeline** - one module per flow stage. `SearchPipeline` is the orchestrator and also produces the flow report.
4. **Models and runtimes** - BGE-large runs on the GPU for both encoding and training. Qwen3 is optional: each LLM call checks a cached health probe and otherwise uses deterministic rules (results carry `source: llm|fallback`).
5. **Artifact store** - every stage writes to `outputs/` (models, FAISS index, plots, metrics, logs); datasets live in `data/`.

### Component responsibilities

| Module | Stage | Responsibility |
|---|---|---|
| `src/data_generator.py` | 1 | Seeded catalog (500 SKUs, 6 categories), 60 zero-overlap benchmark queries + 25 validation queries |
| `src/llm_enricher.py` | 2, 4, 6 | Qwen3 client, enrichment, query parsing, training pairs, plus rule fallbacks and a disk cache |
| `src/embeddings.py` | 3, 5 | `BGEEncoder`: dtype/device autodetect, asymmetric query prefix, L2-normalised vectors |
| `src/vector_index.py` | 3, 5 | FAISS `IndexHNSWFlat` (inner product), save/load, optional GPU flat index |
| `src/hybrid_retriever.py` | 5 | BM25, dense and RRF retrieval, metadata filters, per-stage latency |
| `src/trainer.py` | 6 | MNRL contrastive fine-tuning with validation gate |
| `src/evaluator.py`, `src/visualizer.py` | 7 | Recall/MRR/NDCG, latency, efSearch sweep, plots |
| `src/pipeline.py` | all | Orchestration and `flow_report()` |

## End-to-end flows

The system has four flows. **A** builds the searchable index (offline), **B** answers a query (online), **C** improves the encoder (training loop), **D** measures everything. Flow A runs once (and again after C promotes a new encoder); B runs per request.

### Flow A - build time (offline)

```mermaid
flowchart LR
  A1["data_generator<br/>catalog.jsonl"] --> A2["llm_enricher<br/>catalog_enriched.jsonl"]
  A2 --> A3["BGEEncoder.encode_documents<br/>(no prefix, L2-normalised)"]
  A3 --> A4["FAISS IndexHNSWFlat<br/>M=32, efC=200"]
  A4 --> A5[("outputs/models/faiss_hnsw/<br/>catalog.index, embeddings.npy, meta")]
  A2 --> A6["BM25 corpus<br/>(raw fields)"]
```

1. Generate the catalog and the benchmark (`python scripts/run_end_to_end.py` or `POST /api/v1/index/build`).
2. Enrich each SKU with use cases, terrain contexts and buyer synonyms (Qwen3 or rules; cached by SKU content hash).
3. Encode the enriched text with BGE-large on the GPU; vectors are unit length so inner product equals cosine.
4. Build the HNSW graph and persist it with metadata recording which encoder built it.
5. The BM25 side is built in memory over the **raw** fields (it deliberately does not see enrichment).

### Flow B - query time (online)

```mermaid
sequenceDiagram
  participant UI as Streamlit / client
  participant API as Flask /api/v1/search
  participant P as Query parser
  participant LLM as Qwen3 (optional)
  participant GPU as BGE-large
  participant F as FAISS HNSW
  participant B as BM25
  UI->>API: query, mode, top_k, filters, ef_search
  API->>P: parse + expand
  P->>LLM: if health probe is online
  LLM-->>P: expanded query + filters (else rules produce them)
  alt mode = dense or hybrid
    API->>GPU: encode with instruction prefix
    GPU->>F: unit vector
    F-->>API: top-N cosine scores
  end
  alt mode = lexical or hybrid
    API->>B: score raw fields
    B-->>API: top-N BM25 scores
  end
  API->>API: RRF fuse (k=60) if hybrid, apply hard filters
  API-->>UI: hits, scores, explanations, parse/encode/ann/total ms
```

1. The client sends the query, retrieval mode, `top_k`, optional filters and `ef_search`.
2. The parser expands the query and extracts hard filters (waterproof, max price, in-stock). It uses Qwen3 when the health probe says it is online, otherwise rules.
3. **Dense**: encode with the BGE query instruction, search HNSW. **Lexical**: BM25 on raw fields. **Hybrid**: both, over deep candidate lists.
4. Hybrid scores are fused with Reciprocal Rank Fusion: `score = sum 1/(60 + rank)`.
5. Filters are applied to candidates (over-fetch then filter, so `top_k` is still filled).
6. The response carries ranked SKUs, scores, an explanation and stage latencies, which the UI draws as a latency bar.

### Flow C - training loop

```mermaid
flowchart TD
  C1["Enriched catalog"] --> C2["Hold out benchmark + validation target SKUs"]
  C2 --> C3["Generate pairs per training SKU<br/>(Qwen3 or SKU-specific rules)"]
  C3 --> C4["Batch of (query, SKU text) pairs<br/>no SKU twice per batch"]
  C4 --> C5["MNRL / InfoNCE: each query must score its own<br/>SKU above the other in-batch SKUs"]
  C5 --> C6["AdamW + autocast + grad accumulation"]
  C6 --> C7{"End of epoch:<br/>validation MRR@10"}
  C7 -->|next epoch| C4
  C7 -->|"final MRR >= baseline"| C8[("outputs/models/bge-large-finetuned")]
  C7 -->|"final MRR < baseline"| C9[("bge-large-finetuned-rejected (ignored)")]
  C8 --> C10["Flow A again: re-encode catalog, rebuild index"]
```

1. The benchmark and validation target SKUs are excluded, so measured gains are generalisation, not memorisation.
2. Pairs are generated per SKU. The first generic-template attempt lowered validation MRR (0.43 -> 0.18), which is why pairs are now SKU-specific and why the gate exists.
3. MNRL treats every other SKU in the batch as a negative. Training uses mixed precision and gradient accumulation (micro-batch 32 x 2).
4. The checkpoint is promoted only if validation MRR is at or above the baseline (observed: 0.430 -> 0.484). Weights are git-ignored; `resolve_model_path` falls back to the base model when the weights file is absent.

### Flow D - evaluation

```mermaid
flowchart LR
  D1["60 gap queries"] --> D2["Run each query through BM25, Dense, Hybrid"]
  D2 --> D3["Recall@1/5/10, MRR@10, NDCG@10,<br/>zero-hit rate, per category"]
  D2 --> D4["Per-stage latency P50/P95"]
  D5["efSearch 16..256"] --> D6["Recall vs ANN time"]
  D3 --> D7[("eval_metrics*.json, summary CSV")]
  D4 --> D7
  D6 --> D7
  D7 --> D8["visualizer: plots + embedding views"]
```

1. Each query has exactly one correct SKU with zero shared title tokens.
2. Every model is scored on identical queries; the pre-training numbers are preserved in `eval_metrics_baseline.json`.
3. Latency is measured per query after a warm-up call; the efSearch sweep isolates the HNSW speed/recall trade-off.

## End-to-end flow with per-stage metrics

Measured on the RTX 3090 with rule-based fallbacks (Qwen3 offline). Regenerate with `GET /api/v1/flow?refresh=1`
(cached in `outputs/metrics/flow_report.json`); the UI's tab 0 renders the same numbers live.

```mermaid
flowchart TD
  A["1 Data generation<br/>500 SKUs, 60 gap queries (+25 val)<br/>max title overlap = 0 tokens"] --> B
  B["2 Catalog enrichment (fallback x500)<br/>~9.3 synonyms/SKU<br/>query-target cosine 0.359 -> 0.426 (+0.067)<br/>81.7% of queries improved"] --> C
  C["3 Encode + HNSW (bf16, 1024-d)<br/>M=32, efC=200, efSearch=64<br/>encode 0.95 s, build 0.06 s, self-recall@1 = 1.00"] --> D
  D["4 Query understanding<br/>Qwen3 offline -> rules<br/>price/waterproof/in-stock filters + expansion"] --> E
  E["5 Retrieval: BM25 / Dense / Hybrid RRF<br/>P50 12.4 ms (encode 12.1, HNSW 0.14), P95 14.5 ms"] --> F
  F["6 Contrastive fine-tuning (MNRL)<br/>2490 pairs, 117 steps, 65 s<br/>val MRR@10 0.430 -> 0.484 (accepted)"] -->|rebuild index| C
  F --> G["7 Evaluation (60 queries)<br/>Dense Recall@10 0.567 -> 0.733<br/>BM25 0.400, Hybrid 0.533"]
```

### Stage diagrams

Each stage below shows its inputs, processing and outputs, what the diagram means, and the metric to watch.

#### Stage 1 - Data generation

```mermaid
flowchart LR
  S1a["Brand / model / template banks<br/>(seeded)"] --> S1b["500 SKUs<br/>6 categories"]
  S1b --> S1c["60 benchmark + 25 validation queries"]
  S1c --> S1d{"Any query token in<br/>target title?"}
  S1d -->|yes| S1e["Raise error: regenerate"]
  S1d -->|no| S1f[("data/raw/catalog.jsonl<br/>data/eval/gap_queries.jsonl")]
```

A deterministic generator makes the catalog reproducible. The guard on the right is the key idea: a query is only allowed into the benchmark if it shares no token with its target title, so any success is semantic. **Watch:** max title overlap = 0.

#### Stage 2 - Catalog enrichment

```mermaid
flowchart LR
  S2a["Raw SKU text"] --> S2b{"Qwen3 online?"}
  S2b -->|yes| S2c["LLM: use cases, terrain, synonyms (JSON)"]
  S2b -->|no| S2d["Rule lexicon (category / terrain keywords)"]
  S2c --> S2e["enriched_text + source tag"]
  S2d --> S2e
  S2e --> S2f[("catalog_enriched.jsonl + hash cache")]
```

Shoppers describe situations, so each SKU gets extra shopper-language text. Output is identical in shape for both paths; only the `source` field differs. **Watch:** mean query-to-target cosine 0.359 -> 0.426, and the share of queries that improve (81.7%).

#### Stage 3 - Encoding and indexing

```mermaid
flowchart LR
  S3a["enriched_text"] --> S3b["BGE-large on GPU (bf16)<br/>no query prefix"]
  S3b --> S3c["1024-d unit vectors"]
  S3c --> S3d["HNSW graph<br/>M=32, efConstruction=200"]
  S3d --> S3e["Self-recall@1 check"]
  S3d --> S3f[("catalog.index, embeddings.npy")]
```

Documents are encoded **without** the instruction prefix (BGE is asymmetric). Unit vectors make inner product equal cosine. The self-recall check queries the index with its own vectors; 1.00 proves the graph is built correctly. **Watch:** encode time, build time, index size.

#### Stage 4 - Query understanding

```mermaid
flowchart LR
  S4a["Raw query"] --> S4b{"Health probe<br/>(cached 30 s)"}
  S4b -->|online| S4c["Qwen3 JSON: expanded query + filters"]
  S4b -->|offline| S4d["Regex rules: under $X, waterproof, in stock"]
  S4c --> S4e["Parsed query"]
  S4d --> S4e
```

Hard constraints (price, stock, waterproof) become filters instead of being left to semantic matching. The cached probe means an offline LLM costs one slow probe, not one per request. **Watch:** parse time and `source`.

#### Stage 5 - Retrieval

```mermaid
flowchart LR
  S5a["Parsed query"] --> S5b["Dense: encode with prefix, HNSW search"]
  S5a --> S5c["BM25 on raw fields"]
  S5b --> S5d["RRF fusion k=60"]
  S5c --> S5d
  S5d --> S5e["Metadata filters"]
  S5b --> S5e
  S5c --> S5e
  S5e --> S5f["Ranked SKUs + explanation + latency"]
```

The three modes are three paths through this diagram: dense (top), lexical (middle), hybrid (via RRF). **Watch:** P50/P95 latency (encoding dominates; HNSW is fractions of a millisecond) and target rank.

#### Stage 6 - Fine-tuning

See **Flow C** above. **Watch:** training loss, validation MRR@10 (0.430 -> 0.484) and the promotion decision.

#### Stage 7 - Evaluation

See **Flow D** above. **Watch:** Recall@10 per model (BM25 0.400, dense 0.567 -> 0.733, hybrid 0.467 -> 0.533) and the per-category table in tab 0.

### Fallback paths (what happens when something is missing)

```mermaid
flowchart TD
  X1{"Qwen3 reachable?"} -->|no| X2["Rules for enrichment, parsing, pairs<br/>source = fallback"]
  X1 -->|yes| X3["LLM output, source = llm"]
  X4{"Fine-tuned weights file present?"} -->|no| X5["Use base BGE-large"]
  X4 -->|yes| X6["Use bge-large-finetuned"]
  X7{"faiss-gpu installed?"} -->|no| X8["CPU HNSW"]
  X7 -->|yes| X9["GPU flat index"]
  X10{"API reachable from UI?"} -->|no| X11["In-process SearchPipeline"]
  X10 -->|yes| X12["REST calls"]
```

Every optional dependency has a defined fallback, which is why the system (and the verify script) works on a bare machine.

### Worked examples (two per stage; see tab 0 for all of them)

| Stage | Example 1 | Example 2 |
|---|---|---|
| 1 Data | `"footwear for muddy trails"` -> Salomon Speedcross 6 (0 shared title tokens) | `"jacket that keeps me dry in a downpour"` -> Arc'teryx Beta AR GORE-TEX Shell (0 shared) |
| 2 Enrichment | Speedcross 6: cosine to query 0.359 -> 0.408 | Beta AR: cosine 0.289 -> 0.345 |
| 3 Index | Speedcross 6 vector, L2 norm 1.00 | Beta AR vector, L2 norm 1.00 |
| 4 Parse | `"waterproof jacket under $200 in stock"` -> waterproof=true, max_price=200, in_stock_only=true | `"breathable shoes for hot pavement"` -> expanded with "breathable ventilated lightweight", no filters |
| 5 Retrieval | muddy trails: BM25 miss, **Dense rank 3**, Hybrid rank 5 | downpour jacket: BM25, Dense and Hybrid all miss the top 10 (it surfaces other rain jackets) |
| 6 Training | positive pair: `"outdoor camp equipment wooded campsites"` -> Kelty Nomad Sleeping Bag | `"comfy slip-ons with lightweight construction and contoured arch support"` -> Oofos Unwind Pro Clogs |

The second retrieval example is deliberately left in: it is a real failure, and category-level synonyms alone do not separate one rain jacket from another.

### Overall metrics (60 zero-overlap queries; fine-tuning never saw the benchmark SKUs)

| Model | Encoder | Recall@1 | Recall@5 | Recall@10 | MRR@10 | NDCG@10 |
|---|---|---|---|---|---|---|
| BM25 Lexical | n/a | 0.250 | 0.367 | 0.400 | 0.299 | 0.324 |
| BGE-large Dense | base | 0.250 | 0.483 | 0.567 | 0.355 | 0.406 |
| BGE-large Dense | **fine-tuned** | **0.450** | **0.600** | **0.733** | **0.524** | **0.573** |
| Hybrid RRF | base | 0.267 | 0.450 | 0.467 | 0.346 | 0.376 |
| Hybrid RRF | fine-tuned | 0.333 | 0.483 | 0.533 | 0.396 | 0.428 |

Hybrid RRF is below pure dense here because the lexical side adds noise on zero-overlap queries. Per-category and efSearch breakdowns are in tab 0 and `outputs/metrics/eval_metrics*.json`.

## Streamlit screenshots

Captured automatically into `outputs/screenshots/` by `python scripts/capture_screenshots.py`
(starts the API and UI, drives them with Playwright; needs `pip install playwright && playwright install chromium`).

**Tab 0 - End-to-end flow (per-stage metrics, examples, overall metrics)**
![End-to-end flow](outputs/screenshots/00_end_to_end_flow.png)

**Tab 1 - Search explorer**
![Search explorer](outputs/screenshots/01_search_explorer.png)

**Tab 2 - Model comparison**
![Model comparison](outputs/screenshots/02_model_comparison.png)

**Tab 3 - Enrichment & fine-tuning studio**
![Enrichment and fine-tuning](outputs/screenshots/03_enrichment_finetuning.png)

**Tab 4 - Evaluation & visuals**
![Evaluation](outputs/screenshots/04_evaluation_visuals.png)

**Tab 5 - Telemetry & API playground**
![Telemetry](outputs/screenshots/05_telemetry_api.png)

## Quick start

```bash
pip install -r requirements.txt           # or: make install
python scripts/run_end_to_end.py          # make pipeline: data -> enrich -> index -> eval -> plots
python scripts/verify_e2e.py              # make verify
python -m pytest -q tests                 # make test
python -m api.app                         # make api   -> http://127.0.0.1:5000/apidocs
streamlit run ui/streamlit_app.py         # make ui
python -m src.trainer                     # make train (GPU fine-tuning, ~2 min on an RTX 3090)
```

`make` is optional on Windows; every target is a plain `python ...` command (see `Makefile`).
Copy `.env.example` to `.env` to change the LLM endpoint, model names, HNSW parameters, ports.
The first run downloads BGE-large (~1.3 GB). Set `EMBED_MODEL_NAME=BAAI/bge-small-en-v1.5` for a fast smoke run.

`run_end_to_end.py` flags: `--skip-llm` (force fallbacks), `--train` (evaluate, fine-tune, rebuild index, re-evaluate; the
pre-training metrics are kept in `outputs/metrics/eval_metrics_baseline.json`), `--regenerate`.

## GPU setup

* NVIDIA driver + a CUDA-enabled PyTorch (`pip install torch --index-url https://download.pytorch.org/whl/cu12x`).
* Precision is chosen automatically: **bf16** on compute capability >= 8.0, **fp16** on older GPUs, **fp32** on CPU. TF32 and `cudnn.benchmark` are enabled; VRAM is logged to `outputs/logs/pipeline_events.jsonl`.
* `faiss-cpu` is the default. `faiss-gpu` has no Windows wheels; on Linux/conda install `faiss-gpu` and a GPU exact index is built next to the persisted HNSW index (`VectorIndex.search(..., use_gpu=True)`). HNSW itself always runs on CPU in FAISS.
* VRAM budget: Qwen3-30B-A3B does not fit alongside BGE training on a 24 GB card unless quantised (4-bit/GGUF). Run the LLM stages (enrichment, pair generation) first, then stop the LLM server before `make train`.

## Local Qwen3-Coder server

Any OpenAI-compatible server works. The model name must match `LLM_MODEL_NAME`.

```bash
# vLLM
vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --served-model-name qwen3-coder-30b-a3b-instruct --port 8000
# llama.cpp (GGUF quant)
llama-server -m Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf --alias qwen3-coder-30b-a3b-instruct --port 8000 -ngl 99
```

Check with `curl http://localhost:8000/v1/models`. Health is probed with a short timeout (2 s configured; about 4 s observed when the server is down) and cached for 30 s, so an offline server costs one slow probe rather than one per request. Results record `source: llm|fallback`.

## Evaluation protocol (read before quoting numbers)

* 500 synthetic SKUs; 60 benchmark queries each mapped to one target SKU; a generator-time assertion enforces **zero exact-token overlap** between each query and the target title. Descriptions can still share words with queries, which is why BM25 is not at zero.
* Fine-tuning **never sees the benchmark target SKUs or the validation targets** (`holdout_benchmark_skus=True`), so gains are generalisation, not memorisation. Validation MRR uses a separate 25-query set.
* A fine-tuned checkpoint is promoted to `outputs/models/bge-large-finetuned/` only if its validation MRR >= baseline; otherwise it is saved to `bge-large-finetuned-rejected/` and ignored. (An early run with weak template pairs *lowered* validation MRR, which is why this gate exists.)
* With rule-based fallbacks only (no Qwen3): Dense Recall@10 0.567 base -> 0.733 fine-tuned, vs BM25 0.400 (RTX 3090). Pairs from real Qwen3 output should be higher quality. The data is synthetic, so treat these as a demonstration, not a retail benchmark.

## `outputs/` guide

| Folder | Contents |
|---|---|
| `models/faiss_hnsw/` | `catalog.index`, `embeddings.npy`, `catalog_meta.json` (aligned enriched SKUs + build info) |
| `models/bge-large-finetuned/` | fine-tuned weights/tokenizer/config (after `make train`, if accepted) |
| `plots/` | `retrieval_metrics_comparison.png`, `latency_breakdown_p50_p95.png`, `hnsw_efsearch_tradeoff.png`, `contrastive_training_loss.png` |
| `feature_visualizations/` | `embedding_space_projection.png` (UMAP), `query_sku_cosine_heatmap.png`, `catalog_enrichment_impact.png` |
| `metrics/` | `eval_metrics.json`, `eval_metrics_baseline.json`, `eval_metrics_summary.csv`, `latency_benchmark.csv`, `training_history.json`, `flow_report.json` |
| `screenshots/` | Streamlit tab screenshots (`scripts/capture_screenshots.py`) |
| `logs/` | `pipeline_execution.log`, `pipeline_events.jsonl`, `training.log`, `flask_api.log`, `api_requests.jsonl` |

## API

```bash
curl localhost:5000/api/v1/health
curl -X POST localhost:5000/api/v1/search -H 'Content-Type: application/json' \
  -d '{"query":"footwear for muddy trails","top_k":5,"mode":"hybrid","use_llm_parser":true,
       "filters":{"in_stock_only":true,"max_price":200},"ef_search":128}'
curl -X POST localhost:5000/api/v1/enrich -H 'Content-Type: application/json' \
  -d '{"title":"Acme Mudgrip Trail Running Shoes","category":"Trail Running","description":"Deep lugs"}'
curl 'localhost:5000/api/v1/evaluate?refresh=1'
curl -X POST localhost:5000/api/v1/index/build -H 'Content-Type: application/json' -d '{"use_llm":false}'
curl localhost:5000/api/v1/artifacts
```

Spec routes: `health`, `search`, `index/build`, `enrich`, `evaluate`, `artifacts`. Three additions used by the UI: `POST /api/v1/train`, `GET /api/v1/flow[?refresh=1]` (per-stage metrics + examples) and `GET /api/v1/logs?name=...&n=...` (log names are allow-listed). Invalid input returns 400 `{"error":"validation_error","details":[...]}`.

## Streamlit walkthrough

0. **End-to-End Flow** - Graphviz overview of all 7 stages annotated with live metrics, two worked examples per stage (with before/after, per-example flow charts for retrieval), and overall metrics incl. base vs fine-tuned deltas and per-category recall.
1. **Search Explorer** - click an example pill, choose mode / Top-K / efSearch / parser toggle / filters; product cards show score badges, metadata, an explanation and a latency bar.
2. **Model Comparison** - one query across BM25, BGE dense and Hybrid side by side; BM25 shows "0 hits" when keywords fail.
3. **Enrichment & Fine-Tuning** - enrich a custom SKU (before/after), sample synthetic pairs, start fine-tuning, view the loss curve.
4. **Evaluation & Visuals** - Plotly metrics, efSearch trade-off, summary CSV, gallery of every saved plot.
5. **Telemetry & API** - GPU/VRAM, HNSW parameters, Qwen3 health, log tails, request inspector.

The UI calls the Flask API at `API_URL`; if it is not running it transparently falls back to an in-process instance.

## Known limitations

* HNSW is CPU-only; the optional GPU index is exact flat search.
* Encoding uses SentenceTransformers' batching; explicit pinned-memory staging is not implemented.
* Training uses micro-batch 32 x 2 accumulation steps, so in-batch negatives are 31 per query (accumulation does not enlarge the negative pool).

## Note on committed artifacts

`outputs/` is committed except model weight files (`*.safetensors`, `*.bin`, `*.pt`; the fine-tuned BGE weights are ~1.3 GB, over GitHub's file limit).
On a fresh clone the encoder falls back to the base `BAAI/bge-large-en-v1.5` and rebuilds the index automatically; run `python -m src.trainer` to regenerate the fine-tuned checkpoint.

## Presentation

`presentation/Semantic_Concept_Search_Deck.pptx` - 51 slides: executive summary, high-level documentation and flow, the 7 stages with
metrics and two examples each, all five models compared across the flow, six Streamlit-screenshot scenarios, appendix and glossary.
Rebuild with `python presentation/collect_metrics.py` then `cd presentation && npm install && node build_deck.js`
(numbers are read from `outputs/metrics/` and `presentation/data/deck_metrics.json`). `presentation/check_fit.py` estimates text overflow with real font metrics.
