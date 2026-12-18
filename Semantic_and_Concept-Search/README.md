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

```mermaid
flowchart LR
  subgraph Offline
    G[data_generator<br/>500 SKUs + 60 gap queries] --> E[llm_enricher<br/>Qwen3 or rules]
    E --> ENC[BGEEncoder<br/>GPU bf16/fp16]
    ENC --> IDX[(FAISS HNSW<br/>outputs/models)]
    E --> P[training pairs] --> T[trainer<br/>MNRL / InfoNCE] --> FT[(bge-large-finetuned)]
    FT -.loaded by.-> ENC
  end
  subgraph Online
    Q[query] --> PQ[parse_query<br/>Qwen3 or rules]
    PQ --> D[dense: BGE + HNSW]
    PQ --> L[lexical: BM25]
    D --> R[RRF + filters]
    L --> R
  end
  IDX --> D
  R --> API[Flask API] --> UI[Streamlit UI]
  API --> OUT[(outputs/ logs, metrics, plots)]
```

```mermaid
sequenceDiagram
  participant UI as Streamlit
  participant API as Flask /api/v1/search
  participant LLM as Qwen3 (optional)
  participant GPU as BGE-large
  participant F as FAISS HNSW
  UI->>API: query, mode, filters, ef_search
  API->>LLM: parse + expand (falls back to rules if offline)
  API->>GPU: encode "Represent this sentence...: " + query
  GPU->>F: normalised vector
  F-->>API: top-k cosine scores
  API-->>UI: hits, explanations, parse/encode/ann/total ms
```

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
