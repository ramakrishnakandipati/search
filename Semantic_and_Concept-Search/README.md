# Semantic & Concept Search

GPU-accelerated retail search that closes the **vocabulary gap**: `"footwear for muddy trails"` finds
`Salomon Speedcross 6 Trail Running Shoes` with no keyword in common.

* **Dense retrieval** - `BAAI/bge-large-en-v1.5` (SentenceTransformers, bf16/fp16 on CUDA), asymmetric query prefix
* **ANN** - FAISS `IndexHNSWFlat` (M=32, efConstruction=200, inner product on L2-normalised vectors); GPU flat index used automatically when `faiss-gpu` is present, otherwise CPU HNSW
* **Local LLM** - `qwen3-coder-30b-a3b-instruct` over an OpenAI-compatible endpoint: catalog enrichment, synthetic training pairs, query parsing. **Every LLM step has a deterministic rule-based fallback**, so the whole system works with the server off.
* **Baselines** - BM25 (`rank_bm25`), BGE dense, Hybrid RRF (k=60) with metadata filters
* **Fine-tuning** - `MultipleNegativesRankingLoss` (InfoNCE), AMP, gradient accumulation
* **Flask API** (Swagger at `/apidocs`) and a **5-tab Streamlit UI**; all artifacts land in `outputs/`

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

Check with `curl http://localhost:8000/v1/models`. Health is probed with a 2 s timeout and cached for 30 s, so an offline server adds no per-request delay. Results record `source: llm|fallback`.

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
| `metrics/` | `eval_metrics.json`, `eval_metrics_summary.csv`, `latency_benchmark.csv`, `training_history.json` |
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

Spec routes: `health`, `search`, `index/build`, `enrich`, `evaluate`, `artifacts`. Two additions used by the UI: `POST /api/v1/train` and `GET /api/v1/logs?name=...&n=...` (log names are allow-listed). Invalid input returns 400 `{"error":"validation_error","details":[...]}`.

## Streamlit walkthrough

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
