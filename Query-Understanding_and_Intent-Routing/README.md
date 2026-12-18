# Query Understanding & Intent Routing (GPU)

Turns long, ambiguous e-commerce queries into **structured catalog filters**, a **residual semantic query** and a **vertical ranker routing decision**.

```
"under $50 red dress for summer wedding"
  hard_filters   : {category: Dresses, color: Red, price_max: 50}
  residual query : "summer wedding dress"
  routing target : ltr_apparel_v2          (student_onnx_gpu, 13 ms)
```

A small **DeBERTa-v3 + CRF student** serves traffic; a local **`qwen3-vl-30b-a3b-instruct`** teacher (OpenAI-compatible, text-only use) distils silver labels offline and handles low-confidence / long-tail queries online. If the teacher is unreachable the system degrades deterministically (hard filters become soft LTR boosts), so it never returns a zero-result page because of a bad parse.

## Architecture

```mermaid
flowchart LR
  Q[raw query] --> N[Normalizer<br/>case, spell, offsets]
  N --> S[Student: DeBERTa-v3 + CRF<br/>ONNX Runtime GPU / PyTorch CUDA]
  S -->|vertical probs + BIO tags| D{conf < 0.70<br/>or > 18 tokens?}
  D -- no --> G
  D -- yes, LLM on & reachable --> T[qwen3-vl-30b-a3b-instruct<br/>JSON-schema output]
  D -- yes, offline --> SD[soft downgrade:<br/>hard filters -> LTR boosts]
  T --> G[Taxonomy grounder<br/>exact / alias / fuzzy / TF-IDF cosine]
  SD --> G
  G --> P[price + negation parser<br/>residual query builder]
  P --> R[Router -> ltr_* ranker + catalog filters]
```

**Model** (`src/models/multitask_deberta.py`): `deberta-v3-small` -> (a) attention pooling -> dropout -> linear vertical head; (b) first-subword gather -> linear emissions -> **word-level, BIO-constrained, vectorized CRF**. Loss `CE(intent) + 0.5 * NLL_CRF`. A single temperature scalar (fitted on validation, clamped to >= 1 so calibration can only soften) gives the confidence used for fallback.

**ONNX** exports encoder + heads (`opset 17`, dynamic `batch_size / seq_len / n_words`); the CRF Viterbi runs on the host so the graph has no control flow. Providers: CUDA -> CPU (TensorRT is opt-in via `QU_ENABLE_TRT=1`).

`execution_path` is one of `student_onnx_gpu | student_pytorch_cuda | student_onnx_cpu | student_pytorch_cpu | student_heuristic | teacher_qwen3_fallback`; `filter_mode` is `hard` or `soft_boost`.

## Quick start

```bash
pip install -r requirements.txt            # CUDA torch build recommended
cp .env.example .env                       # optional: point LLM_BASE_URL at your Qwen server
bash scripts/run_e2e.sh                    # or: python scripts/run_e2e.py   (PowerShell)
python -m api.app                          # REST + Swagger UI: http://localhost:5000/apidocs
streamlit run ui/streamlit_app.py          # workbench:         http://localhost:8501
pytest -q
```

`run_e2e.sh`: build taxonomy/catalog -> generate data (+ teacher enrichment if online) -> distil -> train -> ONNX export/parity/benchmark -> pytest.

## API (port 5000)

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, active backend, teacher reachability, live GPU VRAM/util |
| `POST /api/v1/parse` | `{query, use_llm_fallback, confidence_threshold?}` -> intent, confidence, routing target, token spans, filters, residual, catalog preview, latency, execution path |
| `POST /api/v1/batch_parse` | GPU-batched backfill + aggregate summary and throughput |
| `POST /api/v1/distill` | live teacher annotation (503 `teacher_unavailable` when offline) |
| `GET/POST /api/v1/config` | taxonomy, runtime confidence threshold (0.50-0.95) |

Errors are always `{"error": {"code", "message", "details"}}` (422 validation, 400 bad body, 503 teacher, 500 unexpected).

## Streamlit workbench (port 8501)

Uses the Flask API when reachable, otherwise runs the router in-process.
1. **Query Inspector** - presets, NER chips, filters, residual, ranker, *noisy vs QU-routed* results
2. **Batch Analyzer** - CSV upload or 50 synthetic queries; intent mix, attribute coverage, fallback and zero-result rates
3. **Teacher Distillation** - prompt/schema viewer, annotate, append to `data/train.jsonl`
4. **Evaluation & Latency** - confusion matrix, per-tag span-F1, latency comparison
5. **GPU Telemetry & Config** - live VRAM/util/temp, threshold slider, taxonomy viewer

Screenshots: `outputs/screenshots/` (regenerate with `python scripts/capture_screenshots.py`).

## Measured results (RTX 3090, bf16 AMP, `deberta-v3-small`, 10 epochs / 62 s)

Data: 2,393 template-generated queries (1,915 / 239 / 239) + a 240-query **out-of-template** set (unseen lead-ins, "head-first, modifiers after" structure, heavier typos).

| Split | Intent acc | Intent macro-F1 | Entity span-F1 |
|---|---|---|---|
| val | 1.000 | 1.000 | 0.997 |
| test | 0.996 | 0.996 | 0.990 |
| **ood_test** | 0.996 | 0.997 | **0.907** |

OOD per-tag F1: PRICE 0.99, CATEGORY 1.00, OCCASION 0.98, MATERIAL 0.93, COLOR 0.80, BRAND 0.76, NEGATION 0.77 - the structural shift hurts the span-boundary-sensitive tags.

Latency (batch 8, 200 iters after 50 warm-up; numbers from `outputs/metrics/latency_benchmark.json`; GPU shared with other processes, so absolute values vary run to run):

| Backend | P50 ms | P95 ms | P99 ms | QPS |
|---|---|---|---|---|
| PyTorch eager fp32 | 17.05 | 20.64 | 21.84 | 472 |
| PyTorch AMP bf16 | 21.06 | 27.53 | 30.88 | 364 |
| **ONNX Runtime CUDA** | **5.91** | **6.91** | **7.84** | **1331** |

ONNX parity vs PyTorch: max |dlogit| 0.004, 100% argmax agreement. AMP is slower than fp32 here because short sequences at batch 8 are kernel-launch bound.

## Honest limitations

- **Metrics are on synthetic data** with exact template labels. Near-perfect in-distribution scores say the pipeline works, not that it generalises to real traffic; the OOD row is the more realistic signal. Confidence is high on this data (<1% of test queries fall below 0.70), so the fallback path is exercised by tests and by raising the threshold, not by this test set.
- **The Qwen teacher paths were not run against a real model** (none is served on this machine: port 11434 answers but lists no models, and the probe correctly treats that as offline). They are covered by tests against a local fake OpenAI-compatible server, plus the real offline path.
- The mock catalog has 150 items, so "zero-result" rates in the batch tab reflect sparsity as much as parsing quality.
- TensorRT EP and ONNX quantization are not enabled; the ONNX graph is fp32.

## Layout

```
configs/config.yaml   data/{taxonomy,sample_catalog}.json (+ generated *.jsonl)
src/utils/            gpu_monitor.py (CUDA, AMP dtype, pynvml), logger.py
src/data_gen/         synthetic_queries.py, llm_distiller.py
src/train/            dataset.py, trainer.py
src/models/           multitask_deberta.py, onnx_exporter.py
src/pipeline/         normalizer.py, taxonomy_grounder.py, backends.py, qu_router.py
api/                  app.py, schemas.py          ui/streamlit_app.py
scripts/              run_e2e.sh|py, build_taxonomy_catalog.py, capture_screenshots.py
tests/                test_pipeline.py, test_api.py (46 tests)
outputs/              checkpoints/ onnx/ plots/ metrics/ logs/ screenshots/
```
