# Query Understanding & Intent Routing (GPU)

Turns long, ambiguous e-commerce queries into **structured catalog filters**, a **residual semantic query** and a **vertical ranker routing decision**.

```
"under $50 red dress for summer wedding"
  hard_filters   : {category: Dresses, color: Red, price_max: 50}
  residual query : "summer wedding dress"
  routing target : ltr_apparel_v2          (student_onnx_gpu, 13 ms)
```

A small **DeBERTa-v3 + CRF student** serves traffic; a local **`qwen3-vl-30b-a3b-instruct`** teacher (OpenAI-compatible, text-only use) distils silver labels offline and handles low-confidence / long-tail queries online. If the teacher is unreachable the system degrades deterministically (hard filters become soft LTR boosts), so it never returns a zero-result page because of a bad parse.

## Contents

[Architecture](#architecture) · [Stage-by-stage walkthrough](#stage-by-stage-walkthrough) · [Quick start](#quick-start) · [API](#api-port-5000) · [Streamlit](#streamlit-workbench-port-8501) · [Training results](#measured-results-rtx-3090-bf16-amp-deberta-v3-small-10-epochs--62-s) · [Model comparison](#model-comparison) · [End-to-end flows](#end-to-end-flows) · [Limitations](#honest-limitations) · [Layout](#layout) · [Presentation](#presentation)

## Architecture

### 1. System view

Three planes share one codebase: an **offline plane** that prepares and validates models, an **online plane** that answers a query, and a **control plane** (API + Streamlit) that exposes and inspects both.

```mermaid
flowchart TB
  subgraph OFF["Offline plane (scripts/run_e2e.sh)"]
    direction LR
    TX["taxonomy + 150-item catalog<br/>build_taxonomy_catalog.py"] --> GEN["synthetic queries + BIO labels<br/>synthetic_queries.py"]
    GEN --> DIS["optional teacher relabel<br/>llm_distiller.py"]
    DIS --> TR["train DeBERTa + CRF<br/>bf16 AMP, early stop"]
    GEN --> TR
    TR --> CAL["temperature calibration"]
    CAL --> EXP["ONNX export + parity + benchmark"]
    EXP --> FLW["flows report<br/>src/flows.py"]
  end
  subgraph ON["Online plane (src/pipeline)"]
    direction LR
    NRM["Normalizer"] --> STU["Student backend<br/>ONNX GPU / PyTorch / heuristic"]
    STU --> DEC{"Fallback decision"}
    DEC --> GRD["Grounder + parsers"]
    GRD --> RTE["Router + catalog filter"]
  end
  subgraph CTL["Control plane"]
    direction LR
    API["Flask API + Swagger<br/>api/app.py"]
    UI["Streamlit workbench, 6 tabs<br/>ui/streamlit_app.py"]
  end
  EXP -. "model.onnx / checkpoint" .-> STU
  FLW -. "flows_report.json" .-> API
  API --> NRM
  UI --> API
  DEC -. "tail query" .-> LLM["Qwen3-VL teacher<br/>OpenAI-compatible"]
  LLM -.-> GRD
```

| Component | Responsibility | Code |
|---|---|---|
| Normalizer | case/punctuation cleanup, spell repair, offset-safe word tokens | `src/pipeline/normalizer.py` |
| Student | joint vertical classification + BIO tagging with calibrated confidence | `src/models/multitask_deberta.py`, `src/pipeline/backends.py` |
| Fallback decision | trust the student, call the teacher, or degrade to soft boosts | `src/pipeline/qu_router.py` |
| Grounder | map raw spans to canonical taxonomy values | `src/pipeline/taxonomy_grounder.py` |
| Router | build filters, residual query, ranker id; query the catalog | `src/pipeline/qu_router.py` |
| Teacher | silver labels offline; structured parse for tail queries online | `src/data_gen/llm_distiller.py` |
| Flows engine | per-stage metrics vs an oracle, traces, scorecard | `src/flows.py` |
| API / UI | REST + Swagger; 6-tab workbench | `api/`, `ui/` |

### 2. Online request: sequence

```mermaid
sequenceDiagram
  autonumber
  participant C as Client
  participant A as Flask API
  participant R as QURouter
  participant S as Student (ONNX GPU)
  participant T as Teacher (Qwen)
  participant K as Catalog
  C->>A: POST /api/v1/parse {query}
  A->>R: parse(query)
  R->>R: normalize, word tokens + offsets
  R->>S: infer(words)
  S-->>R: vertical probs, BIO tags, confidence
  alt conf >= 0.70 and tokens <= 18
    R->>R: keep student output
  else tail query and teacher reachable
    R->>T: JSON-schema parse request
    T-->>R: vertical + entities
  else tail query and teacher offline
    R->>R: mark soft downgrade
  end
  R->>R: ground spans, price + negation, residual, ranker
  R->>K: hard filters (or soft boosts)
  K-->>R: matches
  R-->>A: ParseResult
  A-->>C: JSON (filters, residual, routing_target, latency, execution_path)
```

### 3. The student model

```mermaid
flowchart LR
  W["words"] --> TOK["subword tokenizer<br/>word_ids alignment"]
  TOK --> ENC["DeBERTa-v3 encoder<br/>small 141 M / base 184 M"]
  ENC --> POOL["attention pooling<br/>+ dropout"]
  POOL --> VH["linear: 6 verticals"]
  VH --> TEMP["logits / temperature"]
  TEMP --> CONF["vertical + confidence"]
  ENC --> GAT["gather first subword<br/>of each word"]
  GAT --> EM["linear emissions<br/>15 BIO tags"]
  EM --> CRF["BIO-constrained CRF<br/>Viterbi on host"]
  CRF --> TAGS["BIO tag per word"]
```

* **One encoder, two heads.** The vertical head reads an attention-pooled sentence vector; the entity head reads one vector per *word* (the first sub-token), so BIO transitions are decided per word and subword splits cannot create illegal tags.
* **CRF.** A self-written, vectorized CRF (no extra dependency) with transitions masked to legal BIO moves (`I-X` only after `B-X`/`I-X`). It is verified against brute-force enumeration in the tests.
* **Loss.** `CE(vertical) + 0.5 · NLL_CRF`. Training uses bf16 autocast, AdamW (encoder 3e-5, heads 1e-3), cosine schedule and early stopping on `(intent macro-F1 + span-F1) / 2`.
* **Calibration.** One temperature scalar fitted on validation logits, clamped to ≥ 1 so it can only soften confidence. Without the clamp, a perfectly separable validation set drives T to ~0.08 and every confidence to 1.0, which would disable the fallback.
* **ONNX.** Encoder + both heads export at opset 17 with dynamic `batch_size / seq_len / n_words`; the CRF Viterbi runs on the host so the graph has no control flow. Providers: CUDA → CPU (TensorRT only with `QU_ENABLE_TRT=1`).

### 4. Fallback decision

```mermaid
flowchart TD
  A["student output<br/>confidence c, n tokens"] --> B{"c < 0.70<br/>or n > 18?"}
  B -- no --> OK["student_onnx_gpu<br/>filter_mode = hard"]
  B -- yes --> C{"use_llm_fallback<br/>and teacher listed in /models?"}
  C -- yes --> D["teacher_qwen3_fallback<br/>filter_mode = hard"]
  C -- no --> E["soft downgrade<br/>filter_mode = soft_boost"]
  E --> F["hard filters become LTR boosts<br/>route = ltr_general_v1"]
```

`execution_path` is one of `student_onnx_gpu | student_pytorch_cuda | student_onnx_cpu | student_pytorch_cpu | student_heuristic | teacher_qwen3_fallback`; `filter_mode` is `hard` or `soft_boost`. A server only counts as a reachable teacher if the configured model id appears in its `/models` list (port 11434 answering with an empty list is treated as offline).

## Stage-by-stage walkthrough

The five online stages, each with its own flow, inputs/outputs and the metric that guards it. Worked example throughout: **`under $50 red dress for summer wedding`**.

```mermaid
flowchart LR
  S0["raw query"] --> S1["1 Normalize"] --> S2["2 Student"] --> S3["3 Fallback decision"] --> S4["4 Ground, filter, route"] --> S5["5 Catalog"]
```

### Stage 1 · Normalize

```mermaid
flowchart LR
  A["raw string"] --> B["lowercase, strip punctuation"] --> C["split words, keep char offsets"] --> D{"word ≥ 5 letters and not in vocab?"}
  D -- yes --> E["rapidfuzz repair, ratio ≥ 82, same first letter"]
  D -- no --> F["keep"]
  E --> G["normalized words"]
  F --> G
```

1. Lowercase and strip punctuation, but keep `$`, digits and `-` so prices survive.
2. Split on whitespace and record each word's character offsets in the original string (used later to show spans and build the residual).
3. For words of ≥ 5 letters that are not in the taxonomy vocabulary, repair typos by fuzzy match (`burgandy` → `burgundy`, `headfones` → `headphones`). A repair is accepted only at similarity ≥ 82, with the same first letter and a length within ±1; words under 5 letters are never touched, which protects short brands and units.

*Output:* `["under", "$50", "red", "dress", "for", "summer", "wedding"]`. *Guard metrics:* tokens-corrected rate, offset integrity (1.000).

### Stage 2 · Student inference

```mermaid
flowchart LR
  A["words"] --> B["tokenize + word_ids"] --> C["DeBERTa encoder"] --> D["vertical head"] --> E["calibrated confidence"]
  C --> F["first-subword gather"] --> G["emissions"] --> H["CRF Viterbi"] --> I["BIO tags"]
```

1. Tokenize with the fast tokenizer; map sub-tokens back to words.
2. Run the encoder once; the vertical head gives 6 probabilities, the entity head gives 15-way emissions per word.
3. Divide logits by the fitted temperature; confidence = max probability.
4. Decode the best legal BIO path with the CRF.

*Output for the example:* `apparel_dresses` (conf 1.000) and `B-PRICE_EXPR I-PRICE_EXPR B-COLOR B-CATEGORY O B-OCCASION I-OCCASION`. *Guard metrics:* intent accuracy, span-F1, mean confidence, ms/query. The backend is chosen by `QU_BACKEND` (`auto` prefers ONNX GPU, then PyTorch, then the heuristic).

### Stage 3 · Fallback decision

```mermaid
flowchart LR
  A["confidence + token count"] --> B{"c < threshold<br/>or n > 18?"}
  B -- no --> C["pass through"]
  B -- yes --> D{"teacher reachable?"}
  D -- yes --> E["Qwen JSON-schema parse"]
  D -- no --> F["soft downgrade"]
```

For the example (conf 1.000, 7 tokens) nothing triggers. A 25-token ramble, or any query below the threshold (default 0.70, adjustable 0.50-0.95 from the API or the Telemetry tab), takes the teacher when available, otherwise the **soft downgrade**: hard filters are rewritten as ranking boosts and the route becomes `ltr_general_v1`, so a wrong parse cannot empty the page. *Guard metrics:* trigger rate, teacher-used rate, soft-downgrade rate.

### Stage 4 · Ground, parse, build filters, route

```mermaid
flowchart LR
  A["tagged spans"] --> B["grounder: exact, alias, contains, fuzzy, TF-IDF cosine"]
  A --> C["price parser: under / over / between / bucks / 2k"]
  A --> D["negation spans to exclude filters"]
  B --> E["hard filters + soft boosts"]
  C --> E
  D --> E
  E --> F["residual query = words not consumed"]
  E --> G["ranker lookup by vertical"]
```

1. **Ground** each span to a canonical value: exact → alias (crimson → Red) → contains → fuzzy → TF-IDF character n-gram cosine.
2. **Price** spans become `price_min` / `price_max`; **negation** spans become exclude filters; unmatched attribute spans become soft boosts.
3. **Residual query** = words not consumed by any filter, minus a small stop-list.
4. **Route** = ranker id of the predicted vertical.

*Output:* hard `{category: Dresses, color: Red, price_max: 50}`, soft `{occasion: Summer}`, residual `summer wedding dress`, route `ltr_apparel_v2`. *Guard metrics:* grounding coverage, hard-filter / exclude / residual exact match, ranker accuracy.

| Vertical | Ranker |
|---|---|
| apparel_dresses | `ltr_apparel_v2` |
| footwear_running | `ltr_footwear_v1` |
| electronics_audio | `ltr_electronics_v3` |
| home_furniture | `ltr_home_v1` |
| beauty_skincare | `ltr_beauty_v1` |
| general_fallback | `ltr_general_v1` |

### Stage 5 · Catalog retrieval

```mermaid
flowchart LR
  A{"filter_mode"} -- hard --> B["keep items matching all hard + exclude filters"]
  A -- soft_boost --> C["rank all items by number of boost matches"]
  B --> D["matched count + preview"]
  C --> D
```

Hard mode filters; soft mode ranks without removing. The response reports routed matches next to the naive keyword baseline (AND over the raw words), which is the demonstrable gain: on this 150-item catalog naive keyword search returns **zero** results for 100% of held-out queries versus 54.9% after routing (the oracle's own rate is ~56%, so the remainder reflects catalog sparsity). *Guard metrics:* zero-result rate (routed / oracle / naive), precision@8 vs oracle constraints.

Every response also carries `latency_ms`, `execution_path`, `fallback` reasons and the token spans. See [Stage-level metrics across flows](#stage-level-metrics-across-flows-default-stack-small-onnx-gpu) for the numbers per stage.

## Quick start

```bash
pip install -r requirements.txt            # CUDA torch build recommended
cp .env.example .env                       # optional: point LLM_BASE_URL at your Qwen server
bash scripts/run_e2e.sh                    # or: python scripts/run_e2e.py   (PowerShell)
python -m api.app                          # REST + Swagger UI: http://localhost:5000/apidocs
streamlit run ui/streamlit_app.py          # workbench:         http://localhost:8501
pytest -q
```

`run_e2e.sh`: build taxonomy/catalog -> generate data (+ teacher enrichment if online) -> distil -> train -> ONNX export/parity/benchmark -> **flows report + README flows section** -> pytest.

## API (port 5000)

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, active backend, teacher reachability, live GPU VRAM/util |
| `POST /api/v1/parse` | `{query, use_llm_fallback, confidence_threshold?}` -> intent, confidence, routing target, token spans, filters, residual, catalog preview, latency, execution path |
| `POST /api/v1/batch_parse` | GPU-batched backfill + aggregate summary and throughput |
| `POST /api/v1/distill` | live teacher annotation (503 `teacher_unavailable` when offline) |
| `GET/POST /api/v1/config` | taxonomy, runtime confidence threshold (0.50-0.95) |
| `GET /api/v1/flows` | saved end-to-end flows report (stage metrics, examples, scorecard); 404 until generated |
| `POST /api/v1/flows/trace` | stage-by-stage trace + per-stage ms for one query; `teacher: offline\|simulated` (simulated is NOT Qwen) |

Errors are always `{"error": {"code", "message", "details"}}` (422 validation, 400 bad body, 503 teacher, 500 unexpected).

## Streamlit workbench (port 8501)

Uses the Flask API when reachable, otherwise runs the router in-process.
1. **Query Inspector** - presets, NER chips, filters, residual, ranker, *noisy vs QU-routed* results
2. **Batch Analyzer** - CSV upload or 50 synthetic queries; intent mix, attribute coverage, fallback and zero-result rates
3. **Teacher Distillation** - prompt/schema viewer, annotate, append to `data/train.jsonl`
4. **Evaluation & Latency** - confusion matrix, per-tag span-F1, latency comparison
5. **GPU Telemetry & Config** - live VRAM/util/temp, threshold slider, taxonomy viewer
6. **End-to-End Flows** - overall scorecard, five flows (diagram, metrics at every stage, two worked examples each), recompute button and a live tracer for any query - see [End-to-end flows](#end-to-end-flows)

Screenshots (regenerate with `python scripts/capture_screenshots.py`): `outputs/screenshots/01_query_inspector.png`, `02_batch_analyzer.png`, `03_teacher_distillation.png`, `04_evaluation_latency.png`, `05_gpu_telemetry.png`, `06_end_to_end_overall.png`, `06a`-`06e` (one per flow).

![Query inspector](outputs/screenshots/01_query_inspector.png)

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

### How a query is assigned to a flow

```mermaid
flowchart TD
  Q["held-out query (479)"] --> N["optional typo noise p=0.5 (flow E)"]
  N --> S["student parse"]
  S --> G{"gold vertical = general_fallback?<br/>(no product category)"}
  G -- yes --> FD["Flow D: general intent"]
  G -- no --> T{"conf < threshold or > 18 tokens?"}
  T -- no --> FA["Flow A: confident path"]
  T -- "yes, teacher simulated" --> FB["Flow B: teacher fallback"]
  T -- "yes, teacher offline" --> FC["Flow C: soft downgrade"]
```

Flows are *evaluation scenarios*: A and D are populations of the natural traffic; B and C force the fallback by raising the threshold to 1.0 (the student is almost always above 0.70, so the natural trigger rate is only 0.4%); E re-runs the same queries with injected typos. Each flow reports metrics at all five stages, and the detail below shows two worked examples per flow with the per-stage output and milliseconds.

<!-- FLOWS:START -->
## End-to-end flows

Five flows cover the router from raw query to catalog results. Each reports **metrics at every stage** and **two worked examples**; an overall scorecard ties them together. Computed by `src/flows.py` on the **479 held-out queries** (test + out-of-template), shown in Streamlit tab **6 End-to-End Flows**, exposed at `GET /api/v1/flows` + `POST /api/v1/flows/trace`, and saved to `outputs/metrics/flows_report.json`. Numbers below are from that report (NVIDIA GeForce RTX 3090, student `onnx_gpu`, generated 2026-12-18T18:58:18+00:00).

> **Flow B uses a simulated teacher.** No real `qwen3-vl-30b-a3b-instruct` server is reachable on this machine, so flow B swaps in a dictionary-based stand-in that shares the grounding dictionary with the pipeline. Its near-perfect numbers are therefore circular and measure the *mechanics* of the fallback path, not Qwen quality or latency (the stand-in is instant). Every other flow uses the real student and the real (offline) teacher behaviour.

> Metrics compare against an **oracle** run of the same pipeline fed the gold BIO tags + gold vertical, so they isolate the student/fallback from the rule layers. Zero-result rates mostly reflect the 150-item mock catalog (the oracle's own zero-result rate is ~56%).

### Overall scorecard

| Metric | Value |
|---|---|
| intent accuracy | **1.000** |
| entity span f1 | **0.957** |
| hard filter exact match | **0.950** |
| exclude exact match | **0.925** |
| residual exact match | **0.954** |
| ranker accuracy | **1.000** |
| zero result rate routed | **0.549** |
| zero result rate naive keyword | **1.000** |
| precision at 8 vs oracle constraints | **0.921** |
| fallback trigger rate | **0.004** |
| latency single query p50 / p95 / p99 (ms) | **8.51 / 17.18 / 22.82** |
| batched throughput | **243.4 qps** |

| Flow | Teacher | Threshold | Typo noise | Population | Share |
|---|---|---|---|---|---|
| A · High-confidence student path | offline | 0.7 | 0.0 | 477 | 99.6% |
| B · Low confidence / long query → teacher fallback | simulated (not Qwen) | 1.0 | 0.0 | 479 | 100.0% |
| C · Low confidence, teacher offline → soft downgrade | offline | 1.0 | 0.0 | 479 | 100.0% |
| D · General intent (no product category) | offline | 0.7 | 0.0 | 24 | 5.0% |
| E · Noisy / typo queries | offline | 0.7 | 0.5 | 479 | 100.0% |

![Overall metrics](outputs/screenshots/06_end_to_end_overall.png)

### A · High-confidence student path

Confident, short query: the student's tags are trusted and every filter stays HARD.

Threshold **0.7**, teacher **offline**, population **477** queries (99.6% of the evaluation set).

```mermaid
flowchart LR
  Q["Raw query"]
  N["1 Normalize<br/>case, spell, offsets"]
  S["2 Student<br/>DeBERTa-v3 + CRF"]
  D["3 conf ≥ 0.70<br/>and ≤ 18 tokens"]
  G["4 Ground + parse price/negation<br/>residual query + route"]
  C["5 Catalog<br/>hard filters"]
  Q --> N
  N --> S
  S --> D
  D -->|"yes"| G
  G --> C
```

**Metrics at each stage**

| Stage | Metrics |
|---|---|
| 1 Normalize | mean ms per query **0.027**; tokens corrected rate **0.231**; offset integrity **1.000** |
| 2 Student inference | backend **onnx_gpu**; mean ms per query batched **0.525**; intent accuracy **1.000**; entity span f1 **0.957**; mean confidence **0.999**; share below 0.70 **0.000** |
| 3 Fallback decision | trigger rate **0.000**; by confidence **0.000**; by length gt 18 **0.000**; teacher used rate **0.000**; soft downgrade rate **0.000**; teacher **offline** |
| 4 Ground · filters · residual · route | entity ground coverage **0.994**; price parse rate **0.992**; fuzzy or cosine share **0.000**; hard filter exact match **0.954**; constraint recall hard or soft **0.981**; exclude exact match **0.924**; residual exact match **0.954**; ranker accuracy **1.000**; routed to general rate **0.050**; mean ms per query end to end **14.349** |
| 5 Catalog retrieval | zero result rate routed **0.551**; zero result rate naive keyword **1.000**; zero result rate oracle **0.564**; mean matches **5.4**; precision at 8 vs oracle constraints **0.928** |

**Worked examples**

*Example 1* - `under $50 red dress for summer wedding` (threshold 0.7)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.035 | `under $50 red dress for summer wedding` |
| 2 Student inference | 11.046 | apparel_dresses @ 1.0000; tags: under/B-PRICE_EXPR $50/I-PRICE_EXPR red/B-COLOR dress/B-CATEGORY summer/B-OCCASION wedding/I-OCCASION |
| 3 Fallback decision | 0.0 | path `student_onnx_gpu`; not triggered |
| 4 Ground · filters · residual · route | 1.369 | hard {"price_max": 50.0, "color": "Red", "category": "Dresses"}; exclude {}; soft {"occasion": "Summer"}; residual `summer wedding dress`; ranker `ltr_apparel_v2` |
| 5 Catalog retrieval | 0.139 | routed **3** vs naive keyword **0**; top: Reformation Midi Red Silk Dress ($44.99) |

End-to-end: **12.449 ms** (normalize + student + post-processing)

*Example 2* - `wireless noise canceling headphones under 150 not sony` (threshold 0.7)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.042 | `wireless noise canceling headphones under 150 not sony` |
| 2 Student inference | 8.232 | electronics_audio @ 1.0000; tags: headphones/B-CATEGORY under/B-PRICE_EXPR 150/I-PRICE_EXPR not/B-NEGATION sony/I-NEGATION |
| 3 Fallback decision | 0.0 | path `student_onnx_gpu`; not triggered |
| 4 Ground · filters · residual · route | 3.758 | hard {"category": "Headphones", "price_max": 150.0}; exclude {"brand": ["Sony"]}; soft {"attribute": ["wireless", "noise canceling"]}; residual `wireless noise canceling headphones`; ranker `ltr_electronics_v3` |
| 5 Catalog retrieval | 0.229 | routed **8** vs naive keyword **0**; top: JBL Air Blue Plastic Headphones ($79.99) |

End-to-end: **12.032 ms** (normalize + student + post-processing)

![A · High-confidence student path](outputs/screenshots/06a_flow_A_high_confidence.png)

### B · Low confidence / long query → teacher fallback

Confidence below threshold or > 18 tokens: the query goes to the teacher (JSON-schema Qwen). Here the teacher is SIMULATED.

Threshold **1.0**, teacher **simulated (not Qwen)**, population **479** queries (100.0% of the evaluation set).

```mermaid
flowchart LR
  Q["Raw query"]
  N["1 Normalize<br/>case, spell, offsets"]
  S["2 Student<br/>DeBERTa-v3 + CRF"]
  D["3 conf < thr<br/>or > 18 tokens"]
  T["Teacher qwen3-vl-30b-a3b<br/>JSON-schema tags (simulated here)"]
  G["4 Ground + filters<br/>residual + route"]
  C["5 Catalog<br/>hard filters"]
  Q --> N
  N --> S
  S --> D
  D -->|"yes, LLM on + reachable"| T
  T --> G
  G --> C
```

**Metrics at each stage**

| Stage | Metrics |
|---|---|
| 1 Normalize | mean ms per query **0.033**; tokens corrected rate **0.230**; offset integrity **1.000** |
| 2 Student inference | backend **onnx_gpu**; mean ms per query batched **0.764**; intent accuracy **1.000**; entity span f1 **0.957**; mean confidence **0.999**; share below 1.00 **1.000** |
| 3 Fallback decision | trigger rate **1.000**; by confidence **1.000**; by length gt 18 **0.004**; teacher used rate **1.000**; soft downgrade rate **0.000**; teacher **simulated (not Qwen)** |
| 4 Ground · filters · residual · route | entity ground coverage **1.000**; price parse rate **1.000**; fuzzy or cosine share **0.000**; hard filter exact match **1.000**; constraint recall hard or soft **1.000**; exclude exact match **1.000**; residual exact match **0.979**; ranker accuracy **1.000**; routed to general rate **0.050**; mean ms per query end to end **4.714** |
| 5 Catalog retrieval | zero result rate routed **0.564**; zero result rate naive keyword **1.000**; zero result rate oracle **0.564**; mean matches **5.2**; precision at 8 vs oracle constraints **1.000** |

**Worked examples**

*Example 1* - `waterproof trail running shoes size 10` (threshold 1.0, **simulated teacher**)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.053 | `waterproof trail running shoes size 10` |
| 2 Student inference | 6.646 | footwear_running @ 1.0000; tags: trail/B-CATEGORY running/I-CATEGORY shoes/I-CATEGORY |
| 3 Fallback decision | 0.131 | path `teacher_qwen3_fallback`; triggered: confidence 1.0000 < 1.0000 |
| 4 Ground · filters · residual · route | 2.053 | hard {"category": "Running Shoes"}; exclude {}; soft {"attribute": ["waterproof"]}; residual `waterproof trail running shoes size 10`; ranker `ltr_footwear_v1` |
| 5 Catalog retrieval | 0.106 | routed **29** vs naive keyword **0**; top: Brooks Trail Blue Mesh Running Shoes ($119.99) |

End-to-end: **8.883 ms** (normalize + student + post-processing)

*Example 2* - `i am looking for a really nice burgundy midi dress for my friend's summer wedding next month under $60 not sleeveless please thanks a lot` (threshold 0.7, **simulated teacher**)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.138 | `i am looking for a really nice burgundy midi dress for my friend's summer wedding next month under $60 not sleeveless please thanks a lot` |
| 2 Student inference | 7.332 | apparel_dresses @ 1.0000; tags: burgundy/B-COLOR midi/B-CATEGORY dress/I-CATEGORY summer/B-OCCASION wedding/I-OCCASION under/B-PRICE_EXPR $60/I-PRICE_EXPR not/B-NEGATION sleeveless/I-NEGATION |
| 3 Fallback decision | 3.107 | path `teacher_qwen3_fallback`; triggered: 25 tokens > 18 |
| 4 Ground · filters · residual · route | 12.87 | hard {"color": "Red", "category": "Dresses", "price_max": 60.0}; exclude {"attribute": ["sleeveless"]}; soft {"occasion": "Summer"}; residual `friend's summer wedding next month midi dress`; ranker `ltr_apparel_v2` |
| 5 Catalog retrieval | 0.194 | routed **2** vs naive keyword **0**; top: Reformation Midi Red Silk Dress ($44.99) |

End-to-end: **23.447 ms** (normalize + student + post-processing)

![B · Low confidence / long query → teacher fallback](outputs/screenshots/06b_flow_B_teacher_fallback.png)

### C · Low confidence, teacher offline → soft downgrade

Same trigger, but the teacher is unreachable: hard filters become soft LTR boosts and routing goes to the general ranker, so the page can't be empty.

Threshold **1.0**, teacher **offline**, population **479** queries (100.0% of the evaluation set).

```mermaid
flowchart LR
  Q["Raw query"]
  N["1 Normalize<br/>case, spell, offsets"]
  S["2 Student<br/>DeBERTa-v3 + CRF"]
  D["3 conf < thr<br/>or > 18 tokens"]
  X["Teacher offline"]
  W["Soft downgrade<br/>filters → boosts<br/>route ltr_general_v1"]
  C["5 Catalog<br/>soft-boost ranking"]
  Q --> N
  N --> S
  S --> D
  D -->|"yes"| X
  X -->|"unreachable"| W
  W --> C
```

**Metrics at each stage**

| Stage | Metrics |
|---|---|
| 1 Normalize | mean ms per query **0.033**; tokens corrected rate **0.230**; offset integrity **1.000** |
| 2 Student inference | backend **onnx_gpu**; mean ms per query batched **0.660**; intent accuracy **1.000**; entity span f1 **0.957**; mean confidence **0.999**; share below 1.00 **1.000** |
| 3 Fallback decision | trigger rate **1.000**; by confidence **1.000**; by length gt 18 **0.004**; teacher used rate **0.000**; soft downgrade rate **0.983**; teacher **offline** |
| 4 Ground · filters · residual · route | entity ground coverage **0.994**; price parse rate **0.992**; fuzzy or cosine share **0.000**; hard filter exact match **0.017**; constraint recall hard or soft **0.981**; exclude exact match **0.925**; residual exact match **0.954**; ranker accuracy **0.050**; routed to general rate **1.000**; mean ms per query end to end **4.429** |
| 5 Catalog retrieval | zero result rate routed **0.000**; zero result rate naive keyword **1.000**; zero result rate oracle **0.564**; mean matches **146.6**; precision at 8 vs oracle constraints **0.188** |

**Worked examples**

*Example 1* - `crimson maxi dress below 80 bucks without sleeveless` (threshold 1.0)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.039 | `crimson maxi dress below 80 bucks without sleeveless` |
| 2 Student inference | 7.056 | apparel_dresses @ 1.0000; tags: crimson/B-COLOR maxi/B-CATEGORY dress/I-CATEGORY below/B-PRICE_EXPR 80/I-PRICE_EXPR bucks/I-PRICE_EXPR without/B-NEGATION sleeveless/I-NEGATION |
| 3 Fallback decision | 0.003 | path `student_onnx_gpu`; triggered: confidence 1.0000 < 1.0000; hard filters downgraded to soft LTR boosts |
| 4 Ground · filters · residual · route | 4.617 | hard {}; exclude {"attribute": ["sleeveless"]}; soft {"color": "Red", "category": "Dresses", "price_max": 80.0}; residual `maxi dress`; ranker `ltr_general_v1` |
| 5 Catalog retrieval | 0.346 | routed **139** vs naive keyword **0**; top: Reformation Midi Red Silk Dress ($44.99) |

End-to-end: **11.715 ms** (normalize + student + post-processing)

*Example 2* - `cerave fragrance free moisturizer between $10 and $25` (threshold 1.0)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.044 | `cerave fragrance free moisturizer between $10 and $25` |
| 2 Student inference | 6.331 | beauty_skincare @ 1.0000; tags: cerave/B-BRAND moisturizer/B-CATEGORY between/B-PRICE_EXPR $10/I-PRICE_EXPR and/I-PRICE_EXPR $25/I-PRICE_EXPR |
| 3 Fallback decision | 0.002 | path `student_onnx_gpu`; triggered: confidence 1.0000 < 1.0000; hard filters downgraded to soft LTR boosts |
| 4 Ground · filters · residual · route | 0.582 | hard {}; exclude {}; soft {"attribute": ["fragrance free"], "brand": "CeraVe", "category": "Moisturizers", "price_min": 10.0, "price_max": 25.0}; residual `fragrance moisturizer`; ranker `ltr_general_v1` |
| 5 Catalog retrieval | 0.312 | routed **150** vs naive keyword **0**; top: CeraVe Brightening Yellow Plastic Sunscreen SPF 50 ($24.99) |

End-to-end: **6.959 ms** (normalize + student + post-processing)

![C · Low confidence, teacher offline → soft downgrade](outputs/screenshots/06c_flow_C_soft_downgrade.png)

### D · General intent (no product category)

Gifts, browsing and price/color-only queries have no category: routed to the general ranker, with any price/color kept as constraints.

Threshold **0.7**, teacher **offline**, population **24** queries (5.0% of the evaluation set).

```mermaid
flowchart LR
  Q["Raw query"]
  N["1 Normalize<br/>case, spell, offsets"]
  S["2 Student<br/>DeBERTa-v3 + CRF"]
  V["vertical = general_fallback"]
  G["4 Ground price/color<br/>no category"]
  R["route ltr_general_v1"]
  C["5 Catalog"]
  Q --> N
  N --> S
  S --> V
  V --> G
  G --> R
  R --> C
```

**Metrics at each stage**

| Stage | Metrics |
|---|---|
| 1 Normalize | mean ms per query **0.033**; tokens corrected rate **0.000**; offset integrity **1.000** |
| 2 Student inference | backend **onnx_gpu**; mean ms per query batched **0.704**; intent accuracy **1.000**; entity span f1 **0.933**; mean confidence **0.983**; share below 0.70 **0.000** |
| 3 Fallback decision | trigger rate **0.000**; by confidence **0.000**; by length gt 18 **0.000**; teacher used rate **0.000**; soft downgrade rate **0.000**; teacher **offline** |
| 4 Ground · filters · residual · route | entity ground coverage **0.875**; price parse rate **1.000**; fuzzy or cosine share **0.000**; hard filter exact match **1.000**; constraint recall hard or soft **1.000**; exclude exact match **1.000**; residual exact match **1.000**; ranker accuracy **1.000**; routed to general rate **1.000**; mean ms per query end to end **3.998** |
| 5 Catalog retrieval | zero result rate routed **0.083**; zero result rate naive keyword **1.000**; zero result rate oracle **0.083**; mean matches **60.8**; precision at 8 vs oracle constraints **1.000** |

**Worked examples**

*Example 1* - `gift for my mom` (threshold 0.7)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.039 | `gift for my mom` |
| 2 Student inference | 9.104 | general_fallback @ 0.9944; tags:  |
| 3 Fallback decision | 0.0 | path `student_onnx_gpu`; not triggered |
| 4 Ground · filters · residual · route | 5.321 | hard {}; exclude {}; soft {}; residual `gift mom`; ranker `ltr_general_v1` |
| 5 Catalog retrieval | 0.078 | routed **150** vs naive keyword **0**; top: Anthropologie Slip Blue Linen Dress ($64.99) |

End-to-end: **14.464 ms** (normalize + student + post-processing)

*Example 2* - `gray things between $40 and $120` (threshold 0.7)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.074 | `gray things between $40 and $120` |
| 2 Student inference | 7.672 | general_fallback @ 1.0000; tags: gray/B-COLOR between/B-PRICE_EXPR $40/I-PRICE_EXPR and/I-PRICE_EXPR $120/I-PRICE_EXPR |
| 3 Fallback decision | 0.0 | path `student_onnx_gpu`; not triggered |
| 4 Ground · filters · residual · route | 1.146 | hard {"color": "Gray", "price_min": 40.0, "price_max": 120.0}; exclude {}; soft {}; residual ``; ranker `ltr_general_v1` |
| 5 Catalog retrieval | 0.097 | routed **7** vs naive keyword **0**; top: Nike Trail Gray Polyester Running Shoes ($99.99) |

End-to-end: **8.892 ms** (normalize + student + post-processing)

![D · General intent (no product category)](outputs/screenshots/06d_flow_D_general_intent.png)

### E · Noisy / typo queries

Misspelled queries: the normalizer repairs long vocabulary words, the DeBERTa tokenizer + CRF absorb the rest, grounding uses fuzzy/cosine matching.

Threshold **0.7**, teacher **offline**, population **479** queries (100.0% of the evaluation set).

```mermaid
flowchart LR
  Q["Typo query"]
  N["1 Normalize<br/>case, spell, offsets"]
  S["2 Student<br/>DeBERTa-v3 + CRF"]
  F["Fuzzy grounding<br/>rapidfuzz + TF-IDF cosine"]
  G["4 Filters + residual<br/>route"]
  C["5 Catalog"]
  Q --> N
  N -->|"repaired tokens"| S
  S --> F
  F --> G
  G --> C
```

**Metrics at each stage**

| Stage | Metrics |
|---|---|
| 1 Normalize | mean ms per query **0.067**; tokens corrected rate **0.772**; offset integrity **1.000** |
| 2 Student inference | backend **onnx_gpu**; mean ms per query batched **0.764**; intent accuracy **0.996**; entity span f1 **0.952**; mean confidence **0.997**; share below 0.70 **0.002** |
| 3 Fallback decision | trigger rate **0.006**; by confidence **0.002**; by length gt 18 **0.004**; teacher used rate **0.000**; soft downgrade rate **0.006**; teacher **offline** |
| 4 Ground · filters · residual · route | entity ground coverage **0.984**; price parse rate **0.992**; fuzzy or cosine share **0.009**; hard filter exact match **0.935**; constraint recall hard or soft **0.976**; exclude exact match **0.921**; residual exact match **0.787**; ranker accuracy **0.996**; routed to general rate **0.052**; mean ms per query end to end **4.511** |
| 5 Catalog retrieval | zero result rate routed **0.547**; zero result rate naive keyword **1.000**; zero result rate oracle **0.564**; mean matches **6.3**; precision at 8 vs oracle constraints **0.910** |

**Worked examples**

*Example 1* - `burgandy sleevless dres between $30 and $60` (threshold 0.7)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.094 | `burgundy sleeveless dres between $30 and $60` (corrected) |
| 2 Student inference | 7.006 | apparel_dresses @ 0.9969; tags: burgundy/B-COLOR dres/B-CATEGORY between/B-PRICE_EXPR $30/I-PRICE_EXPR and/I-PRICE_EXPR $60/I-PRICE_EXPR |
| 3 Fallback decision | 0.0 | path `student_onnx_gpu`; not triggered |
| 4 Ground · filters · residual · route | 0.473 | hard {"color": "Red", "category": "Dresses", "price_min": 30.0, "price_max": 60.0}; exclude {}; soft {"attribute": ["sleeveless"]}; residual `sleeveless dres`; ranker `ltr_apparel_v2` |
| 5 Catalog retrieval | 0.122 | routed **3** vs naive keyword **0**; top: Zara Maxi Red Cotton Dress ($39.99) |

End-to-end: **7.573 ms** (normalize + student + post-processing)

*Example 2* - `wireles noise cancelling headfones not sonny` (threshold 0.7)

| Stage | ms | Output |
|---|---|---|
| 1 Normalize | 0.115 | `wireless noise canceling headphones not sonny` (corrected) |
| 2 Student inference | 6.266 | electronics_audio @ 1.0000; tags: headphones/B-CATEGORY not/B-NEGATION sonny/I-NEGATION |
| 3 Fallback decision | 0.0 | path `student_onnx_gpu`; not triggered |
| 4 Ground · filters · residual · route | 2.662 | hard {"category": "Headphones"}; exclude {"brand": ["Sony"]}; soft {"attribute": ["wireless", "noise canceling"]}; residual `wireless noise canceling headphones`; ranker `ltr_electronics_v3` |
| 5 Catalog retrieval | 0.14 | routed **16** vs naive keyword **0**; top: JBL Air Blue Plastic Headphones ($79.99) |

End-to-end: **9.043 ms** (normalize + student + post-processing)

![E · Noisy / typo queries](outputs/screenshots/06e_flow_E_noisy_queries.png)

<!-- FLOWS:END -->

## Model comparison

Four models were run through the same five flows on the same 479 held-out queries (test + out-of-template), so every number below is comparable. The tables are generated by `python scripts/render_readme_models.py` from `outputs/metrics/model_comparison.json` (produced by `python scripts/compare_models.py`); the larger student is trained with `python -m src.train.trainer --backbone microsoft/deberta-v3-base --tag base`, which leaves the default checkpoint untouched.

<!-- MODELS:START -->

### Models at a glance

| Model | Role | Params | Training | Serving status |
|---|---|---|---|---|
| **small · ONNX GPU** | default student, ONNX Runtime graph | 141.3 M | 10 epochs, 62 s | default online backend |
| **small · PyTorch** | same weights, PyTorch eager | 141.3 M | 10 epochs, 62 s | fallback backend |
| **base · PyTorch** | larger student (deberta-v3-base) | 183.8 M | 11 epochs, 120 s | comparison only; not exported to ONNX |
| **dictionary heuristic** | dictionary tagger (no ML) | 0 | none | no-checkpoint fallback / test double |
| **Qwen3-VL-30B-A3B-Instruct (teacher)** | silver labels + tail-query fallback | 30 B total (MoE, ~3 B active) | n/a | **integrated but not run** (no server reachable) |
| **keyword search (baseline)** | AND-match on titles | - | - | reference for zero-result rate |

### Quality: every model on the same 479 held-out queries

Bold = best in column. End-to-end columns compare each model's full-pipeline output with the oracle (same pipeline fed gold tags).

| Model | Intent acc | Span-F1 test | Span-F1 OOD | Hard-filter EM | Exclude EM | Residual EM | Ranker acc | Precision@8 |
|---|---|---|---|---|---|---|---|---|
| small · ONNX GPU | **1.000** | 0.990 | 0.905 | 0.950 | 0.925 | 0.954 | **1.000** | 0.921 |
| small · PyTorch | **1.000** | 0.990 | 0.906 | 0.950 | 0.925 | 0.954 | **1.000** | 0.921 |
| base · PyTorch | 0.996 | **0.994** | **0.970** | 0.990 | 0.996 | 0.965 | 0.998 | 0.983 |
| dictionary heuristic | **1.000** | 0.948 | 0.927 | **0.996** | **1.000** | **0.979** | **1.000** | **0.992** |

![Quality comparison](outputs/plots/model_comparison_quality.png)

**Per-tag span-F1, in-template test**

| Tag | small · ONNX GPU | small · PyTorch | base · PyTorch | dictionary heuristic |
|---|---|---|---|---|
| BRAND | 0.976 | 0.976 | **0.991** | 0.961 |
| CATEGORY | 0.985 | 0.985 | **0.991** | 0.946 |
| COLOR | **0.991** | **0.991** | **0.991** | 0.988 |
| MATERIAL | 0.973 | 0.973 | **0.982** | 0.973 |
| NEGATION | **1.000** | **1.000** | **1.000** | 0.677 |
| OCCASION | **1.000** | **1.000** | **1.000** | 0.964 |
| PRICE_EXPR | **1.000** | **1.000** | **1.000** | 0.988 |
| ALL | 0.990 | 0.990 | **0.994** | 0.948 |

**Per-tag span-F1, out-of-template (OOD)**

| Tag | small · ONNX GPU | small · PyTorch | base · PyTorch | dictionary heuristic |
|---|---|---|---|---|
| BRAND | 0.765 | 0.765 | **0.954** | 0.947 |
| CATEGORY | 0.996 | 0.996 | **0.998** | 0.943 |
| COLOR | 0.791 | 0.797 | **0.994** | 0.981 |
| MATERIAL | 0.931 | 0.931 | 0.953 | **0.962** |
| NEGATION | 0.769 | 0.769 | **0.992** | 0.632 |
| OCCASION | **0.984** | **0.984** | 0.884 | 0.914 |
| PRICE_EXPR | 0.988 | 0.988 | **1.000** | 0.976 |
| ALL | 0.905 | 0.906 | **0.970** | 0.927 |

### Speed and cost

| Model · backend | Encoder P50 ms (batch 8) | P95 | P99 | Pipeline P50 ms (1 query) | Pipeline P99 | Batched QPS |
|---|---|---|---|---|---|---|
| small · ONNX GPU | 5.91 | 6.91 | 7.84 | 8.0 | 15.6 | 242 |
| small · eager fp32 | 7.62 | 9.01 | 11.17 | 13.9 | 22.7 | 274 |
| small · AMP bf16 | 10.30 | 11.96 | 15.08 | 13.9 | 22.7 | 274 |
| base · eager fp32 | 14.12 | 15.96 | 16.86 | 22.1 | 30.3 | 253 |
| base · AMP bf16 | 17.09 | 19.96 | 22.63 | 22.1 | 30.3 | 253 |
| heuristic (no encoder) | - | - | - | 1.8 | 8.2 | 283 |

![Latency comparison](outputs/plots/model_comparison_latency.png)

### Comparison across flows

Hard-filter exact match / precision@8 vs oracle, per flow and model (same populations and thresholds for every model).

| Flow | small · ONNX GPU (EM / P@8) | small · PyTorch (EM / P@8) | base · PyTorch (EM / P@8) | dictionary heuristic (EM / P@8) |
|---|---|---|---|---|
| **A** | 0.954 / 0.928 | 0.954 / 0.928 | 0.994 / 0.991 | 1.000 / 1.000 |
| **B** | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| **C** | 0.017 / 0.188 | 0.017 / 0.188 | 0.017 / 0.197 | 0.017 / 0.194 |
| **D** | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| **E** | 0.935 / 0.910 | 0.935 / 0.907 | 0.977 / 0.970 | 0.960 / 0.968 |

### Stage-level metrics across flows (default stack: small, ONNX GPU)

| Stage | Metric | Flow A | Flow B | Flow C | Flow D | Flow E |
|---|---|---|---|---|---|---|
| 1 Normalize | tokens corrected rate | 0.231 | 0.230 | 0.230 | 0.000 | 0.772 |
| 1 Normalize | mean ms per query | 0.027 | 0.033 | 0.033 | 0.033 | 0.067 |
| 2 Student | intent accuracy | 1.000 | 1.000 | 1.000 | 1.000 | 0.996 |
| 2 Student | entity span f1 | 0.957 | 0.957 | 0.957 | 0.933 | 0.952 |
| 2 Student | mean confidence | 0.999 | 0.999 | 0.999 | 0.983 | 0.997 |
| 3 Fallback | trigger rate | 0.000 | 1.000 | 1.000 | 0.000 | 0.006 |
| 3 Fallback | teacher used rate | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| 3 Fallback | soft downgrade rate | 0.000 | 0.000 | 0.983 | 0.000 | 0.006 |
| 4 Ground/route | entity ground coverage | 0.994 | 1.000 | 0.994 | 0.875 | 0.984 |
| 4 Ground/route | hard filter exact match | 0.954 | 1.000 | 0.017 | 1.000 | 0.935 |
| 4 Ground/route | exclude exact match | 0.924 | 1.000 | 0.925 | 1.000 | 0.921 |
| 4 Ground/route | residual exact match | 0.954 | 0.979 | 0.954 | 1.000 | 0.787 |
| 4 Ground/route | ranker accuracy | 1.000 | 1.000 | 0.050 | 1.000 | 0.996 |
| 5 Catalog | zero result rate routed | 0.551 | 0.564 | 0.000 | 0.083 | 0.547 |
| 5 Catalog | precision at 8 vs oracle constraints | 0.928 | 1.000 | 0.188 | 1.000 | 0.910 |

<!-- MODELS:END -->

### How to read this

* **Student size matters on unseen phrasing, not on templates.** On in-template test queries small and base are within half a point of span-F1; on the out-of-template set base leads by roughly 6-7 points and by ~4 points of end-to-end hard-filter match. The gap comes from BRAND, COLOR and NEGATION spans, where the small model loses boundaries when sentence structure changes; base also costs ~1.9x encoder latency (about 14 vs 7.6 ms at batch 8 on PyTorch).
* **ONNX vs PyTorch is a pure speed trade.** The two small rows share weights, so quality is identical up to numeric noise (parity: max |Δlogit| 0.004, 100% argmax agreement); ONNX Runtime on CUDA is ~1.3x faster than eager fp32 at batch 8. bf16 autocast is *slower* than fp32 here: sequences are short, so kernel-launch overhead dominates.
* **The dictionary heuristic is not "better".** It wins several end-to-end columns only because the synthetic data and the heuristic share one taxonomy dictionary, so the test is circular. Where language is not a lookup it fails: NEGATION F1 is 0.63-0.68 versus 0.99-1.00 for the base model on test, and its confidence is a constant (~0.92) so it cannot drive a meaningful fallback threshold. Keep it as a no-checkpoint safety net and a test double, not as the production model. Judging the ML students against it needs real, human-labelled query logs.
* **The Qwen3-VL teacher is unmeasured.** No server was reachable on this machine. Its client, schema, BIO alignment and fallback logic are tested against a fake OpenAI-compatible server, and flow B swaps in a clearly-labelled simulated teacher (the heuristic) so the mechanics are demonstrable, but nothing here says how accurate or fast the real 30B model is.
* **Flow C is low by design.** Hard-filter match of ~0.017 for every model is the cost of the soft downgrade (filters become boosts), traded for a 0% zero-result rate and 0.98 constraint recall.
* **Flow D is small** (24 queries): one query moves a cell by ~4 points.

**Choosing a model:** serve *small · ONNX GPU* when latency and footprint dominate (default); choose *base* when brand/negation correctness on varied phrasing matters more than ~7 ms per batch; keep the *heuristic* as the guaranteed fallback; add the *Qwen teacher* only for tail queries and offline relabelling, after measuring it.

## Presentation

A 50-slide deck (PPTX + PDF) in [`presentation/`](presentation/) covers the end-to-end flow, all models, overall / flow / stage metrics, a Streamlit screenshot story, appendix, glossary and abbreviations. Rebuild with `python presentation/build_deck.py`.

## Honest limitations

- **Metrics are on synthetic data** with exact template labels. Near-perfect in-distribution scores say the pipeline works, not that it generalises to real traffic; the OOD row is the more realistic signal. Confidence is high on this data (<1% of test queries fall below 0.70), so the fallback path is exercised by tests and by raising the threshold, not by this test set.
- **Flow B's teacher is simulated** (a dictionary tagger sharing the grounding dictionary), so its near-perfect numbers are circular; see the note in [End-to-end flows](#end-to-end-flows).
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
src/flows.py          end-to-end flows: stage metrics vs oracle, traces, simulated teacher, scorecard
api/                  app.py, schemas.py          ui/streamlit_app.py
scripts/              run_e2e.sh|py, build_taxonomy_catalog.py, capture_screenshots.py, render_readme_flows.py,
                      compare_models.py, render_readme_models.py
presentation/         50-slide deck (pptx + pdf), build_deck.py, data/, assets/
tests/                test_pipeline.py, test_api.py, test_flows.py (53 tests)
outputs/              checkpoints/ onnx/ plots/ metrics/ logs/ screenshots/
```

