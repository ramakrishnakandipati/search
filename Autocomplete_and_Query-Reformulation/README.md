# Autocomplete & Zero-Result Query Reformulation (GPU)

Two-tier e-commerce search assistant:

* **Tier 1 – Typeahead:** CTR/CVR/stock-weighted radix trie with precomputed top-k per node, zero-hit guardrail and SymSpell fuzzy-prefix recovery (~0.01 ms/lookup).
* **Tier 2 – Zero-result reformulation cascade:** `Trie/SymSpell → T5-small (GPU) → FAISS nearest high-yield query → local Qwen3-VL`, every candidate validated against the catalog (hits ≥ 1) and a **semantic-drift guardrail** (cosine ≥ 0.70).

```mermaid
flowchart LR
  U[user query] --> H{catalog hits >= min_hits?}
  H -- yes --> R[results]
  H -- no --> S1[1 Trie + SymSpell compound correction]
  S1 -->|valid| W[winner]
  S1 -->|no| S2[2 T5-small GPU beam x4]
  S2 -->|valid| W
  S2 -->|no| S3[3 FAISS nearest high-yield query]
  S3 -->|valid| W
  S3 -->|no| S4[4 Qwen3-VL JSON relax / rule fallback]
  S4 -->|valid| W
  S4 -->|no| X[unresolved: never force a drifted rewrite]
  W --> V[validate: hits>=1 and cos>=0.70] --> R
```

## Setup
```bash
pip install -r requirements.txt           # torch must be a CUDA build (tested: 2.15.0+cu132, RTX 3090)
cp .env.example .env                       # LOCAL_LLM_BASE_URL / LOCAL_LLM_MODEL / CUDA_VISIBLE_DEVICES
python scripts/run_e2e_pipeline.py         # data -> validate -> train T5 -> trie -> FAISS -> eval -> plots (~3 min)
pytest -q                                  # 34 tests
python -m src.api.app                      # API on :5055, Swagger at /apidocs
streamlit run src/ui/streamlit_app.py      # 5-tab workbench
python -m src.flows                        # (also run by the pipeline) 8-flow report -> outputs/metrics/flows_report.json
python scripts/render_readme_flows.py      # refresh the flows section of this README from that report
python scripts/verify_apps.py              # starts both, asserts every endpoint, Playwright screenshots (tabs + 8 flows)
```
Pipeline flags: `--skip-train`, `--epochs N`, `--use-llm-teacher` (adds hard pairs from the local Qwen3-VL when it is reachable).

## GPU acceleration details
| Component | How |
|---|---|
| T5-small training / inference | CUDA, `torch.autocast(bfloat16)`, AdamW, linear warmup, grad-clip, best-val-loss checkpoint, beam search (4 beams, length-normalised confidence), GPU-synchronised timing. `GradScaler` is wired in and activates only for `float16`. BF16 is used because T5 overflows in FP16 and Ampere supports BF16. |
| BGE-small-en-v1.5 | CUDA, FP16 weights, batch 256, normalised embeddings. |
| FAISS | **`faiss-cpu`** (no official Windows `faiss-gpu` wheel). Code tries `index_cpu_to_gpu` when `faiss-gpu` is installed and falls back to CPU automatically; with 2.7k vectors a flat IP index is sub-millisecond anyway. |
| Local LLM | OpenAI-compatible `/chat/completions` with `json_schema` response format, health probe, LRU cache (`outputs/models/llm_rewrite_cache.json`) and a deterministic rule fallback (same output contract) when the server is offline. |

## Repository layout
See the tree in the task spec; extra modules: `src/config.py`, `src/services.py` (loads all artifacts once), `src/data/catalog.py` (inverted-index search backend). Everything generated lands in `outputs/` (`data/ models/ metrics/ plots/ logs/ screenshots/`).

## API (Flask + Flasgger, port 5055)
All responses carry `X-Latency-Ms` and `X-Request-ID`; inputs are validated with Pydantic (400 on error).
```bash
curl localhost:5055/health
curl "localhost:5055/api/v1/autocomplete?q=wirles%20headp&k=5&fuzzy=true"
curl -X POST localhost:5055/api/v1/search -H "Content-Type: application/json" \
  -d '{"query":"mens size 11.5 waterproof neon yellow goretex trail running shoes under $40"}'
curl -X POST localhost:5055/api/v1/reformulate -H "Content-Type: application/json" \
  -d '{"query":"bow flex dumb bells","mode":"cascade"}'      # mode: cascade|trie|t5|faiss|llm
curl localhost:5055/api/v1/metrics
```
Example `/search` result (real run): `winning_stage: t5`, `rewritten_query: "waterproof goretex trail running shoes"`, `semantic_similarity: 0.86`, plus the full per-stage `trace`.

## Streamlit workbench (6 tabs)
1. **Typeahead & Search** – suggestions with CTR/CVR/hits, keystroke-by-keystroke simulation, "Showing results for … instead of …" rescue banner and cascade trace.
2. **Cascade X-Ray** – T5 vs FAISS vs Qwen3-VL (or rule fallback) side-by-side on presets (voice-to-text, severe typo, over-constrained), with candidates, similarity, hit counts and latency.
3. **Trie Explorer** – sliders for w1–w4, drop / down-rank / off guardrail modes, popularity baseline comparison, live "add query to trie".
4. **Training & Evaluation** – KPIs from `evaluation_report.json` and all plots.
5. **Batch Log Analyzer** – upload CSV with a `query` column (or use the sample), batch-reformulate, rescue-rate/throughput, download enriched CSV.
6. **End-to-End Flows** – overall KPIs, an 8-flow comparison matrix, and for the selected flow: stage diagram annotated with stage metrics, stage-level table, flow-level metrics and two live worked examples whose diagram highlights the path the query took (see the *End-to-end flows* section below).

Screenshots (full-content, from `verify_apps.py`) are in `outputs/screenshots/`: `streamlit_tab1…tab6_*.png`, `streamlit_flow_A…H.png`, `swagger_apidocs.png`.

| Tab 1 | Tab 2 | Tab 6 (flows) |
|---|---|---|
| ![t1](outputs/screenshots/streamlit_tab1_typeahead.png) | ![t2](outputs/screenshots/streamlit_tab2_cascade_xray.png) | ![t6](outputs/screenshots/streamlit_tab6_end_to_end_flows.png) |

<!-- FLOWS:START -->
## End-to-end flows (Streamlit tab 6 · `python -m src.flows`)

Eight flows cover the whole system; each has a stage diagram with stage-level metrics, flow-level metrics and two worked examples that the Streamlit tab executes live. All numbers below come from `outputs/metrics/flows_report.json`.

### Overall metrics

| ZRR (failed queries) | Prefix MRR@5 | Keystroke savings | Exact match | Token F1 | BLEU | Autocomplete p95 |
|---|---|---|---|---|---|---|
| 100% → **1.8%** | 0.647 | 64.6% | 94.1% | 0.971 | 96.9 | 0.040 ms |

### Flow comparison

| Flow | Tier | Queries / trials | Success rate | Exact match | p50 latency (ms) | Note |
|---|---|---|---|---|---|---|
| A · Typeahead — clean prefix | Tier 1 | – | 64.6% | – | 0.009 | MRR@5 0.647 |
| B · Typeahead — typo prefix | Tier 1 | 599 | 90.7% | – | 0.000 | no-fuzzy baseline 0.2% |
| C · Voice-to-text / phonetic errors | Tier 2 | 168 | 99.4% | 97.0% | 0.279 | token F1 0.986 |
| D · Keyboard typos | Tier 2 | 269 | 95.2% | 91.4% | 0.340 | token F1 0.940 |
| E · Over-constrained queries | Tier 2 | 200 | 100.0% | 97.0% | 67.157 | token F1 0.995 |
| F · Over-constrained + typos | Tier 2 | 130 | 100.0% | 91.5% | 71.678 | token F1 0.966 |
| G · Off-catalog query (must stay unresolved) | Tier 2 | 40 | 10.0% | – | 77.526 | correctly unresolved 90.0% |
| H · Batch zero-result log analysis | Tier 2 | 300 | 96.3% | 91.3% | 15.050 | 18.0 q/s |

### Flow A — Typeahead — clean prefix (Tier 1)

User types a correct prefix; the radix trie returns the precomputed CTR/CVR/stock-ranked top-k.

| Stage | What it does | Metric | Value | Latency p50 / p95 (ms) |
|---|---|---|---|---|
| 1 · Normalize | Lower-case, collapse whitespace | included in walk | – | – |
| 2 · Radix walk | O(prefix length) descent to the matching node | prefix coverage (≥1 suggestion) | 100.0% | 0.01 / 0.02 |
| 3 · Read top-k | Precomputed candidates ranked by w1·log(impr)+w2·CTR+w3·CVR+w4·stock | top-k precomputed → O(1) read | – | – |
| 4 · Guardrail | Zero-hit / out-of-stock queries were already suppressed at build time | queries suppressed at build | 2,689 | – |

**Flow metrics:** Prefix MRR@5 64.7% · NDCG@5 66.9% · Keystroke savings 64.6% · p50 ms 0.009 · p95 ms 0.040 · p99 ms 0.052

**Worked examples**

| Typed prefix | Exact-walk hits | Top suggestion(s) | Latency (ms) |
|---|---|---|---|
| `wireless head` | 1 | wireless headphones | 0.037 |
| `trail run` | 1 | trail running shoes | 0.012 |

![Flow A](outputs/screenshots/streamlit_flow_A.png)

### Flow B — Typeahead — typo prefix (Tier 1)

Prefix is misspelled; exact walk misses, SymSpell repairs tokens (last token via prefix dictionary) and the trie is re-walked.

| Stage | What it does | Metric | Value | Latency p50 / p95 (ms) |
|---|---|---|---|---|
| 1 · Exact walk | Fast path; misses on a typo | exact walk returns nothing | 99.8% | 0.00 / 0.00 |
| 2 · SymSpell repair | Edit distance ≤ 2 (≤ 1 for short tokens) per token | SymSpell + re-walk overhead (ms, full fuzzy path) | – | 0.03 / 0.06 |
| 3 · Re-walk | Walk the corrected prefix and merge below exact hits | typo-prefix recovery (fuzzy) | 90.7% | – |
| 4 · Return top-k | Marked fuzzy=true with the matched prefix | recovery without fuzzy (baseline) | 0.2% | – |

**Flow metrics:** Typo-prefix recovery (fuzzy) 90.7% · Recovery without fuzzy 0.2% · Exact-walk miss rate 99.8% · Trials 599 · p95 fuzzy path ms 0.061

**Worked examples**

| Typed prefix | Exact-walk hits | Top suggestion(s) | Latency (ms) |
|---|---|---|---|
| `wirles headp` | 0 | wireless headphones | 0.048 |
| `runnign sh` | 0 | running shoes | 0.028 |

![Flow B](outputs/screenshots/streamlit_flow_B.png)

### Flow C — Voice-to-text / phonetic errors (Tier 2)

Homophones and split/merged words ('bow flex dumb bells') are fixed by compound correction at stage 1.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 168 | 165 | 98.2% | 1.0 | 0 | 3 | 0.27 / 0.49 |
| 2 · T5-small (GPU) | 3 | 0 | 0.0% | 3.7 | 6 | 5 | 68.91 / 72.91 |
| 3 · FAISS nearest query | 3 | 2 | 66.7% | 8.0 | 0 | 14 | 0.40 / 0.48 |
| 4 · Qwen3-VL / rules | 1 | 0 | 0.0% | 4.0 | 0 | 4 | 0.74 / 0.74 |

**Flow metrics:** Queries 168 · Rescue rate 99.4% · p50 ms (end-to-end) 0.279 · p95 ms (end-to-end) 0.519 · Throughput q/s 673.422 · Exact match 97.0% · Token F1 98.6% · Mean similarity 89.0%
**Won by:** trie 165, t5 0, faiss 2, llm 0, unresolved 1

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `bow flex dumb bells` | trie | `bowflex dumbbells` | 0.7368 | 10 | trie | 9.9 |
| `noice canceling head phones` | trie | `noise cancelling headphones` | 0.8225 | 84 | trie | 9.2 |

![Flow C](outputs/screenshots/streamlit_flow_C.png)

### Flow D — Keyboard typos (Tier 2)

Adjacent-key, swapped, dropped or doubled characters; mostly fixed by SymSpell, leftovers by T5 / FAISS.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 269 | 249 | 92.6% | 1.0 | 0 | 20 | 0.33 / 0.62 |
| 2 · T5-small (GPU) | 20 | 3 | 15.0% | 4.0 | 23 | 53 | 54.23 / 71.70 |
| 3 · FAISS nearest query | 17 | 4 | 23.5% | 8.0 | 0 | 122 | 0.38 / 0.45 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 269 · Rescue rate 95.2% · p50 ms (end-to-end) 0.340 · p95 ms (end-to-end) 49.074 · Throughput q/s 221.127 · Exact match 91.4% · Token F1 94.0% · Mean similarity 85.9%
**Won by:** trie 249, t5 3, faiss 4, llm 0, unresolved 13

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `runnign shos` | trie | `running shoes` | 0.7028 | 261 | trie | 9.0 |
| `waterprof jaket mens` | trie | `waterproof jacket mens` | 0.8247 | 8 | trie | 9.7 |

![Flow D](outputs/screenshots/streamlit_flow_D.png)

### Flow E — Over-constrained queries (Tier 2)

Too many attributes (size, unusual colour, price) → zero hits. T5 learns to drop the unsatisfiable constraints.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 200 | 0 | 0.0% | 1.0 | 198 | 0 | 0.69 / 1.23 |
| 2 · T5-small (GPU) | 200 | 199 | 99.5% | 3.7 | 276 | 2 | 66.49 / 96.49 |
| 3 · FAISS nearest query | 1 | 1 | 100.0% | 8.0 | 0 | 0 | 0.41 / 0.41 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 200 · Rescue rate 100.0% · p50 ms (end-to-end) 67.157 · p95 ms (end-to-end) 97.377 · Throughput q/s 14.270 · Exact match 97.0% · Token F1 99.5% · Mean similarity 85.9%
**Won by:** trie 0, t5 199, faiss 1, llm 0, unresolved 0

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `mens size 11.5 waterproof neon yellow goretex trail running shoes under $40` | t5 | `waterproof goretex trail running shoes` | 0.8597 | 2 | trie → t5 | 123.8 |
| `size 8 hot pink lightweight yoga mat under $20` | faiss | `pink yoga mat` | 0.8599 | 7 | trie → t5 → faiss | 90.7 |

![Flow E](outputs/screenshots/streamlit_flow_E.png)

### Flow F — Over-constrained + typos (Tier 2)

Both problems at once — the hardest realistic case.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 130 | 3 | 2.3% | 1.0 | 126 | 0 | 0.84 / 1.45 |
| 2 · T5-small (GPU) | 127 | 123 | 96.9% | 3.8 | 209 | 17 | 70.95 / 116.03 |
| 3 · FAISS nearest query | 4 | 4 | 100.0% | 8.0 | 0 | 0 | 0.48 / 0.58 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 130 · Rescue rate 100.0% · p50 ms (end-to-end) 71.678 · p95 ms (end-to-end) 116.028 · Throughput q/s 13.436 · Exact match 91.5% · Token F1 96.6% · Mean similarity 81.9%
**Won by:** trie 3, t5 123, faiss 4, llm 0, unresolved 0

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `womens size 8.5 trial runing shoes hot pink under $30` | t5 | `trail running shoes` | 0.7216 | 130 | trie → t5 | 82.1 |
| `kids size 3 electrick blue hiking botts under $25` | t5 | `hiking boots` | 0.7042 | 125 | trie → t5 | 72.4 |

![Flow F](outputs/screenshots/streamlit_flow_F.png)

### Flow G — Off-catalog query (must stay unresolved) (Tier 2)

Products the shop does not sell. The drift guardrail should refuse every rewrite instead of showing unrelated items.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 40 | 0 | 0.0% | 0.9 | 35 | 3 | 8.96 / 13.39 |
| 2 · T5-small (GPU) | 40 | 1 | 2.5% | 3.3 | 120 | 10 | 60.65 / 108.42 |
| 3 · FAISS nearest query | 39 | 3 | 7.7% | 8.0 | 0 | 305 | 8.90 / 14.51 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 40 · Rescue rate 10.0% · p50 ms (end-to-end) 77.526 · p95 ms (end-to-end) 128.050 · Throughput q/s 11.819 · Correctly left unresolved 90.0%
**Won by:** trie 0, t5 1, faiss 3, llm 0, unresolved 36

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `quantum flux capacitor` | unresolved | — (guardrail: unresolved) | – | – | trie → t5 → faiss | 80.1 |
| `baby stroller` | unresolved | — (guardrail: unresolved) | – | – | trie → t5 → faiss | 71.7 |

![Flow G](outputs/screenshots/streamlit_flow_G.png)

### Flow H — Batch zero-result log analysis (Tier 2)

Replay a CSV of failed searches through the cascade, report rescue rate, stage mix and throughput.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 300 | 155 | 51.7% | 1.0 | 127 | 16 | 9.36 / 14.53 |
| 2 · T5-small (GPU) | 145 | 129 | 89.0% | 3.8 | 208 | 53 | 89.17 / 134.72 |
| 3 · FAISS nearest query | 16 | 5 | 31.2% | 8.0 | 0 | 100 | 12.81 / 14.77 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 300 · Rescue rate 96.3% · Throughput q/s 17.955 · p50 ms (end-to-end) 15.050 · Exact match 91.3%
**Won by:** trie 155, t5 129, faiss 5, llm 0, unresolved 11

**Worked examples**

*Mini-batch 1*

| Query | Stage | Rewrite | Similarity | ms |
|---|---|---|---|---|
| `runnign shos` | trie | `running shoes` | 0.7028 | 0.5 |
| `noice canceling head phones` | trie | `noise cancelling headphones` | 0.8225 | 0.6 |
| `size 9 neon green waterproof hiking boots under $50` | t5 | `waterproof hiking boots` | 0.8144 | 63.8 |
| `quantum flux capacitor` | unresolved | — (unresolved) | – | 69.8 |

*Mini-batch 2*

| Query | Stage | Rewrite | Similarity | ms |
|---|---|---|---|---|
| `bow flex dumb bells` | trie | `bowflex dumbbells` | 0.7368 | 0.3 |
| `bluetoth speker` | unresolved | — (unresolved) | – | 93.0 |
| `womens size 7 hot pink yoga mat under $15` | t5 | `yoga mat` | 0.7707 | 68.8 |
| `baby stroller` | unresolved | — (unresolved) | – | 59.3 |


![Flow H](outputs/screenshots/streamlit_flow_H.png)
<!-- FLOWS:END -->

## Benchmarks (actual output of `run_e2e_pipeline.py`, RTX 3090)
Data: 5,200 catalog items · 25,000 query-log rows (2,689 suppressed by the guardrail) · 8,000 pairs (train/val/test = 6,431 / 802 / 767, split by target, zero leakage verified).
Wall time: data 46 s · T5 training 45 s (8 epochs, peak 1.7 GB VRAM) · trie 0.5 s · FAISS 1.7 s · eval 83 s · **total 178 s**.

**Tier 1 – autocomplete** (2,000 impression-weighted queries, 59,910 prefix lookups)
| Prefix MRR@5 | NDCG@5 | Keystroke savings | Typo-prefix recovery (fuzzy / no fuzzy) | p50 / p95 / p99 latency |
|---|---|---|---|---|
| 0.647 | 0.669 | 64.6 % | 91.6 % / 0.0 % | 0.009 / 0.041 / 0.052 ms |

SLA: p95 < 20 ms ✔, trie p99 < 5 ms ✔.

**Tier 2 – cascade on 767 held-out zero-result queries**
| Metric | Value |
|---|---|
| ZRR before → after | 100 % → **1.8 %** (98.2 % reduction) |
| ZRR after Trie / T5 / FAISS / LLM-stage | 45.6 % / 3.3 % / 1.8 % / 1.8 % |
| Stage attribution (rescued by) | Trie 417 (54.4 %) · T5 325 (42.4 %) · FAISS 11 (1.4 %) · LLM 0 · unresolved 14 (1.8 %) |
| Exact match / token F1 / BLEU | 94.1 % / 0.971 / 96.9 (BLEU of un-rewritten input: 10.0) |
| Semantic drift of rewrites (cosine) | p50 0.861, p95 0.960, min 0.701 (guardrail 0.70); 1,078 candidates rejected vs 1,203 accepted |
| False triggers on 300 clean queries | 0 |

Stages run **in isolation** on 250 queries (rescue rate / exact match / p50 ms): Trie 50 % / 50 % / 0.8 · T5 97.2 % / 94.0 % / 80 · FAISS 99.2 % / 63.2 % / 8.4 · rules-fallback LLM stage 88.0 % / 62.4 % / 7.5.
By corruption type (cascade rescue / EM): over-constrained 100 % / 97 % · over-constrained+typo 100 % / 91.5 % · phonetic 99.4 % / 97 % · typo 95.2 % / 91.4 %.

Cascade-stage latency (ms, includes candidate validation, p50 / p95 / p99): Trie 9.7 / 23.5 / 28.4 · T5 88 / 236 / 276 (GPU-only 79 / 218 / 264) · FAISS 10 / 24 / 30.
Plots: `outputs/plots/{t5_training_curves,zrr_reduction_waterfall,latency_percentiles,semantic_drift_histogram}.png`; raw: `outputs/metrics/{evaluation_report.json,latency_benchmarks.csv,t5_training_history.json}`.

## Honest caveats
* **Flow G (off-catalog):** 36 of 40 off-catalog queries stay unresolved (90 %); 4 are still "rescued" to a loosely related product (3 by FAISS, 1 by T5) because BGE-small similarities are compressed. Those are real guardrail misses, not hidden.
* **LLM stage in flows:** the cascade almost always resolves before stage 4, so the flow tables show it reached ≈0 times; its isolated behaviour is in the X-Ray tab.
* **Synthetic ground truth.** Pairs come from the project's own corruption model, so scores like 94 % EM reflect how learnable that generator is, not production traffic. T5 val token-accuracy reaches 99.6 %.
* **Qwen3-VL was offline** (nothing listening on `localhost:8000`) for all benchmarks. The "llm" stage therefore ran the *rule fallback*; its numbers are not Qwen's. The live client path (JSON-schema call, caching, health probe) is covered by a mock-server test, not by the real model. Start your server and re-run to measure it; `--use-llm-teacher` will then also enrich training pairs.
* In the full cascade the LLM stage only fires when earlier stages fail, which was almost never (1 of 767), so its stage-attribution is ~0; use the isolated numbers above or the X-Ray tab to compare it.
* **Drift guardrail is coarse.** BGE-small cosines are compressed, so an off-catalog query ("quantum flux capacitor") can still land near 0.73 with an unrelated product when forced through FAISS. The hits ≥ 1 check and the cascade ordering limit this in practice, but a category-consistency check would be a sensible next step.
* Autocomplete is evaluated on queries drawn from the same log the trie is built from (impression-weighted), the usual offline setup but optimistic versus unseen queries.
* An unreachable LLM host costs one connect timeout per probe; offline verdicts are cached for 120 s (`/health` forces a refresh).
