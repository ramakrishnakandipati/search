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
python scripts/verify_apps.py              # starts both, asserts every endpoint, Playwright screenshots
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

## Streamlit workbench
1. **Typeahead & Search** – suggestions with CTR/CVR/hits, keystroke-by-keystroke simulation, "Showing results for … instead of …" rescue banner and cascade trace.
2. **Cascade X-Ray** – T5 vs FAISS vs Qwen3-VL (or rule fallback) side-by-side on presets (voice-to-text, severe typo, over-constrained), with candidates, similarity, hit counts and latency.
3. **Trie Explorer** – sliders for w1–w4, drop / down-rank / off guardrail modes, popularity baseline comparison, live "add query to trie".
4. **Training & Evaluation** – KPIs from `evaluation_report.json` and all plots.
5. **Batch Log Analyzer** – upload CSV with a `query` column (or use the sample), batch-reformulate, rescue-rate/throughput, download enriched CSV.

Screenshots (from `verify_apps.py`) are in `outputs/screenshots/`.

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
* **Synthetic ground truth.** Pairs come from the project's own corruption model, so scores like 94 % EM reflect how learnable that generator is, not production traffic. T5 val token-accuracy reaches 99.6 %.
* **Qwen3-VL was offline** (nothing listening on `localhost:8000`) for all benchmarks. The "llm" stage therefore ran the *rule fallback*; its numbers are not Qwen's. The live client path (JSON-schema call, caching, health probe) is covered by a mock-server test, not by the real model. Start your server and re-run to measure it; `--use-llm-teacher` will then also enrich training pairs.
* In the full cascade the LLM stage only fires when earlier stages fail, which was almost never (1 of 767), so its stage-attribution is ~0; use the isolated numbers above or the X-Ray tab to compare it.
* **Drift guardrail is coarse.** BGE-small cosines are compressed, so an off-catalog query ("quantum flux capacitor") can still land near 0.73 with an unrelated product when forced through FAISS. The hits ≥ 1 check and the cascade ordering limit this in practice, but a category-consistency check would be a sensible next step.
* Autocomplete is evaluated on queries drawn from the same log the trie is built from (impression-weighted), the usual offline setup but optimistic versus unseen queries.
* An unreachable LLM host costs one connect timeout per probe; offline verdicts are cached for 120 s (`/health` forces a refresh).
