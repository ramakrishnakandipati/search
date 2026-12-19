# Autocomplete & Zero-Result Query Reformulation (GPU)

A two-tier e-commerce search assistant.

* **Tier 1 – Typeahead:** a CTR / CVR / stock-weighted radix prefix trie with precomputed top-k per node, a zero-hit guardrail and SymSpell fuzzy-prefix recovery (~0.01 ms per lookup).
* **Tier 2 – Zero-result reformulation cascade:** `Trie + SymSpell → T5-small (GPU) → BGE + FAISS nearest query → local Qwen3-VL (rule fallback)`. Every candidate is validated against the catalog (**hits ≥ 1**) and a **semantic-drift guardrail** (**cosine ≥ 0.70**), so the system prefers "no rewrite" to a wrong rewrite.

| Zero-result rate | Exact match | Prefix MRR@5 | Keystroke savings | Autocomplete p95 |
|---|---|---|---|---|
| 100 % → **1.8%** | 94.1% | 0.647 | 64.6% | 0.040 ms |

## Contents
1. [Architecture](#1-architecture) · 2. [End-to-end request lifecycle](#2-end-to-end-request-lifecycle) · 3. [Tier 1 flow diagrams](#3-tier-1--typeahead-flow-diagrams) · 4. [Tier 2 flow diagrams](#4-tier-2--reformulation-cascade-flow-diagrams)
5. [Models and model comparison](#5-models-and-model-comparison) · 6. [Metrics: overall, stage, flow](#6-metrics) · 7. [End-to-end flows A–H](#end-to-end-flows-streamlit-tab-6--python--m-srcflows)
8. [Setup](#setup) · [GPU details](#gpu-acceleration-details) · [API](#api-flask--flasgger-port-5055) · [Streamlit](#streamlit-workbench-6-tabs) · [Presentation](#presentation) · [Caveats](#honest-caveats)

---

## 1. Architecture

The system has an **offline build** that produces artifacts, an **online service layer** that loads them once, and three **surfaces** (API, Streamlit, batch scripts) that share one engine.

```mermaid
flowchart TB
  subgraph OFFLINE["Offline build - scripts/run_e2e_pipeline.py (about 3 min)"]
    direction LR
    G1["1 Generate synthetic catalog, query log, corruption pairs"] --> G2["2 Validate: split by target, zero leakage"]
    G2 --> G3["3 Fine-tune T5-small (GPU, BF16)"]
    G3 --> G4["4 Build prefix trie + SymSpell dictionaries"]
    G4 --> G5["5 Embed high-yield queries (BGE) and build FAISS index"]
    G5 --> G6["6 Evaluate + flow report + plots"]
  end
  subgraph ART["Artifacts - outputs/"]
    direction LR
    A1["data/*.csv"]
    A2["models/prefix_trie.pkl"]
    A3["models/t5_rewriter/"]
    A4["models/high_yield_faiss.index"]
    A5["metrics/*.json, plots/*.png"]
  end
  subgraph ONLINE["Online services - src/services.py load_services (loaded once)"]
    direction LR
    S1["PrefixTrie + SymSpell"]
    S2["CascadeEngine"]
    S3["CatalogIndex (inverted index)"]
    S2 --> S3
  end
  subgraph SURF["Surfaces"]
    direction LR
    U1["Flask API + Swagger"]
    U2["Streamlit workbench - 6 tabs"]
    U3["Batch and pipeline scripts"]
  end
  OFFLINE --> ART --> ONLINE --> SURF
```

### Component map

| Module | Responsibility | Runs on |
|---|---|---|
| `src/data/synthetic_generator.py` | Catalog, query log (impressions / clicks / conversions) and corruption pairs (typo, phonetic, over-constrained, over-constrained + typo) | CPU |
| `src/data/catalog.py` | `CatalogIndex`: inverted index with plural-normalised tokens; gives hit counts and in-stock ratio for any query | CPU |
| `src/data/validator.py` | Checks train / val / test have no overlapping targets or sources | CPU |
| `src/models/prefix_trie.py` | Radix trie, composite score, zero-hit guardrail, SymSpell fuzzy prefix | CPU |
| `src/models/t5_rewriter.py` | T5-small fine-tuning (BF16) and 4-beam inference with confidence | GPU |
| `src/models/semantic_matcher.py` | BGE-small embeddings, FAISS `IndexFlatIP`, cosine drift scoring (with cache) | GPU embed + CPU index |
| `src/utils/llm_client.py` | OpenAI-compatible Qwen3-VL client, health probe, LRU cache, `RuleRewriter` fallback | local server / CPU |
| `src/models/cascade_engine.py` | Orchestrates stages 1-4, validates each candidate, records the full trace | – |
| `src/evaluation/*` | Autocomplete + cascade + isolated-stage + false-trigger evaluation, plots | – |
| `src/flows.py` | The 8 end-to-end flows with stage / flow metrics and live examples | – |
| `src/api/app.py`, `src/ui/streamlit_app.py` | Flask + Flasgger API, 6-tab Streamlit workbench | – |

### Design principles
1. **Cheapest and most precise first.** Deterministic spelling repair solves over half of failures in ~10 ms on CPU; the GPU is only used when needed.
2. **Never trust a candidate.** Each rewrite must return ≥ 1 catalog hit *and* stay semantically close (cosine ≥ 0.70) to the original.
3. **Never force an answer.** If every stage fails the query stays unresolved and the UI says so.
4. **Explainable.** Every response carries the winning stage and a per-stage, per-candidate trace (hits, similarity, accepted / rejected, latency).

---

## 2. End-to-end request lifecycle

```mermaid
sequenceDiagram
  participant U as Shopper
  participant API as Flask API / Streamlit
  participant T as Prefix trie (Tier 1)
  participant C as CatalogIndex
  participant E as CascadeEngine (Tier 2)
  U->>API: types a prefix
  API->>T: lookup(prefix, fuzzy=true)
  T-->>API: top-k suggestions (score, CTR, CVR, hits)
  U->>API: submits full query
  API->>C: search(query)
  alt hits >= 1
    C-->>API: products (no rewrite, 0 false triggers on clean queries)
  else zero results
    API->>E: reformulate(query)
    E->>E: stages 1..4, validate each candidate
    E-->>API: winning_stage, rewritten_query, similarity, trace
    API->>C: search(rewritten_query)
    C-->>API: products + banner "Showing results for X instead of Y"
  end
  API-->>U: results + explanation
```

**Step by step**

| # | Step | What happens | Output |
|---|---|---|---|
| 1 | Suggest | As the shopper types, the trie walks the prefix (O(prefix length)) and reads the precomputed top-10; on a miss SymSpell repairs the tokens and the trie is re-walked | ranked suggestions, `fuzzy=true` when repaired |
| 2 | Search | The submitted query is counted in the catalog inverted index | hit count |
| 3 | Gate | `hits ≥ 1` → serve results, **no rewrite** (0 of 300 clean queries were rewritten) | – |
| 4 | Cascade | `hits = 0` → run stage 1, then 2, 3, 4 until one candidate validates | candidate + trace |
| 5 | Validate | Candidate must have catalog hits ≥ 1 **and** cosine(original, candidate) ≥ 0.70 | accept / reject |
| 6 | Serve | Show the rewrite banner and results, or honest "no results" when unresolved | response with `X-Latency-Ms`, `X-Request-ID` |

---

## 3. Tier 1 – typeahead flow diagrams

### 3.1 Build time (once)
```mermaid
flowchart LR
  L["Query log: impressions, clicks, conversions, hits, stock"] --> SC["Score each query<br/>1.0*log(impr+1) + 6.0*CTR + 10.0*CVR + 1.5*in-stock"]
  SC --> GR{"Guardrail:<br/>0 catalog hits or<br/>in-stock < 0.1?"}
  GR -- "yes" --> DR["drop (default) or down-rank x0.01<br/>2689 of 25,000 suppressed"]
  GR -- "no" --> TR["Insert into radix trie"]
  TR --> TK["Precompute top-10 at every node"]
  TK --> SS["Build SymSpell word + prefix dictionaries"]
```

### 3.2 Lookup (every keystroke)
```mermaid
flowchart LR
  P["typed prefix"] --> N["1 Normalise"]
  N --> W["2 Radix walk"]
  W --> H{"node found?"}
  H -- "yes" --> K["3 Read precomputed top-k"]
  H -- "no and fuzzy on" --> Y["SymSpell repairs each token<br/>(last token via prefix dictionary)"]
  Y --> RW["Re-walk corrected prefix"]
  RW --> K
  K --> R["4 Return suggestions<br/>score, CTR, CVR, hits, fuzzy flag"]
```

| Stage | Cost | Why it is fast | Measured |
|---|---|---|---|
| Normalise + walk | O(len(prefix)) | no search over the dataset | clean prefix p50 0.014 ms |
| Top-k read | O(1) | top-10 is precomputed at build time | p95 0.040 ms |
| Fuzzy repair | edit distance ≤ 2 (≤ 1 for tokens of ≤ 4 chars) | SymSpell symmetric-delete lookup | typo prefix p50 0.027 ms, recovery 91.6% (0 % without) |

---

## 4. Tier 2 – reformulation cascade flow diagrams

### 4.1 The cascade
```mermaid
flowchart TD
  Q["Query returns 0 results"] --> S1["Stage 1: Trie + SymSpell compound correction (CPU, ~10 ms)"]
  S1 -- "candidate" --> V1{"Validate: hits >= 1 AND cosine >= 0.70"}
  V1 -- "valid" --> OK["Serve rewrite + trace"]
  V1 -- "invalid" --> S2["Stage 2: T5-small, 4 beams (GPU, ~80 ms)"]
  S2 -- "ranked candidates" --> V2{"Validate each"}
  V2 -- "valid" --> OK
  V2 -- "invalid" --> S3["Stage 3: BGE embed + FAISS nearest high-yield query (~10 ms)"]
  S3 -- "top-8 neighbours" --> V3{"Validate each"}
  V3 -- "valid" --> OK
  V3 -- "invalid" --> G{"is_complex? (>= 5 tokens, price, or size)"}
  G -- "no" --> UN["Unresolved: never force a drifted rewrite"]
  G -- "yes" --> S4["Stage 4: Qwen3-VL JSON relaxations (rule fallback if offline)"]
  S4 --> V4{"Validate each"}
  V4 -- "valid" --> OK
  V4 -- "invalid" --> UN
```

### 4.2 Each stage in detail

**Stage 1 – Trie + SymSpell (spelling, splits, merges).**
```mermaid
flowchart LR
  A["bow flex dumb bells"] --> B["SymSpell lookup_compound against query-log vocabulary"]
  B --> C["bowflex dumbbells"]
  C --> D{"hits >= 1 and cos >= 0.70"}
  D -- "yes" --> E["won"]
  D -- "no" --> F["next stage"]
```
Fixes keyboard typos, homophones and split / merged words. It cannot *remove* words, so it never fixes over-constrained queries.

**Stage 2 – T5-small (learns what to drop).**
```mermaid
flowchart LR
  A["mens size 11.5 waterproof neon yellow goretex trail running shoes under $40"] --> B["T5-small encoder"]
  B --> C["Decoder, 4-beam search"]
  C --> D["4 ranked candidates with confidence = exp(length-normalised log-prob)"]
  D --> E["each validated: hits and drift"]
  E --> F["waterproof goretex trail running shoes - 2 hits, cos 0.86"]
```
Trained on 6,431 (corrupted → intended) pairs; learns to drop unsatisfiable size / colour / price constraints and fix typos in one pass.

**Stage 3 – BGE + FAISS (semantic safety net).**
```mermaid
flowchart LR
  A["failed query"] --> B["BGE-small (FP16) to 384-d vector"]
  B --> C["FAISS IndexFlatIP over 2,670 queries with >= 5 catalog hits"]
  C --> D["top-8 neighbours"]
  D --> E{"hits >= 1 and cos >= 0.70"}
  E -- "yes" --> F["nearest proven query served"]
```
Retrieves a *related* proven query: almost always finds one, but it is not always the intended one.

**Stage 4 – Qwen3-VL / rule fallback (complex queries only).**
```mermaid
flowchart LR
  A["complex query"] --> H{"LLM server healthy? (cached verdict 120 s)"}
  H -- "yes" --> L["POST /chat/completions, json_schema: typo_fix, relaxed_queries, synonyms"]
  H -- "no" --> R["RuleRewriter: drop price / size / unknown tokens, correct spelling"]
  L --> V{"validate each candidate"}
  R --> V
```
Results are cached (LRU persisted in `outputs/models/llm_rewrite_cache.json`). **Qwen3-VL was offline for every benchmark in this README, so all "LLM / rules" numbers are the rule fallback.**

### 4.3 The validation gate
```mermaid
flowchart LR
  C["candidate rewrite"] --> H{"catalog hits >= 1?"}
  H -- "no" --> X["reject (counted as rejected: 0 hits)"]
  H -- "yes" --> D{"cosine(original, candidate) >= 0.70?"}
  D -- "no" --> Y["reject (counted as rejected: drift)"]
  D -- "yes" --> OK["accept"]
```
Across the 767 held-out queries 1,203 candidates were accepted and 1,078 rejected; served rewrites have cosine p50 0.861, p95 0.960, minimum 0.701.

---

## 5. Models and model comparison

### 5.1 Model inventory

| # | Component | Technique | Hardware | Role | Standalone p50 |
|---|---|---|---|---|---|
| 0 | Prefix-trie ranker | radix trie, score = w1·log(impr+1) + w2·CTR + w3·CVR + w4·in-stock (1 / 6 / 10 / 1.5) | CPU | Tier 1 typeahead | 0.009 ms |
| 1 | Trie + SymSpell | compound edit-distance correction vs query-log vocabulary | CPU | stage 1, fuzzy prefix | 7.9 ms |
| 2 | T5-small (fine-tuned) | ~60 M-param seq2seq, BF16, 4-beam | GPU | stage 2 | 76 ms |
| 3 | BGE-small-en-v1.5 + FAISS | 384-d embeddings, `IndexFlatIP`, 2,670 vectors | GPU embed + CPU index | stage 3 and drift scorer | 7.7 ms |
| 4 | Qwen3-VL-30B-A3B | local OpenAI-compatible LLM, JSON-schema output | GPU server (offline in runs) | stage 4 | n/a |
| 4b | Rule rewriter | deterministic drop of unknown / constraint tokens | CPU | stage 4 fallback | 7.2 ms |

T5 training: 6,431 pairs, 8 epochs, AdamW lr 1e-3, 6 % warm-up, best-val-loss checkpoint, 43 s, peak 1.7 GB VRAM, best val loss 0.0143.

### 5.2 Tier 1 – ranker variants (same trie, 2,000 queries, only the scoring changes)

| Variant | MRR@5 | NDCG@5 | Keystroke savings | Typo-prefix recovery | Dead-end rate | p95 ms |
|---|---|---|---|---|---|---|
| Impressions only | 0.733 | 0.753 | 71.7% | 91.6% | 0.0% | 0.041 |
| + CTR | 0.719 | 0.739 | 70.4% | 91.6% | 0.0% | 0.039 |
| + CTR + CVR | 0.647 | 0.669 | 64.6% | 91.7% | 0.0% | 0.040 |
| Composite w1-w4 (production) | 0.647 | 0.669 | 64.5% | 91.6% | 0.0% | 0.039 |
| Composite, guardrail OFF | 0.645 | 0.666 | 64.3% | 91.6% | 5.9% | 0.039 |

**How to read this.** Impressions-only has the highest MRR@5 (0.733 vs 0.647) because the offline evaluation samples queries *by impressions*: a ranker that sorts by impressions agrees with the sampling distribution. MRR measures agreement with past traffic, not business value. The composite's CTR / CVR / stock terms demote suggestions that are rarely clicked, rarely bought or out of stock, and the **guardrail removes dead ends: with it off, 5.9% of top suggestions lead to a zero-result page; with it on, 0 %**. Keep the composite + guardrail in production and judge it with an online CTR / CVR A/B test. Fuzzy prefix recovery (91.6%) is independent of the ranker; without SymSpell it is 0 %.

### 5.3 Tier 2 – each stage run on its own (767 failed queries)

| Stage (standalone) | Rescue rate | Exact match | Token F1 (rescued) | Mean cosine | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| Trie + SymSpell | 54.4% | 53.7% | 0.997 | 0.875 | 7.9 | 10.6 |
| T5-small | 96.5% | 93.1% | 0.992 | 0.861 | 76.5 | 106.0 |
| BGE + FAISS | 98.0% | 60.1% | 0.883 | 0.872 | 7.7 | 10.3 |
| Qwen3-VL / rules | 89.0% | 66.2% | 0.940 | 0.864 | 7.2 | 10.3 |

*Rescue* = the stage produced a valid (hits ≥ 1, cosine ≥ 0.70) rewrite; *exact match* = it equals the intended query. A model can rescue without being right (FAISS: 98% rescue but only 60% exact). **T5 is the best all-rounder** (96% rescue and 93% exact); the trie is the fastest and perfectly precise when it applies but only fixes spelling; no single stage dominates, which is the case for the cascade.

### 5.4 Stage × corruption type (standalone)

| Corruption (n) | Trie rescue / EM | T5 rescue / EM | FAISS rescue / EM | Rules rescue / EM |
|---|---|---|---|---|
| Over-constrained (200) | 0% / 0% | 100% / 96% | 100% / 72% | 78% / 30% |
| Over-constrained + typo (130) | 2% / 2% | 97% / 91% | 100% / 55% | 79% / 29% |
| Voice-to-text / phonetic (168) | 98% / 97% | 98% / 97% | 99% / 73% | 99% / 97% |
| Keyboard typo (269) | 93% / 91% | 93% / 89% | 95% / 46% | 96% / 91% |

* **Spelling / voice errors:** the cheap trie stage already reaches 92-98 % rescue with ~91-97 % exact match; T5 and rules are similar, FAISS finds *a* neighbour but is right only 46-73 % of the time.
* **Over-constrained queries:** the trie rescues 0 % (it cannot drop words). T5 gets 97 % / 91 % exact match; the rule fallback only ~30 %.
* This is why the cascade order is trie → T5 → FAISS → LLM.

### 5.5 Does fine-tuning T5 matter? (n = 250)

| Model | Rescue | Exact match |
|---|---|---|
| No rewrite | 0 % | 0 % |
| T5-small zero-shot | 0.0% | 0.0% |
| T5-small fine-tuned (45 s on 6.4 k pairs) | 95.6% | 93.6% |

Out of the box `t5-small` does not know the task; fine-tuning is what makes it useful.

### 5.6 Choosing the drift threshold (300 failed + 40 off-catalog queries)

| Cosine threshold | Rescue | Exact match | Off-catalog wrongly rescued | Off-catalog correctly unresolved |
|---|---|---|---|---|
| 0.0 | 100% | 97% | 100% | 0% |
| 0.5 | 100% | 97% | 100% | 0% |
| 0.6 | 100% | 97% | 95% | 5% |
| 0.7 **(production)** | 98% | 93% | 10% | 90% |
| 0.8 | 85% | 79% | 0% | 100% |
| 0.9 | 38% | 29% | 0% | 100% |

0.70 is the knee: rescue stays at 98% while false rescues of off-catalog queries drop from 95% (at 0.60) to 10%. At 0.80 there are no false rescues but rescue falls to 85%. BGE-small cosines are compressed, so one global threshold is a blunt instrument (see caveats).

### 5.7 Cascade vs any single model

| Approach | Rescue | Exact match | Needs GPU | Off-catalog safe |
|---|---|---|---|---|
| Trie + SymSpell only | 54.4% | 53.7% | no | yes |
| T5 only | 96.5% | 93.1% | yes | mostly |
| FAISS only | 98.0% | 60.1% | embedding only | weak |
| Rule fallback only | 89.0% | 66.2% | no | yes |
| **Cascade (production)** | **98.2%** | **94.1%** | only for the ~46% of queries that reach stage 2 | 90 % correctly unresolved |

The cascade takes precision from the cheap deterministic stage, constraint-dropping from T5 and coverage from FAISS.

---

## 6. Metrics

### 6.1 Overall

| Metric | Value |
|---|---|
| Zero-result rate (767 held-out failed queries) | 100 % → **1.8%** (98.2 % reduction) |
| Exact match / token F1 / BLEU | 94.1% / 0.971 / 96.9 (un-rewritten input: 10.0) |
| False rewrites on clean queries | 0 of 300 |
| Autocomplete prefix MRR@5 / NDCG@5 | 0.647 / 0.669 |
| Keystroke savings | 64.6% |
| Typo-prefix recovery (fuzzy / none) | 91.6% / 0.0% |
| Autocomplete latency p50 / p95 / p99 | 0.009 / 0.040 / 0.052 ms (SLA p95 < 20 ms, p99 < 5 ms: met) |
| Semantic drift of served rewrites | p50 0.861, p95 0.960, min 0.701 (guardrail 0.7) |

Data: 5,200 catalog items · 25,000 query-log rows (2,689 suppressed by the guardrail) · 8,000 pairs (train / val / test = 6,431 / 802 / 767, split by target, zero leakage verified). Pipeline wall time (`--skip-train`): data 46 s · trie 0.4 s · FAISS 2.1 s · evaluation 70 s · flows 46 s · **total 166 s**.

### 6.2 Zero-result rate through the cascade

| After stage | ZRR |
|---|---|
| Baseline | 100.0% |
| 1 · Trie + SymSpell | 45.6% |
| 2 · T5-small | 3.3% |
| 3 · BGE + FAISS | 1.8% |
| 4 · Qwen3-VL / rules | 1.8% |

![ZRR waterfall](outputs/plots/zrr_reduction_waterfall.png)

### 6.3 Stage-level metrics (full cascade, 767 queries)

| Stage | Reached | Rescued | Share of 767 | Win rate of reached | p50 / p95 / p99 ms |
|---|---|---|---|---|---|
| Trie + SymSpell | 767 | 417 | 54.4% | 54.4% | 9.5 / 14.2 / 16.0 |
| T5-small | 350 | 325 | 42.4% | 92.9% | 89.3 / 144.6 / 161.7 |
| BGE + FAISS | 25 | 11 | 1.4% | 44.0% | 10.8 / 15.1 / 15.7 |
| Qwen3-VL / rules | 14 | 0 | 0.0% | 0.0% | 13.0 / 13.0 / 13.0 |
| Unresolved | – | 14 | 1.8% | – | – |

The funnel is steep: only 350 queries ever reach the GPU stage, 25 reach FAISS and 14 reach the LLM stage (latency shown is the rule fallback, n = 1). T5 GPU-only generate time is p50 81 ms of the 89 ms stage time; the rest is candidate validation.

**By corruption type (cascade):**

| Corruption | n | Rescue | Exact match | Won by trie / T5 / FAISS / unresolved |
|---|---|---|---|---|
| Over-constrained | 200 | 100.0% | 97.0% | 0 / 199 / 1 / 0 |
| Over-constrained + typo | 130 | 100.0% | 91.5% | 3 / 123 / 4 / 0 |
| Voice-to-text / phonetic | 168 | 99.4% | 97.0% | 165 / 0 / 2 / 1 |
| Keyboard typo | 269 | 95.2% | 91.4% | 249 / 3 / 4 / 13 |

![Latency percentiles](outputs/plots/latency_percentiles.png)
![Semantic drift](outputs/plots/semantic_drift_histogram.png)
![T5 training](outputs/plots/t5_training_curves.png)

### 6.4 Flow-level metrics
The eight flows A–H (below) each report their own stage table, flow metrics and worked examples. Summary: typeahead clean 64.6% keystroke savings; typo prefix 90.7% recovery (vs 0.2% without fuzzy); voice-to-text 99.4%; keyboard typos 95.2%; over-constrained 100%; over-constrained + typo 100%; off-catalog 90.0% correctly unresolved; batch 96.3% rescued at 18 queries/s.

---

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

```mermaid
flowchart LR
  Q["typed prefix"]
  N0["1 · Normalize<br/>included in walk"]
  Q --> N0
  style N0 fill:#dbeafe,stroke:#2563eb
  N1["2 · Radix walk<br/>prefix coverage (≥1 suggestion)<br/>100.0%<br/>p50 0.013 ms"]
  N0 --> N1
  style N1 fill:#dbeafe,stroke:#2563eb
  N2["3 · Read top-k<br/>top-k precomputed → O(1) read"]
  N1 --> N2
  style N2 fill:#dbeafe,stroke:#2563eb
  N3["4 · Guardrail<br/>queries suppressed at build<br/>2,689"]
  N2 --> N3
  style N3 fill:#dbeafe,stroke:#2563eb
  N3 --> R["ranked suggestions"]
```

**Steps**

1. **Normalize** — Lower-case, collapse whitespace.  *Measured:* included in walk
2. **Radix walk** — O(prefix length) descent to the matching node.  *Measured:* prefix coverage (≥1 suggestion) 100.0% (p50 0.013 ms)
3. **Read top-k** — Precomputed candidates ranked by w1·log(impr)+w2·CTR+w3·CVR+w4·stock.  *Measured:* top-k precomputed → O(1) read
4. **Guardrail** — Zero-hit / out-of-stock queries were already suppressed at build time.  *Measured:* queries suppressed at build 2,689

| Stage | What it does | Metric | Value | Latency p50 / p95 (ms) |
|---|---|---|---|---|
| 1 · Normalize | Lower-case, collapse whitespace | included in walk | – | – |
| 2 · Radix walk | O(prefix length) descent to the matching node | prefix coverage (≥1 suggestion) | 100.0% | 0.01 / 0.02 |
| 3 · Read top-k | Precomputed candidates ranked by w1·log(impr)+w2·CTR+w3·CVR+w4·stock | top-k precomputed → O(1) read | – | – |
| 4 · Guardrail | Zero-hit / out-of-stock queries were already suppressed at build time | queries suppressed at build | 2,689 | – |

**Flow metrics:** Prefix MRR@5 0.647 · NDCG@5 0.669 · Keystroke savings 64.6% · p50 ms 0.009 · p95 ms 0.040 · p99 ms 0.052

**Worked examples**

| Typed prefix | Exact-walk hits | Top suggestion(s) | Latency (ms) |
|---|---|---|---|
| `wireless head` | 1 | wireless headphones | 0.037 |
| `trail run` | 1 | trail running shoes | 0.012 |

![Flow A](outputs/screenshots/streamlit_flow_A.png)

### Flow B — Typeahead — typo prefix (Tier 1)

Prefix is misspelled; exact walk misses, SymSpell repairs tokens (last token via prefix dictionary) and the trie is re-walked.

```mermaid
flowchart LR
  Q["typed prefix"]
  N0["1 · Exact walk<br/>exact walk returns nothing<br/>99.8%<br/>p50 0.002 ms"]
  Q --> N0
  style N0 fill:#dbeafe,stroke:#2563eb
  N1["2 · SymSpell repair<br/>SymSpell + re-walk overhead (ms, full fuzzy path)<br/>p50 0.027 ms"]
  N0 --> N1
  style N1 fill:#dbeafe,stroke:#2563eb
  N2["3 · Re-walk<br/>typo-prefix recovery (fuzzy)<br/>90.7%"]
  N1 --> N2
  style N2 fill:#dbeafe,stroke:#2563eb
  N3["4 · Return top-k<br/>recovery without fuzzy (baseline)<br/>0.2%"]
  N2 --> N3
  style N3 fill:#dbeafe,stroke:#2563eb
  N3 --> R["ranked suggestions"]
```

**Steps**

1. **Exact walk** — Fast path; misses on a typo.  *Measured:* exact walk returns nothing 99.8% (p50 0.002 ms)
2. **SymSpell repair** — Edit distance ≤ 2 (≤ 1 for short tokens) per token.  *Measured:* SymSpell + re-walk overhead (ms, full fuzzy path)  (p50 0.027 ms)
3. **Re-walk** — Walk the corrected prefix and merge below exact hits.  *Measured:* typo-prefix recovery (fuzzy) 90.7%
4. **Return top-k** — Marked fuzzy=true with the matched prefix.  *Measured:* recovery without fuzzy (baseline) 0.2%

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

```mermaid
flowchart LR
  Q["zero-result query"]
  S0["1 · Trie + SymSpell<br/>reached 168 · won 165<br/>p50 0.3 ms"]
  Q --> S0
  style S0 fill:#bbf7d0,stroke:#475569
  S0 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S1["2 · T5-small (GPU)<br/>reached 3 · won 0<br/>p50 68.9 ms"]
  S0 -- no valid rewrite --> S1
  style S1 fill:#e2e8f0,stroke:#475569
  S1 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S2["3 · FAISS nearest query<br/>reached 3 · won 2<br/>p50 0.4 ms"]
  S1 -- no valid rewrite --> S2
  style S2 fill:#bbf7d0,stroke:#475569
  S2 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3["4 · Qwen3-VL / rules<br/>reached 1 · won 0<br/>p50 0.7 ms"]
  S2 -- no valid rewrite --> S3
  style S3 fill:#e2e8f0,stroke:#475569
  S3 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3 -- "all failed" --> U["unresolved: never force a rewrite"]
  style W fill:#bbf7d0,stroke:#10b981
  style U fill:#fee2e2,stroke:#e4572e
```

**Steps**

1. **Trie + SymSpell** — Compound-aware spelling / word-split correction against the query-log vocabulary.  *Measured:* reached 168, won 165 (98.2%), 0 candidates rejected for 0 hits, 3 for drift.
2. **T5-small (GPU)** — Fine-tuned seq2seq beam search (4 beams) → ranked rewrites with confidence.  *Measured:* reached 3, won 0 (0.0%), 6 candidates rejected for 0 hits, 5 for drift.
3. **FAISS nearest query** — BGE-small embedding → nearest proven high-yield query.  *Measured:* reached 3, won 2 (66.7%), 0 candidates rejected for 0 hits, 14 for drift.
4. **Qwen3-VL / rules** — Deep relaxation (typo_fix, relaxed_queries, synonyms); rule fallback when the server is offline.  *Measured:* reached 1, won 0 (0.0%), 0 candidates rejected for 0 hits, 4 for drift.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 168 | 165 | 98.2% | 1.0 | 0 | 3 | 0.27 / 0.49 |
| 2 · T5-small (GPU) | 3 | 0 | 0.0% | 3.7 | 6 | 5 | 68.91 / 72.91 |
| 3 · FAISS nearest query | 3 | 2 | 66.7% | 8.0 | 0 | 14 | 0.40 / 0.48 |
| 4 · Qwen3-VL / rules | 1 | 0 | 0.0% | 4.0 | 0 | 4 | 0.74 / 0.74 |

**Flow metrics:** Queries 168 · Rescue rate 99.4% · p50 ms (end-to-end) 0.279 · p95 ms (end-to-end) 0.519 · Throughput q/s 673.422 · Exact match 97.0% · Token F1 0.986 · Mean similarity 0.890

**Won by:** trie 165, t5 0, faiss 2, llm 0, unresolved 1

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `bow flex dumb bells` | trie | `bowflex dumbbells` | 0.7368 | 10 | trie | 9.9 |
| `noice canceling head phones` | trie | `noise cancelling headphones` | 0.8225 | 84 | trie | 9.2 |

![Flow C](outputs/screenshots/streamlit_flow_C.png)

### Flow D — Keyboard typos (Tier 2)

Adjacent-key, swapped, dropped or doubled characters; mostly fixed by SymSpell, leftovers by T5 / FAISS.

```mermaid
flowchart LR
  Q["zero-result query"]
  S0["1 · Trie + SymSpell<br/>reached 269 · won 249<br/>p50 0.3 ms"]
  Q --> S0
  style S0 fill:#bbf7d0,stroke:#475569
  S0 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S1["2 · T5-small (GPU)<br/>reached 20 · won 3<br/>p50 54.2 ms"]
  S0 -- no valid rewrite --> S1
  style S1 fill:#bbf7d0,stroke:#475569
  S1 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S2["3 · FAISS nearest query<br/>reached 17 · won 4<br/>p50 0.4 ms"]
  S1 -- no valid rewrite --> S2
  style S2 fill:#bbf7d0,stroke:#475569
  S2 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3["4 · Qwen3-VL / rules<br/>reached 0 · won 0<br/>not reached"]
  S2 -- no valid rewrite --> S3
  style S3 fill:#e2e8f0,stroke:#475569
  S3 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3 -- "all failed" --> U["unresolved: never force a rewrite"]
  style W fill:#bbf7d0,stroke:#10b981
  style U fill:#fee2e2,stroke:#e4572e
```

**Steps**

1. **Trie + SymSpell** — Compound-aware spelling / word-split correction against the query-log vocabulary.  *Measured:* reached 269, won 249 (92.6%), 0 candidates rejected for 0 hits, 20 for drift.
2. **T5-small (GPU)** — Fine-tuned seq2seq beam search (4 beams) → ranked rewrites with confidence.  *Measured:* reached 20, won 3 (15.0%), 23 candidates rejected for 0 hits, 53 for drift.
3. **FAISS nearest query** — BGE-small embedding → nearest proven high-yield query.  *Measured:* reached 17, won 4 (23.5%), 0 candidates rejected for 0 hits, 122 for drift.
4. **Qwen3-VL / rules** — Deep relaxation (typo_fix, relaxed_queries, synonyms); rule fallback when the server is offline.  *Measured:* reached 0, won 0, 0 candidates rejected for 0 hits, 0 for drift.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 269 | 249 | 92.6% | 1.0 | 0 | 20 | 0.33 / 0.62 |
| 2 · T5-small (GPU) | 20 | 3 | 15.0% | 4.0 | 23 | 53 | 54.23 / 71.70 |
| 3 · FAISS nearest query | 17 | 4 | 23.5% | 8.0 | 0 | 122 | 0.38 / 0.45 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 269 · Rescue rate 95.2% · p50 ms (end-to-end) 0.340 · p95 ms (end-to-end) 49.074 · Throughput q/s 221.127 · Exact match 91.4% · Token F1 0.940 · Mean similarity 0.859

**Won by:** trie 249, t5 3, faiss 4, llm 0, unresolved 13

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `runnign shos` | trie | `running shoes` | 0.7028 | 261 | trie | 9.0 |
| `waterprof jaket mens` | trie | `waterproof jacket mens` | 0.8247 | 8 | trie | 9.7 |

![Flow D](outputs/screenshots/streamlit_flow_D.png)

### Flow E — Over-constrained queries (Tier 2)

Too many attributes (size, unusual colour, price) → zero hits. T5 learns to drop the unsatisfiable constraints.

```mermaid
flowchart LR
  Q["zero-result query"]
  S0["1 · Trie + SymSpell<br/>reached 200 · won 0<br/>p50 0.7 ms"]
  Q --> S0
  style S0 fill:#e2e8f0,stroke:#475569
  S0 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S1["2 · T5-small (GPU)<br/>reached 200 · won 199<br/>p50 66.5 ms"]
  S0 -- no valid rewrite --> S1
  style S1 fill:#bbf7d0,stroke:#475569
  S1 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S2["3 · FAISS nearest query<br/>reached 1 · won 1<br/>p50 0.4 ms"]
  S1 -- no valid rewrite --> S2
  style S2 fill:#bbf7d0,stroke:#475569
  S2 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3["4 · Qwen3-VL / rules<br/>reached 0 · won 0<br/>not reached"]
  S2 -- no valid rewrite --> S3
  style S3 fill:#e2e8f0,stroke:#475569
  S3 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3 -- "all failed" --> U["unresolved: never force a rewrite"]
  style W fill:#bbf7d0,stroke:#10b981
  style U fill:#fee2e2,stroke:#e4572e
```

**Steps**

1. **Trie + SymSpell** — Compound-aware spelling / word-split correction against the query-log vocabulary.  *Measured:* reached 200, won 0 (0.0%), 198 candidates rejected for 0 hits, 0 for drift.
2. **T5-small (GPU)** — Fine-tuned seq2seq beam search (4 beams) → ranked rewrites with confidence.  *Measured:* reached 200, won 199 (99.5%), 276 candidates rejected for 0 hits, 2 for drift.
3. **FAISS nearest query** — BGE-small embedding → nearest proven high-yield query.  *Measured:* reached 1, won 1 (100.0%), 0 candidates rejected for 0 hits, 0 for drift.
4. **Qwen3-VL / rules** — Deep relaxation (typo_fix, relaxed_queries, synonyms); rule fallback when the server is offline.  *Measured:* reached 0, won 0, 0 candidates rejected for 0 hits, 0 for drift.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 200 | 0 | 0.0% | 1.0 | 198 | 0 | 0.69 / 1.23 |
| 2 · T5-small (GPU) | 200 | 199 | 99.5% | 3.7 | 276 | 2 | 66.49 / 96.49 |
| 3 · FAISS nearest query | 1 | 1 | 100.0% | 8.0 | 0 | 0 | 0.41 / 0.41 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 200 · Rescue rate 100.0% · p50 ms (end-to-end) 67.157 · p95 ms (end-to-end) 97.377 · Throughput q/s 14.270 · Exact match 97.0% · Token F1 0.995 · Mean similarity 0.859

**Won by:** trie 0, t5 199, faiss 1, llm 0, unresolved 0

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `mens size 11.5 waterproof neon yellow goretex trail running shoes under $40` | t5 | `waterproof goretex trail running shoes` | 0.8597 | 2 | trie → t5 | 123.8 |
| `size 8 hot pink lightweight yoga mat under $20` | faiss | `pink yoga mat` | 0.8599 | 7 | trie → t5 → faiss | 90.7 |

![Flow E](outputs/screenshots/streamlit_flow_E.png)

### Flow F — Over-constrained + typos (Tier 2)

Both problems at once — the hardest realistic case.

```mermaid
flowchart LR
  Q["zero-result query"]
  S0["1 · Trie + SymSpell<br/>reached 130 · won 3<br/>p50 0.8 ms"]
  Q --> S0
  style S0 fill:#bbf7d0,stroke:#475569
  S0 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S1["2 · T5-small (GPU)<br/>reached 127 · won 123<br/>p50 71.0 ms"]
  S0 -- no valid rewrite --> S1
  style S1 fill:#bbf7d0,stroke:#475569
  S1 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S2["3 · FAISS nearest query<br/>reached 4 · won 4<br/>p50 0.5 ms"]
  S1 -- no valid rewrite --> S2
  style S2 fill:#bbf7d0,stroke:#475569
  S2 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3["4 · Qwen3-VL / rules<br/>reached 0 · won 0<br/>not reached"]
  S2 -- no valid rewrite --> S3
  style S3 fill:#e2e8f0,stroke:#475569
  S3 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3 -- "all failed" --> U["unresolved: never force a rewrite"]
  style W fill:#bbf7d0,stroke:#10b981
  style U fill:#fee2e2,stroke:#e4572e
```

**Steps**

1. **Trie + SymSpell** — Compound-aware spelling / word-split correction against the query-log vocabulary.  *Measured:* reached 130, won 3 (2.3%), 126 candidates rejected for 0 hits, 0 for drift.
2. **T5-small (GPU)** — Fine-tuned seq2seq beam search (4 beams) → ranked rewrites with confidence.  *Measured:* reached 127, won 123 (96.9%), 209 candidates rejected for 0 hits, 17 for drift.
3. **FAISS nearest query** — BGE-small embedding → nearest proven high-yield query.  *Measured:* reached 4, won 4 (100.0%), 0 candidates rejected for 0 hits, 0 for drift.
4. **Qwen3-VL / rules** — Deep relaxation (typo_fix, relaxed_queries, synonyms); rule fallback when the server is offline.  *Measured:* reached 0, won 0, 0 candidates rejected for 0 hits, 0 for drift.

| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |
|---|---|---|---|---|---|---|---|
| 1 · Trie + SymSpell | 130 | 3 | 2.3% | 1.0 | 126 | 0 | 0.84 / 1.45 |
| 2 · T5-small (GPU) | 127 | 123 | 96.9% | 3.8 | 209 | 17 | 70.95 / 116.03 |
| 3 · FAISS nearest query | 4 | 4 | 100.0% | 8.0 | 0 | 0 | 0.48 / 0.58 |
| 4 · Qwen3-VL / rules | 0 | 0 | – | 0.0 | 0 | 0 | – |

**Flow metrics:** Queries 130 · Rescue rate 100.0% · p50 ms (end-to-end) 71.678 · p95 ms (end-to-end) 116.028 · Throughput q/s 13.436 · Exact match 91.5% · Token F1 0.966 · Mean similarity 0.819

**Won by:** trie 3, t5 123, faiss 4, llm 0, unresolved 0

**Worked examples**

| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |
|---|---|---|---|---|---|---|
| `womens size 8.5 trial runing shoes hot pink under $30` | t5 | `trail running shoes` | 0.7216 | 130 | trie → t5 | 82.1 |
| `kids size 3 electrick blue hiking botts under $25` | t5 | `hiking boots` | 0.7042 | 125 | trie → t5 | 72.4 |

![Flow F](outputs/screenshots/streamlit_flow_F.png)

### Flow G — Off-catalog query (must stay unresolved) (Tier 2)

Products the shop does not sell. The drift guardrail should refuse every rewrite instead of showing unrelated items.

```mermaid
flowchart LR
  Q["zero-result query"]
  S0["1 · Trie + SymSpell<br/>reached 40 · won 0<br/>p50 9.0 ms"]
  Q --> S0
  style S0 fill:#e2e8f0,stroke:#475569
  S0 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S1["2 · T5-small (GPU)<br/>reached 40 · won 1<br/>p50 60.6 ms"]
  S0 -- no valid rewrite --> S1
  style S1 fill:#bbf7d0,stroke:#475569
  S1 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S2["3 · FAISS nearest query<br/>reached 39 · won 3<br/>p50 8.9 ms"]
  S1 -- no valid rewrite --> S2
  style S2 fill:#bbf7d0,stroke:#475569
  S2 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3["4 · Qwen3-VL / rules<br/>reached 0 · won 0<br/>not reached"]
  S2 -- no valid rewrite --> S3
  style S3 fill:#e2e8f0,stroke:#475569
  S3 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3 -- "all failed" --> U["unresolved: never force a rewrite"]
  style W fill:#bbf7d0,stroke:#10b981
  style U fill:#fee2e2,stroke:#e4572e
```

**Steps**

1. **Trie + SymSpell** — Compound-aware spelling / word-split correction against the query-log vocabulary.  *Measured:* reached 40, won 0 (0.0%), 35 candidates rejected for 0 hits, 3 for drift.
2. **T5-small (GPU)** — Fine-tuned seq2seq beam search (4 beams) → ranked rewrites with confidence.  *Measured:* reached 40, won 1 (2.5%), 120 candidates rejected for 0 hits, 10 for drift.
3. **FAISS nearest query** — BGE-small embedding → nearest proven high-yield query.  *Measured:* reached 39, won 3 (7.7%), 0 candidates rejected for 0 hits, 305 for drift.
4. **Qwen3-VL / rules** — Deep relaxation (typo_fix, relaxed_queries, synonyms); rule fallback when the server is offline.  *Measured:* reached 0, won 0, 0 candidates rejected for 0 hits, 0 for drift.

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

```mermaid
flowchart LR
  Q["zero-result query"]
  S0["1 · Trie + SymSpell<br/>reached 300 · won 155<br/>p50 9.4 ms"]
  Q --> S0
  style S0 fill:#bbf7d0,stroke:#475569
  S0 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S1["2 · T5-small (GPU)<br/>reached 145 · won 129<br/>p50 89.2 ms"]
  S0 -- no valid rewrite --> S1
  style S1 fill:#bbf7d0,stroke:#475569
  S1 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S2["3 · FAISS nearest query<br/>reached 16 · won 5<br/>p50 12.8 ms"]
  S1 -- no valid rewrite --> S2
  style S2 fill:#bbf7d0,stroke:#475569
  S2 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3["4 · Qwen3-VL / rules<br/>reached 0 · won 0<br/>not reached"]
  S2 -- no valid rewrite --> S3
  style S3 fill:#e2e8f0,stroke:#475569
  S3 -- "valid: hits>=1, cos>=0.70" --> W["rewrite served"]
  S3 -- "all failed" --> U["unresolved: never force a rewrite"]
  style W fill:#bbf7d0,stroke:#10b981
  style U fill:#fee2e2,stroke:#e4572e
```

**Steps**

1. **Trie + SymSpell** — Compound-aware spelling / word-split correction against the query-log vocabulary.  *Measured:* reached 300, won 155 (51.7%), 127 candidates rejected for 0 hits, 16 for drift.
2. **T5-small (GPU)** — Fine-tuned seq2seq beam search (4 beams) → ranked rewrites with confidence.  *Measured:* reached 145, won 129 (89.0%), 208 candidates rejected for 0 hits, 53 for drift.
3. **FAISS nearest query** — BGE-small embedding → nearest proven high-yield query.  *Measured:* reached 16, won 5 (31.2%), 0 candidates rejected for 0 hits, 100 for drift.
4. **Qwen3-VL / rules** — Deep relaxation (typo_fix, relaxed_queries, synonyms); rule fallback when the server is offline.  *Measured:* reached 0, won 0, 0 candidates rejected for 0 hits, 0 for drift.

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

## Setup
```bash
pip install -r requirements.txt           # torch must be a CUDA build (tested: 2.15.0+cu132, RTX 3090)
cp .env.example .env                       # LOCAL_LLM_BASE_URL / LOCAL_LLM_MODEL / CUDA_VISIBLE_DEVICES
python scripts/run_e2e_pipeline.py         # data -> validate -> train T5 -> trie -> FAISS -> eval -> flows -> plots (~3 min)
pytest -q                                  # 36 tests
python -m src.api.app                      # API on :5055, Swagger at /apidocs
streamlit run src/ui/streamlit_app.py      # 6-tab workbench
python -m src.flows                        # (also run by the pipeline) 8-flow report -> outputs/metrics/flows_report.json
python scripts/compare_models.py           # model comparison -> outputs/metrics/model_comparison.json
python scripts/render_readme_docs.py       # regenerate this README from the metrics JSON
python scripts/verify_apps.py              # starts both servers, asserts every endpoint, Playwright screenshots (tabs + 8 flows)
```
Pipeline flags: `--skip-train`, `--epochs N`, `--use-llm-teacher` (adds hard pairs from the local Qwen3-VL when it is reachable).

## GPU acceleration details
| Component | How |
|---|---|
| T5-small training / inference | CUDA, `torch.autocast(bfloat16)`, AdamW, linear warmup, grad-clip, best-val-loss checkpoint, beam search (4 beams, length-normalised confidence), GPU-synchronised timing. `GradScaler` is wired in and activates only for `float16`. BF16 is used because T5 overflows in FP16 and Ampere supports BF16. |
| BGE-small-en-v1.5 | CUDA, FP16 weights, batch 256, normalised embeddings. |
| FAISS | **`faiss-cpu`** (no official Windows `faiss-gpu` wheel). Code tries `index_cpu_to_gpu` when `faiss-gpu` is installed and falls back to CPU; with 2.7k vectors a flat IP index is sub-millisecond anyway. |
| Local LLM | OpenAI-compatible `/chat/completions` with `json_schema` response format, health probe, LRU cache (`outputs/models/llm_rewrite_cache.json`) and a deterministic rule fallback (same output contract) when the server is offline. |

## Repository layout
`config/config.yaml` (all hyper-parameters) · `src/{config,services,flows}.py` · `src/data/` (catalog, generator, validator) · `src/models/` (trie, T5, matcher, cascade) · `src/utils/` (logger, GPU, LLM client) · `src/evaluation/` · `src/api/` · `src/ui/` · `scripts/` · `tests/` · `presentation/` · `outputs/` (`data/ models/ metrics/ plots/ logs/ screenshots/`, all generated).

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
1. **Typeahead & Search** – suggestions with CTR / CVR / hits, keystroke-by-keystroke simulation, "Showing results for … instead of …" rescue banner and cascade trace.
2. **Cascade X-Ray** – T5 vs FAISS vs Qwen3-VL (or rule fallback) side-by-side on presets, with candidates, similarity, hit counts and latency.
3. **Trie Explorer** – sliders for w1–w4, drop / down-rank / off guardrail modes, popularity baseline comparison, live "add query to trie".
4. **Training & Evaluation** – KPIs from `evaluation_report.json` and all plots.
5. **Batch Log Analyzer** – upload a CSV with a `query` column (or use the sample), batch-reformulate, rescue-rate / throughput, download enriched CSV.
6. **End-to-End Flows** – overall KPIs, an 8-flow comparison matrix and, for the selected flow, a stage diagram annotated with stage metrics, stage table, flow metrics and two live worked examples whose diagram highlights the path the query took.

Screenshots (full-content, from `verify_apps.py`) are in `outputs/screenshots/`: `streamlit_tab1…tab6_*.png`, `streamlit_flow_A…H.png`, `swagger_apidocs.png`.

| Tab 1 | Tab 2 | Tab 6 (flows) |
|---|---|---|
| ![t1](outputs/screenshots/streamlit_tab1_typeahead.png) | ![t2](outputs/screenshots/streamlit_tab2_cascade_xray.png) | ![t6](outputs/screenshots/streamlit_tab6_end_to_end_flows.png) |

## Presentation
`presentation/Autocomplete_Reformulation_Deck.pptx` (and `.pdf`): 83 slides covering the end-to-end flow, every model, overall / flow / stage metrics, model comparison, flows A–H, a Streamlit story, appendix and glossary. See `presentation/README.md` to rebuild.

## Honest caveats
* **Flow G (off-catalog):** 36 of 40 off-catalog queries stay unresolved (90 %); 4 are still "rescued" to a loosely related product (3 by FAISS, 1 by T5) because BGE-small similarities are compressed. Those are real guardrail misses.
* **Qwen3-VL was offline** (nothing listening on `localhost:8000`) for all benchmarks, so the "llm" stage ran the *rule fallback* and its numbers are not Qwen's. The live client path (JSON-schema call, caching, health probe) is covered by a mock-server test only. Start your server and re-run to measure it; `--use-llm-teacher` will then also enrich training pairs.
* **LLM stage in the cascade** is reached once in 767 queries, so its stage attribution is ~0; use the isolated numbers (§5.3) or the X-Ray tab to compare it.
* **Synthetic ground truth.** Pairs come from the project's own corruption model, so scores like 94 % exact match reflect how learnable that generator is, not production traffic. T5 val token-accuracy reaches 99.6 %.
* **Drift guardrail is coarse.** An off-catalog query ("quantum flux capacitor") can land near 0.73 with an unrelated product when forced through FAISS. The hits ≥ 1 check and cascade ordering limit this; a category-consistency check or cross-encoder rerank is the sensible next step.
* **Offline MRR favours popularity.** Impressions-only beats the composite ranker on MRR@5 because the evaluation samples by impressions; the composite's benefit (no dead ends) needs an online A/B test.
* Autocomplete is evaluated on queries from the same log the trie is built from (the usual offline setup, optimistic versus unseen queries).
* Standalone-stage tables (§5.3-5.4) use all 767 held-out queries; the T5 zero-shot comparison and the threshold sweep use smaller samples (250 and 300 + 40) as labelled.
* An unreachable LLM host costs one connect timeout per probe; offline verdicts are cached for 120 s (`/health` forces a refresh).
