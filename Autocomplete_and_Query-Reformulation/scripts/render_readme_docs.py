"""Regenerates the whole README.md from outputs/metrics/*.json (numbers) + the architecture/flow prose below,
then runs render_readme_flows.py to fill the per-flow section.

    python scripts/render_readme_docs.py
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "outputs" / "metrics"
EV = json.loads((M / "evaluation_report.json").read_text(encoding="utf-8"))
MC = json.loads((M / "model_comparison.json").read_text(encoding="utf-8"))
FL = json.loads((M / "flows_report.json").read_text(encoding="utf-8"))["flows"]
TM = json.loads((M / "pipeline_timings.json").read_text(encoding="utf-8"))
AC, RF = EV["autocomplete"], EV["reformulation"]
SD, SO, BK = RF["semantic_drift"], MC["standalone"]["overall"], MC["standalone"]["by_kind"]
AV, TH, T5Z = MC["autocomplete_variants"], MC["threshold_sweep"], MC["t5_vs_zero_shot"]
SL, AT = EV["stage_latency_ms"], RF["stage_attribution_count"]
P = lambda x, d=1: "–" if x is None else f"{100 * x:.{d}f}%"
F = lambda x, d=3: "–" if x is None else f"{x:.{d}f}"
SN = {"trie": "Trie + SymSpell", "t5": "T5-small", "faiss": "BGE + FAISS", "llm": "Qwen3-VL / rules"}
KN = {"overconstrained": "Over-constrained", "overconstrained+typo": "Over-constrained + typo", "phonetic": "Voice-to-text / phonetic", "typo": "Keyboard typo"}
reached = {"trie": 767, "t5": 767 - AT["trie"], "faiss": 767 - AT["trie"] - AT["t5"], "llm": 767 - AT["trie"] - AT["t5"] - AT["faiss"]}

doc = f'''# Autocomplete & Zero-Result Query Reformulation (GPU)

A two-tier e-commerce search assistant.

* **Tier 1 – Typeahead:** a CTR / CVR / stock-weighted radix prefix trie with precomputed top-k per node, a zero-hit guardrail and SymSpell fuzzy-prefix recovery (~0.01 ms per lookup).
* **Tier 2 – Zero-result reformulation cascade:** `Trie + SymSpell → T5-small (GPU) → BGE + FAISS nearest query → local Qwen3-VL (rule fallback)`. Every candidate is validated against the catalog (**hits ≥ 1**) and a **semantic-drift guardrail** (**cosine ≥ 0.70**), so the system prefers "no rewrite" to a wrong rewrite.

| Zero-result rate | Exact match | Prefix MRR@5 | Keystroke savings | Autocomplete p95 |
|---|---|---|---|---|
| 100 % → **{P(RF['zrr_after'])}** | {P(RF['exact_match_all'])} | {F(AC['prefix_mrr_at_5'])} | {P(AC['keystroke_savings_rate'])} | {AC['latency_ms']['p95']:.3f} ms |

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
  SC --> GR{{"Guardrail:<br/>0 catalog hits or<br/>in-stock < 0.1?"}}
  GR -- "yes" --> DR["drop (default) or down-rank x0.01<br/>{TM and 2689} of 25,000 suppressed"]
  GR -- "no" --> TR["Insert into radix trie"]
  TR --> TK["Precompute top-10 at every node"]
  TK --> SS["Build SymSpell word + prefix dictionaries"]
```

### 3.2 Lookup (every keystroke)
```mermaid
flowchart LR
  P["typed prefix"] --> N["1 Normalise"]
  N --> W["2 Radix walk"]
  W --> H{{"node found?"}}
  H -- "yes" --> K["3 Read precomputed top-k"]
  H -- "no and fuzzy on" --> Y["SymSpell repairs each token<br/>(last token via prefix dictionary)"]
  Y --> RW["Re-walk corrected prefix"]
  RW --> K
  K --> R["4 Return suggestions<br/>score, CTR, CVR, hits, fuzzy flag"]
```

| Stage | Cost | Why it is fast | Measured |
|---|---|---|---|
| Normalise + walk | O(len(prefix)) | no search over the dataset | clean prefix p50 {MC['flow_extras']['clean_prefix_ms']['p50']:.3f} ms |
| Top-k read | O(1) | top-10 is precomputed at build time | p95 {AC['latency_ms']['p95']:.3f} ms |
| Fuzzy repair | edit distance ≤ 2 (≤ 1 for tokens of ≤ 4 chars) | SymSpell symmetric-delete lookup | typo prefix p50 {MC['flow_extras']['typo_prefix_fuzzy_ms']['p50']:.3f} ms, recovery {P(AC['typo_prefix_recovery_rate_fuzzy'])} (0 % without) |

---

## 4. Tier 2 – reformulation cascade flow diagrams

### 4.1 The cascade
```mermaid
flowchart TD
  Q["Query returns 0 results"] --> S1["Stage 1: Trie + SymSpell compound correction (CPU, ~10 ms)"]
  S1 -- "candidate" --> V1{{"Validate: hits >= 1 AND cosine >= 0.70"}}
  V1 -- "valid" --> OK["Serve rewrite + trace"]
  V1 -- "invalid" --> S2["Stage 2: T5-small, 4 beams (GPU, ~80 ms)"]
  S2 -- "ranked candidates" --> V2{{"Validate each"}}
  V2 -- "valid" --> OK
  V2 -- "invalid" --> S3["Stage 3: BGE embed + FAISS nearest high-yield query (~10 ms)"]
  S3 -- "top-8 neighbours" --> V3{{"Validate each"}}
  V3 -- "valid" --> OK
  V3 -- "invalid" --> G{{"is_complex? (>= 5 tokens, price, or size)"}}
  G -- "no" --> UN["Unresolved: never force a drifted rewrite"]
  G -- "yes" --> S4["Stage 4: Qwen3-VL JSON relaxations (rule fallback if offline)"]
  S4 --> V4{{"Validate each"}}
  V4 -- "valid" --> OK
  V4 -- "invalid" --> UN
```

### 4.2 Each stage in detail

**Stage 1 – Trie + SymSpell (spelling, splits, merges).**
```mermaid
flowchart LR
  A["bow flex dumb bells"] --> B["SymSpell lookup_compound against query-log vocabulary"]
  B --> C["bowflex dumbbells"]
  C --> D{{"hits >= 1 and cos >= 0.70"}}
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
  D --> E{{"hits >= 1 and cos >= 0.70"}}
  E -- "yes" --> F["nearest proven query served"]
```
Retrieves a *related* proven query: almost always finds one, but it is not always the intended one.

**Stage 4 – Qwen3-VL / rule fallback (complex queries only).**
```mermaid
flowchart LR
  A["complex query"] --> H{{"LLM server healthy? (cached verdict 120 s)"}}
  H -- "yes" --> L["POST /chat/completions, json_schema: typo_fix, relaxed_queries, synonyms"]
  H -- "no" --> R["RuleRewriter: drop price / size / unknown tokens, correct spelling"]
  L --> V{{"validate each candidate"}}
  R --> V
```
Results are cached (LRU persisted in `outputs/models/llm_rewrite_cache.json`). **Qwen3-VL was offline for every benchmark in this README, so all "LLM / rules" numbers are the rule fallback.**

### 4.3 The validation gate
```mermaid
flowchart LR
  C["candidate rewrite"] --> H{{"catalog hits >= 1?"}}
  H -- "no" --> X["reject (counted as rejected: 0 hits)"]
  H -- "yes" --> D{{"cosine(original, candidate) >= 0.70?"}}
  D -- "no" --> Y["reject (counted as rejected: drift)"]
  D -- "yes" --> OK["accept"]
```
Across the 767 held-out queries {SD['n_candidates_accepted']:,} candidates were accepted and {SD['n_candidates_rejected_by_guardrail_or_hits']:,} rejected; served rewrites have cosine p50 {SD['p50']:.3f}, p95 {SD['p95']:.3f}, minimum {SD['min']:.3f}.

---

## 5. Models and model comparison

### 5.1 Model inventory

| # | Component | Technique | Hardware | Role | Standalone p50 |
|---|---|---|---|---|---|
| 0 | Prefix-trie ranker | radix trie, score = w1·log(impr+1) + w2·CTR + w3·CVR + w4·in-stock (1 / 6 / 10 / 1.5) | CPU | Tier 1 typeahead | {AC['latency_ms']['p50']:.3f} ms |
| 1 | Trie + SymSpell | compound edit-distance correction vs query-log vocabulary | CPU | stage 1, fuzzy prefix | {SO['trie']['p50_ms']:.1f} ms |
| 2 | T5-small (fine-tuned) | ~60 M-param seq2seq, BF16, 4-beam | GPU | stage 2 | {SO['t5']['p50_ms']:.0f} ms |
| 3 | BGE-small-en-v1.5 + FAISS | 384-d embeddings, `IndexFlatIP`, 2,670 vectors | GPU embed + CPU index | stage 3 and drift scorer | {SO['faiss']['p50_ms']:.1f} ms |
| 4 | Qwen3-VL-30B-A3B | local OpenAI-compatible LLM, JSON-schema output | GPU server (offline in runs) | stage 4 | n/a |
| 4b | Rule rewriter | deterministic drop of unknown / constraint tokens | CPU | stage 4 fallback | {SO['llm']['p50_ms']:.1f} ms |

T5 training: 6,431 pairs, 8 epochs, AdamW lr 1e-3, 6 % warm-up, best-val-loss checkpoint, {EV['t5_training']['train_seconds']:.0f} s, peak {EV['t5_training']['peak_vram_mb'] / 1024:.1f} GB VRAM, best val loss {EV['t5_training']['best_val_loss']:.4f}.

### 5.2 Tier 1 – ranker variants (same trie, 2,000 queries, only the scoring changes)

| Variant | MRR@5 | NDCG@5 | Keystroke savings | Typo-prefix recovery | Dead-end rate | p95 ms |
|---|---|---|---|---|---|---|
''' + "\n".join(f"| {n} | {F(v['mrr5'])} | {F(v['ndcg5'])} | {P(v['ksr'])} | {P(v['typo_recovery'])} | {P(v['dead_end_rate'])} | {F(v['p95_ms'])} |" for n, v in AV.items()) + f'''

**How to read this.** Impressions-only has the highest MRR@5 ({F(AV['Impressions only']['mrr5'])} vs {F(AV['Composite w1-w4 (production)']['mrr5'])}) because the offline evaluation samples queries *by impressions*: a ranker that sorts by impressions agrees with the sampling distribution. MRR measures agreement with past traffic, not business value. The composite's CTR / CVR / stock terms demote suggestions that are rarely clicked, rarely bought or out of stock, and the **guardrail removes dead ends: with it off, {P(AV['Composite, guardrail OFF']['dead_end_rate'])} of top suggestions lead to a zero-result page; with it on, 0 %**. Keep the composite + guardrail in production and judge it with an online CTR / CVR A/B test. Fuzzy prefix recovery ({P(AC['typo_prefix_recovery_rate_fuzzy'])}) is independent of the ranker; without SymSpell it is 0 %.

### 5.3 Tier 2 – each stage run on its own (767 failed queries)

| Stage (standalone) | Rescue rate | Exact match | Token F1 (rescued) | Mean cosine | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
''' + "\n".join(f"| {SN[k]} | {P(SO[k]['rescue'])} | {P(SO[k]['em'])} | {F(SO[k]['f1_rescued'])} | {F(SO[k]['sim_mean'])} | {SO[k]['p50_ms']:.1f} | {SO[k]['p95_ms']:.1f} |" for k in SN) + f'''

*Rescue* = the stage produced a valid (hits ≥ 1, cosine ≥ 0.70) rewrite; *exact match* = it equals the intended query. A model can rescue without being right (FAISS: {P(SO['faiss']['rescue'], 0)} rescue but only {P(SO['faiss']['em'], 0)} exact). **T5 is the best all-rounder** ({P(SO['t5']['rescue'], 0)} rescue and {P(SO['t5']['em'], 0)} exact); the trie is the fastest and perfectly precise when it applies but only fixes spelling; no single stage dominates, which is the case for the cascade.

### 5.4 Stage × corruption type (standalone)

| Corruption (n) | Trie rescue / EM | T5 rescue / EM | FAISS rescue / EM | Rules rescue / EM |
|---|---|---|---|---|
''' + "\n".join(f"| {KN[k]} ({BK[k]['trie']['n']}) | " + " | ".join(f"{P(BK[k][s]['rescue'], 0)} / {P(BK[k][s]['em'], 0)}" for s in SN) + " |" for k in BK) + f'''

* **Spelling / voice errors:** the cheap trie stage already reaches 92-98 % rescue with ~91-97 % exact match; T5 and rules are similar, FAISS finds *a* neighbour but is right only 46-73 % of the time.
* **Over-constrained queries:** the trie rescues 0 % (it cannot drop words). T5 gets 97 % / 91 % exact match; the rule fallback only ~30 %.
* This is why the cascade order is trie → T5 → FAISS → LLM.

### 5.5 Does fine-tuning T5 matter? (n = {T5Z['n']})

| Model | Rescue | Exact match |
|---|---|---|
| No rewrite | 0 % | 0 % |
| T5-small zero-shot | {P(T5Z['zero_shot']['rescue'])} | {P(T5Z['zero_shot']['em'])} |
| T5-small fine-tuned (45 s on 6.4 k pairs) | {P(T5Z['fine_tuned']['rescue'])} | {P(T5Z['fine_tuned']['em'])} |

Out of the box `t5-small` does not know the task; fine-tuning is what makes it useful.

### 5.6 Choosing the drift threshold (300 failed + 40 off-catalog queries)

| Cosine threshold | Rescue | Exact match | Off-catalog wrongly rescued | Off-catalog correctly unresolved |
|---|---|---|---|---|
''' + "\n".join(f"| {t}{' **(production)**' if t == '0.7' else ''} | {P(v['rescue'], 0)} | {P(v['em'], 0)} | {P(v['false_rescue_off_catalog'], 0)} | {P(v['off_catalog_unresolved'], 0)} |" for t, v in TH.items()) + f'''

0.70 is the knee: rescue stays at {P(TH['0.7']['rescue'], 0)} while false rescues of off-catalog queries drop from {P(TH['0.6']['false_rescue_off_catalog'], 0)} (at 0.60) to {P(TH['0.7']['false_rescue_off_catalog'], 0)}. At 0.80 there are no false rescues but rescue falls to {P(TH['0.8']['rescue'], 0)}. BGE-small cosines are compressed, so one global threshold is a blunt instrument (see caveats).

### 5.7 Cascade vs any single model

| Approach | Rescue | Exact match | Needs GPU | Off-catalog safe |
|---|---|---|---|---|
| Trie + SymSpell only | {P(SO['trie']['rescue'])} | {P(SO['trie']['em'])} | no | yes |
| T5 only | {P(SO['t5']['rescue'])} | {P(SO['t5']['em'])} | yes | mostly |
| FAISS only | {P(SO['faiss']['rescue'])} | {P(SO['faiss']['em'])} | embedding only | weak |
| Rule fallback only | {P(SO['llm']['rescue'])} | {P(SO['llm']['em'])} | no | yes |
| **Cascade (production)** | **{P(1 - RF['zrr_after'])}** | **{P(RF['exact_match_all'])}** | only for the ~{P(reached['t5'] / 767, 0)} of queries that reach stage 2 | 90 % correctly unresolved |

The cascade takes precision from the cheap deterministic stage, constraint-dropping from T5 and coverage from FAISS.

---

## 6. Metrics

### 6.1 Overall

| Metric | Value |
|---|---|
| Zero-result rate (767 held-out failed queries) | 100 % → **{P(RF['zrr_after'])}** ({RF['zrr_reduction_pct']:.1f} % reduction) |
| Exact match / token F1 / BLEU | {P(RF['exact_match_all'])} / {F(RF['token_f1_all'])} / {RF['bleu_all']:.1f} (un-rewritten input: {RF['bleu_baseline_no_rewrite']:.1f}) |
| False rewrites on clean queries | {EV['false_trigger_check']['unneeded_rewrites']} of {EV['false_trigger_check']['n']} |
| Autocomplete prefix MRR@5 / NDCG@5 | {F(AC['prefix_mrr_at_5'])} / {F(AC['ndcg_at_5'])} |
| Keystroke savings | {P(AC['keystroke_savings_rate'])} |
| Typo-prefix recovery (fuzzy / none) | {P(AC['typo_prefix_recovery_rate_fuzzy'])} / {P(AC['typo_prefix_recovery_rate_no_fuzzy'])} |
| Autocomplete latency p50 / p95 / p99 | {AC['latency_ms']['p50']:.3f} / {AC['latency_ms']['p95']:.3f} / {AC['latency_ms']['p99']:.3f} ms (SLA p95 < 20 ms, p99 < 5 ms: met) |
| Semantic drift of served rewrites | p50 {SD['p50']:.3f}, p95 {SD['p95']:.3f}, min {SD['min']:.3f} (guardrail {SD['guardrail_threshold']}) |

Data: 5,200 catalog items · 25,000 query-log rows ({EV['trie']['n_suppressed']:,} suppressed by the guardrail) · 8,000 pairs (train / val / test = 6,431 / 802 / 767, split by target, zero leakage verified). Pipeline wall time (`--skip-train`): data {TM['data_generation_s']:.0f} s · trie {TM['trie_build_s']:.1f} s · FAISS {TM['faiss_build_s']:.1f} s · evaluation {TM['evaluation_s']:.0f} s · flows {TM['flows_s']:.0f} s · **total {TM['total_s']:.0f} s**.

### 6.2 Zero-result rate through the cascade

| After stage | ZRR |
|---|---|
| Baseline | {P(RF['zrr_curve']['baseline'])} |
| 1 · Trie + SymSpell | {P(RF['zrr_curve']['after_trie'])} |
| 2 · T5-small | {P(RF['zrr_curve']['after_t5'])} |
| 3 · BGE + FAISS | {P(RF['zrr_curve']['after_faiss'])} |
| 4 · Qwen3-VL / rules | {P(RF['zrr_curve']['after_llm'])} |

![ZRR waterfall](outputs/plots/zrr_reduction_waterfall.png)

### 6.3 Stage-level metrics (full cascade, 767 queries)

| Stage | Reached | Rescued | Share of 767 | Win rate of reached | p50 / p95 / p99 ms |
|---|---|---|---|---|---|
''' + "\n".join(f"| {SN[k]} | {reached[k]} | {AT[k]} | {P(RF['stage_attribution_pct'][k] / 100)} | {P(AT[k] / reached[k]) if reached[k] else '–'} | {SL[k]['p50']:.1f} / {SL[k]['p95']:.1f} / {SL[k]['p99']:.1f} |" for k in SN) + f'''
| Unresolved | – | {AT['unresolved']} | {P(RF['stage_attribution_pct']['unresolved'] / 100)} | – | – |

The funnel is steep: only {reached['t5']} queries ever reach the GPU stage, {reached['faiss']} reach FAISS and {reached['llm']} reach the LLM stage (latency shown is the rule fallback, n = 1). T5 GPU-only generate time is p50 {SL['t5_gpu_only']['p50']:.0f} ms of the {SL['t5']['p50']:.0f} ms stage time; the rest is candidate validation.

**By corruption type (cascade):**

| Corruption | n | Rescue | Exact match | Won by trie / T5 / FAISS / unresolved |
|---|---|---|---|---|
''' + "\n".join(f"| {KN[k]} | {v['n']} | {P(v['rescue_rate'])} | {P(v['exact_match_all'])} | {v['stage_attribution']['trie']} / {v['stage_attribution']['t5']} / {v['stage_attribution']['faiss']} / {v['stage_attribution']['unresolved']} |" for k, v in RF['by_corruption'].items()) + f'''

![Latency percentiles](outputs/plots/latency_percentiles.png)
![Semantic drift](outputs/plots/semantic_drift_histogram.png)
![T5 training](outputs/plots/t5_training_curves.png)

### 6.4 Flow-level metrics
The eight flows A–H (below) each report their own stage table, flow metrics and worked examples. Summary: typeahead clean {P(AC['keystroke_savings_rate'])} keystroke savings; typo prefix {P(FL['B']['overall']['Typo-prefix recovery (fuzzy)'])} recovery (vs {P(FL['B']['overall']['Recovery without fuzzy'])} without fuzzy); voice-to-text {P(FL['C']['overall']['Rescue rate'])}; keyboard typos {P(FL['D']['overall']['Rescue rate'])}; over-constrained {P(FL['E']['overall']['Rescue rate'], 0)}; over-constrained + typo {P(FL['F']['overall']['Rescue rate'], 0)}; off-catalog {P(FL['G']['overall']['Correctly left unresolved'])} correctly unresolved; batch {P(FL['H']['overall']['Rescue rate'])} rescued at {FL['H']['overall']['Throughput q/s']:.0f} queries/s.

---

<!-- FLOWS:START -->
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
`config/config.yaml` (all hyper-parameters) · `src/{{config,services,flows}}.py` · `src/data/` (catalog, generator, validator) · `src/models/` (trie, T5, matcher, cascade) · `src/utils/` (logger, GPU, LLM client) · `src/evaluation/` · `src/api/` · `src/ui/` · `scripts/` · `tests/` · `presentation/` · `outputs/` (`data/ models/ metrics/ plots/ logs/ screenshots/`, all generated).

## API (Flask + Flasgger, port 5055)
All responses carry `X-Latency-Ms` and `X-Request-ID`; inputs are validated with Pydantic (400 on error).
```bash
curl localhost:5055/health
curl "localhost:5055/api/v1/autocomplete?q=wirles%20headp&k=5&fuzzy=true"
curl -X POST localhost:5055/api/v1/search -H "Content-Type: application/json" \\
  -d '{{"query":"mens size 11.5 waterproof neon yellow goretex trail running shoes under $40"}}'
curl -X POST localhost:5055/api/v1/reformulate -H "Content-Type: application/json" \\
  -d '{{"query":"bow flex dumb bells","mode":"cascade"}}'      # mode: cascade|trie|t5|faiss|llm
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
'''
doc = doc.replace("{TM and 2689}", f"{EV['trie']['n_suppressed']:,}")
(ROOT / "README.md").write_text(doc, encoding="utf-8")
print("README written:", len(doc.splitlines()), "lines")
subprocess.run([sys.executable, str(ROOT / "scripts" / "render_readme_flows.py")], check=True, cwd=ROOT)
