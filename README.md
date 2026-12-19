# Search & Ranking Projects

A collection of eight self-contained, GPU-accelerated e-commerce / enterprise search projects. Each one covers a different layer of a modern search stack, from query understanding to retrieval, ranking and business re-ranking. All projects run on **synthetic data** (so quality can be measured against known ground truth), and each ships with the same set of surfaces:

* a **Flask REST API** with Swagger (`/apidocs`),
* a **6-tab Streamlit workbench**,
* an **end-to-end flows** report (stage-level and flow-level metrics with worked examples),
* a **presentation deck** (`.pptx` + `.pdf`) in `presentation/`, rebuilt from the saved metrics JSON,
* unit and API tests (`tests/`) and a `scripts/` folder to rebuild everything.

This file is a high-level map. For architecture diagrams, setup commands, metrics and caveats, open the README inside each folder.

## Where each project sits in the search stack

```
 user query
     |
     v
 [Query-Understanding_and_Intent-Routing]   parse filters, residual query, pick ranker
 [Autocomplete_and_Query-Reformulation]     typeahead + rescue zero-result queries
     |
     v
 [Semantic_and_Concept-Search]              dense retrieval (vocabulary gap)
 [Hybrid-Lexical_and_Semantic-Search]       BM25/SPLADE + dense + RRF fusion
 [Multimodal_and_Visual Search]             image / text / image+text retrieval
     |
     v
 [End-to-End_Hybrid Retrieval_and_Cross-Encoder-Re-Ranking]   retrieve -> fuse -> cross-encoder -> LTR
 [Personalized_Learning-to-Rank]                              user/session-aware LTR + guardrails
 [Retail-ML-Search-Funnel]                                    full funnel optimised for revenue and margin
```

## Projects at a glance

| Folder | What it does | Key techniques | Headline result |
|---|---|---|---|
| [`Autocomplete_and_Query-Reformulation`](Autocomplete_and_Query-Reformulation/README.md) | Two-tier assistant: typeahead, then a cascade that rewrites zero-result queries | Weighted radix prefix trie, SymSpell, fine-tuned T5-small, BGE + FAISS, local Qwen3-VL with rule fallback, semantic-drift guardrail (cosine >= 0.70) | Zero-result rate 100% -> 1.8%; prefix MRR@5 0.647; autocomplete p95 0.040 ms |
| [`Query-Understanding_and_Intent-Routing`](Query-Understanding_and_Intent-Routing/README.md) | Turns long, ambiguous queries into structured filters, a residual semantic query and a ranker routing decision | DeBERTa-v3 + CRF student, Qwen3-VL teacher distillation, temperature calibration, ONNX GPU serving, deterministic fallback | Student serves traffic at about 13 ms; never returns a zero-result page because of a bad parse |
| [`Semantic_and_Concept-Search`](Semantic_and_Concept-Search/README.md) | Closes the vocabulary gap ("footwear for muddy trails" finds trail running shoes) | BGE-large dense retrieval, FAISS HNSW, fine-tuning with MultipleNegativesRankingLoss, BM25 and hybrid baselines, LLM catalog enrichment | Dense Recall@10 0.567 -> 0.733 after fine-tuning (BM25 0.400) |
| [`Hybrid-Lexical_and_Semantic-Search`](Hybrid-Lexical_and_Semantic-Search/README.md) | Dual-index product search that is exact on SKUs and strong on paraphrase | SKU-aware BM25 and/or SPLADE, BGE-large + FAISS, Reciprocal Rank Fusion, regex query router, optional `bge-reranker-large` | Fusion repairs each branch's misses (part numbers vs intent queries) |
| [`Multimodal_and_Visual Search`](Multimodal_and_Visual%20Search/README.md) | Image-to-image, text-to-image and composed (image + text modifier) retrieval | SigLIP (primary) and OpenCLIP (benchmark), three composed-query fusion engines incl. local Qwen3-VL, FAISS, two-stage re-ranker | Component comparison on a synthetic catalog (relative, not real-world, numbers) |
| [`End-to-End_Hybrid Retrieval_and_Cross-Encoder-Re-Ranking`](End-to-End_Hybrid%20Retrieval_and_Cross-Encoder-Re-Ranking/README.md) | 3-stage enterprise pipeline with a cross-encoder at the top | BM25 and BGE dense in parallel, RRF with dynamic bypass, FP16 cross-encoder, optional LightGBM business LTR, ONNX export, LLM-as-a-Judge | Cross-encoder adds about +0.08 NDCG@10 over fused retrieval (dense alone 0.837, RRF 0.817) |
| [`Personalized_Learning-to-Rank`](Personalized_Learning-to-Rank/README.md) | 4-stage funnel that fights popularity bias using user price sensitivity and session intent | Hybrid retrieval, feature store, LightGBM / XGBoost (CUDA) / DCN-v2 / ensemble, guardrails + MMR diversity | Learned rankers lift unbiased NDCG@10 from 0.256 (popularity) to 0.67-0.79 |
| [`Retail-ML-Search-Funnel`](Retail-ML-Search-Funnel/README.md) | Multi-stage retail ranking that optimises expected revenue and margin, not CTR | Query understanding, hybrid retrieval (BM25F + n-gram + bge-small), 8 LTR models + ensemble, multi-task heads (pCTR/pATC/pCVR/pReturn), margin optimiser, business re-rank | `E[profit] = pCTR * pATC * pCVR * margin * (1 - pReturn)` with hard filters and soft penalties |

## Common building blocks

* **Retrieval:** BM25 (lexical), BGE / SigLIP embeddings (dense), FAISS (flat, HNSW), Reciprocal Rank Fusion.
* **Ranking:** cross-encoders, LightGBM, XGBoost, DCN-v2, ensembles, MMR diversification.
* **Query side:** spell correction (SymSpell), NER / intent, fine-tuned T5, DeBERTa + CRF.
* **Local LLM / VLM:** Qwen3-VL or Qwen3-Coder served through an OpenAI-compatible endpoint, always paired with a deterministic fallback so the system works with the server off.
* **Evaluation:** Recall@k, MRR@10, NDCG@10 (plus business variants), zero-hit rate, per-stage and per-flow latency (p50 / p95).

## Standard folder layout (per project)

| Path | Contents |
|---|---|
| `README.md` | Architecture diagrams, stage-by-stage flows, metrics, model comparison, setup, API, caveats |
| `src/`, `api/`, `ui/` | Core library, Flask + Swagger service, Streamlit workbench |
| `scripts/` | End-to-end pipeline runner, flows runner, model comparison |
| `outputs/` | Generated models, indices, metrics JSON, plots, screenshots |
| `presentation/` | Deck (`.pptx` + `.pdf`), builder scripts and its own `README.md` |
| `tests/` | Unit and API tests |

## Getting started

1. Pick a project folder and read its `README.md` (Quick start / Setup section).
2. Install its `requirements.txt` (PyTorch must be a CUDA build; the projects were measured on an RTX 3090).
3. Run the project's end-to-end script (usually `python scripts/run_e2e_pipeline.py`, or the equivalent named in its README). Most have a quick `--small` smoke mode.
4. Start the API and the Streamlit workbench. The default ports differ per project (for example 5000, 5055, 5070 for APIs, and 8501 or 8560 for Streamlit), so check each README before running several at once.

## Notes

* All metrics are from synthetic data. They show the relative behaviour of components and are not real-world performance claims.
* Each project's README has an "honest caveats / limitations" section; read it before reusing a number.
