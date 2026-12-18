# Presentation: GPU Hybrid Lexical + Semantic Search

`Hybrid_Search_Platform_Deck.pptx` (85 slides) and `Hybrid_Search_Platform_Deck.pdf` (same deck).

## Contents

| Section | Slides | What it covers |
|---|---|---|
| Front matter | 1-2 | Title, table of contents with slide numbers |
| 1 Summary and problem | 3-6 | Executive summary, why one search style fails, solution, capabilities |
| 2 Documentation and flow | 7-11 | Five flows A-E, 7-step request path with latency, architecture layers, documentation map |
| 3 The models | 12-19 | BM25 + SKU tokenizer, SPLADE, BGE + FAISS, RRF + router + zero-hit guard, reranker, Flat vs HNSW |
| 4 Detailed flow | 20-34 | Flows A-E: stage metrics and worked examples (Flow C: latency, rank by stage, six traces) |
| 5 Models compared | 35-45 | Build, latency, quality (4 metrics), per-slice, success rates, fusion rescue/loss, ingestion, cost, verdict |
| 6 Metrics scorecards | 46-50 | Overall scorecard, flow-level table, stage-level tables |
| 7 Scenarios | 51-60 | Eight story slides using real Streamlit screenshots |
| 8 Lessons | 61-65 | Takeaways, limitations, next steps, closing |
| Appendix | 66-78 | Config, API, tab map, dataset, full metric tables, latency, tests, environment, edge cases, repo map, gallery |
| Glossary | 79-85 | Abbreviations (20) and key domain / retrieval / system / metric terms (23) |

Every number is read from `data/deck_data.json`, which `collect_metrics.py` builds from
`outputs/metrics/*.json` plus a fresh latency / FAISS / model-size measurement. Nothing is typed in by hand
except narrative text.

## Rebuild

```bash
python presentation/collect_metrics.py          # refresh data/deck_data.json (needs the built indexes + GPU)
python presentation/prepare_assets.py           # crop outputs/screenshots into assets/story/
cd presentation && npm install                  # pptxgenjs, sharp
node build_deck.js                              # writes Hybrid_Search_Platform_Deck.pptx
python render_pdf.py Hybrid_Search_Platform_Deck.pptx Hybrid_Search_Platform_Deck.pdf   # Chromium, no Office needed
python check_fit.py Hybrid_Search_Platform_Deck.pptx                                    # text-fit / overlap estimate
```

Optional: set `PPTX_SKILL_DIR` (and `NODE_PATH` to `presentation/node_modules`) to embed the theme colours in the file.

## Files

- `build_deck.js` entry point; `deck_lib.js` theme and helpers; `derive.js` data accessors
- `slides_a.js` sections 1-3, `slides_b.js` sections 4-6, `slides_c.js` sections 7-8, appendix, glossary
- `assets/story/` cropped screenshots used by the scenario slides
