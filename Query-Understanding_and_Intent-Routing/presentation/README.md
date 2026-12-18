# Presentation: Query Understanding & Intent Routing

| File | What it is |
|---|---|
| `QU_Intent_Routing_Deck.pptx` | 50-slide deck (editable) |
| `QU_Intent_Routing_Deck.pdf` | PDF render of the same deck |
| `build_deck.py` | builds the deck from the saved metrics JSON, plots and Streamlit screenshots |
| `deck_lib.py`, `render_pdf.py` | python-pptx helpers; PPTX -> HTML -> PDF (Playwright, no LibreOffice needed) |
| `data/` | snapshots of `outputs/metrics/*.json` used for the numbers |
| `assets/` | plots and cropped screenshots used by the slides |
| `qa/` | slide PNGs from the last render (review only) |

## Contents
1. Title, table of contents, executive summary
2. Problem and solution at a glance
3. High-level end-to-end documentation flow (offline / online / operations) and the detailed stage-by-stage contract
4. Data and taxonomy, **all models** (small and base students, ONNX graph, heuristic, Qwen teacher, simulated teacher, keyword baseline), architecture, training, teacher, ONNX serving
5. **Overall metrics**, **model comparison** (quality, per-tag F1, latency), **flow-level** metrics, one slide per flow A-E with stage metrics and two examples, **stage-level** metrics across flows, model-by-flow comparison
6. **Streamlit story**: 11 scenes (Maya's query, PM batch audit, ML engineer, model owner, SRE, team flows overview, flows A-E)
7. Conclusions, limitations, next steps
8. **Appendix** (config, API, per-tag F1 for every model, latency, reproduce, tests), **Glossary** (3 slides), **Abbreviations** (2 slides)

## Rebuild
```bash
python scripts/compare_models.py          # refreshes outputs/metrics/model_comparison.json
python presentation/build_deck.py         # writes the .pptx
python presentation/render_pdf.py presentation/QU_Intent_Routing_Deck.pptx presentation/QU_Intent_Routing_Deck.pdf --png-dir presentation/qa
```

## Caveats stated in the deck
- Data is template-generated from the same taxonomy the grounder and heuristic use, so in-distribution scores are optimistic and the dictionary heuristic looks strong.
- The Qwen3-VL teacher was never run (no server reachable). Flow B uses a clearly-labelled simulated teacher.
- The RTX 3090 was shared with other processes; latency is indicative.
