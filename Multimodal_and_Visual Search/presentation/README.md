# Presentation

`Multimodal_Visual_Search_Deck.pptx` (+ `.pdf`) - 67 slides.

| Section | Slides | Content |
|---|---|---|
| Title, table of contents | 1-2 | |
| 1 Problem & solution | 3-5 | executive summary, three search modes, solution at a glance |
| 2 End-to-end flow & documentation | 6-12 | documentation journey, offline build, online request flow, stage contract, three fusion engines, guard rails, repo map |
| 3 Data & models | 13-20 | catalog, ground truth, **model inventory (all models)**, SigLIP vs OpenCLIP, CombinerNet, Qwen3-VL, index/re-rank, re-rank bug story |
| 4 Metrics & model comparison | 21-29 | metric levels, overall scorecard, encoder comparison, fusion comparison, model x flow matrix, latency by stage, stage-level matrices |
| 5 Flow by flow | 30-43 | flows A-G: diagram + stage metrics, then two worked examples each |
| 6 Streamlit story | 44-52 | nine screenshot scenes (shopper, merchandiser, catalog ops, ML engineer, lead) |
| 7 Wrap-up | 53-55 | conclusions, limitations, next steps |
| Appendix | 56-62 | config, REST API, training protocol, re-rank sweep, tests, reproduce, environment |
| Glossary & abbreviations | 63-67 | domain/modeling/retrieval terms (3 slides), abbreviations (2 slides) |

Every number is read from `data/*.json` (snapshots of `outputs/metrics/`), so the deck always matches the last run.

## Rebuild
```bash
python scripts/compare_models.py        # model comparison facts (optional refresh)
python -m src.flows                     # refresh flows_report.json
python presentation/build_deck.py       # -> .pptx
python presentation/render_pdf.py presentation/Multimodal_Visual_Search_Deck.pptx presentation/Multimodal_Visual_Search_Deck.pdf --png-dir presentation/qa
```
`assets/` holds copied plots, flow strips and cropped Streamlit screenshots; `qa/` has one PNG per slide for visual review.
