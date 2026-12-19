# Presentation

`Hybrid_Retrieval_Reranking_Deck.pptx` (+ `.pdf`) - 97 slides.

Sections: Title, TOC, 1 Problem and solution, 2 End-to-end flow (high-level docs), 3 Detailed flow stage by stage,
4 Models and comparison, 5 Metrics (overall / flow / stage), 6 Flows A-H, 7 Streamlit story (10 scenes),
8 Appendix (A1-A10), 9 Glossary (abbreviations + domain terms).

All numbers are read from `../outputs/metrics/*.json` at build time.

## Rebuild
```
python scripts/run_end_to_end.py        # refresh metrics (from repo root)
python scripts/compare_models.py        # alternative-model comparison
python presentation/capture_story.py    # story screenshots (starts its own Streamlit on 8562)
python presentation/build_deck.py       # writes the .pptx
python presentation/render_pdf.py presentation/Hybrid_Retrieval_Reranking_Deck.pptx presentation/Hybrid_Retrieval_Reranking_Deck.pdf --png-dir presentation/qa
```
