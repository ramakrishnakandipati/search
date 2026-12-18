# Presentation

- `Personalized_LTR_Platform_Deck.pptx` - 44-slide deck (editable); `Personalized_LTR_Platform_Deck.pdf` - same, rendered.
- Contents: TOC, problem, 4-stage funnel, high-level end-to-end documentation flow, data, every stage and model
  (XGBoost, LightGBM, DCN-v2, Ensemble), overall / flow-level / stage-level metrics, model comparison across flows,
  Streamlit screenshot story, conclusions, appendix (config, features, per-example metrics, latency, testing),
  glossary (3 slides) and abbreviations.
- Rebuild: `python presentation/build_deck.py` (reads `outputs/metrics/*.json`, `outputs/plots`, `outputs/screenshots`;
  numbers in the deck always match the latest run).
- PDF: `python presentation/render_pdf.py presentation/Personalized_LTR_Platform_Deck.pptx presentation/Personalized_LTR_Platform_Deck.pdf`
- `data/` JSON snapshots and `assets/` images are the deck's inputs.
