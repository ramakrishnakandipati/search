# Presentation: Autocomplete & Zero-Result Query Reformulation

* `Autocomplete_Reformulation_Deck.pptx` – 83-slide deck (editable). `Autocomplete_Reformulation_Deck.pdf` – PDF render.
* Sections: problem & solution · end-to-end flow & documentation · data · all models · overall / flow / stage metrics · model comparison ·
  flows A–H (2 examples each) · Streamlit story (9 scenes) · wrap-up · appendix · glossary & abbreviations (with table of contents).
* Every number is read from `outputs/metrics/{evaluation_report,flows_report,model_comparison}.json` (snapshots in `data/`).

Rebuild:
```bash
python scripts/compare_models.py        # model_comparison.json (once)
python presentation/capture_story.py    # story screenshots -> assets/raw (starts Streamlit on :8601)
python presentation/build_deck.py       # pptx (crop boxes for story scenes: story_crops.json)
python presentation/render_pdf.py presentation/Autocomplete_Reformulation_Deck.pptx presentation/Autocomplete_Reformulation_Deck.pdf --png-dir presentation/qa
```
The PDF is rendered via python-pptx -> HTML -> headless Chromium (an approximation of PowerPoint's rendering).
Caveat repeated in the deck: Qwen3-VL was offline for all runs, so "LLM" numbers are the rule fallback.
