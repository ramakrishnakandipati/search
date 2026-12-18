/* Builds Hybrid_Search_Platform_Deck.pptx from data/deck_data.json.
 *   python presentation/collect_metrics.py     # refresh the data first (optional)
 *   node presentation/build_deck.js
 * Optional: set PPTX_SKILL_DIR to the pptx skill folder so the theme colours are written into the file.
 */
const fs = require("fs");
const path = require("path");
const L = require("./deck_lib");
const derive = require("./derive");

const OUT = path.join(__dirname, "Hybrid_Search_Platform_Deck.pptx");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data", "deck_data.json"), "utf-8"));

const SEC = [
  { key: "1 Summary and problem", no: "1", title: "Executive summary and the problem", sub: "Why one search style is not enough, and what we built" },
  { key: "2 Documentation and flow", no: "2", title: "High-level documentation and flow", sub: "Architecture, request path, artifacts and documentation map" },
  { key: "3 The models", no: "3", title: "The models", sub: "BM25, SPLADE, BGE + FAISS, RRF + router, reranker" },
  { key: "4 Detailed flow", no: "4", title: "Detailed flow with stage metrics", sub: "Flows A to E: stages, metrics, worked examples" },
  { key: "5 Models compared", no: "5", title: "Models compared across the flow", sub: "Build, latency, quality, success, fusion, ingestion, cost" },
  { key: "6 Metrics scorecards", no: "6", title: "Overall, flow and stage metrics", sub: "Scorecard, per-flow and per-stage tables" },
  { key: "7 Scenarios", no: "7", title: "Scenarios: a Streamlit story", sub: "Six people, eight screens from the real app" },
  { key: "8 Lessons and next steps", no: "8", title: "Lessons, limits and next steps", sub: "Takeaways, limitations, recommendations" },
  { key: "Appendix", no: "A", title: "Appendix", sub: "Config, API, dataset, full metrics, tests, environment" },
  { key: "Glossary", no: "G", title: "Glossary", sub: "Abbreviations and domain terms" },
];

(async () => {
  const X = { ...derive(D), SEC };
  const partA = require("./slides_a");
  const partB = require("./slides_b");
  const partC = require("./slides_c");
  const { fillToc } = await partA(L, X);
  await partB(L, X);
  await partC(L, X);
  fillToc();
  await L.pres.writeFile({ fileName: OUT });
  const skill = process.env.PPTX_SKILL_DIR;
  if (skill) {
    const { applyTheme } = require(path.join(skill, "scripts", "apply_theme.js"));
    await applyTheme(OUT, L.THEME);
    console.log("theme applied");
  } else {
    console.log("PPTX_SKILL_DIR not set: theme colours not embedded (deck still opens normally)");
  }
  console.log(`wrote ${OUT} with ${L.pres.slides.length} slides`);
})().catch((e) => { console.error(e); process.exit(1); });
