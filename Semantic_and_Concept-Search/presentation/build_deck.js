/* Builds Semantic_Concept_Search_Deck.pptx from presentation/data/deck_metrics.json + outputs/ images.
   Run:  cd presentation && npm install && node build_deck.js            */
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");
const sharp = require("sharp");
// apply_theme.js ships with the pptx skill; optional: without it the deck still builds (stock Office theme colors).
let applyTheme = async () => console.log("apply_theme.js not found: set PPTX_SKILL_DIR (and NODE_PATH=./node_modules) to embed theme colors");
try { ({ applyTheme } = require(path.join(process.env.PPTX_SKILL_DIR || "", "scripts", "apply_theme.js"))); } catch (e) { /* optional */ }

const ROOT = path.resolve(__dirname, "..");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "data", "deck_metrics.json"), "utf8"));
const OUT = path.join(__dirname, "Semantic_Concept_Search_Deck.pptx");
const IMG = (...p) => path.join(ROOT, ...p);

// ------------------------------------------------------------------ theme
const THEME = {
  name: "Search Ink",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0F172A", lt1: "FFFFFF", dk2: "334155", lt2: "F1F5F9",
    accent1: "0E7C86", accent2: "2563EB", accent3: "F59E0B", accent4: "8A94A6", accent5: "E4572E", accent6: "10B981",
    hlink: "2563EB", folHlink: "8A94A6",
  },
};
const HEX = THEME.colors;
const MODEL_COL = { bm25: "8A94A6", denseB: "93B4F5", denseF: "1D4ED8", hybB: "F8CB7A", hybF: "D97706" };

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Semantic & Concept Search - end-to-end flow, models and metrics";
pres.author = "Semantic & Concept Search project";
const C = pres.SchemeColor;
const W = 13.333, H = 7.5, MX = 0.6, CW = W - 2 * MX;

// ------------------------------------------------------------------ layouts
pres.defineSlideMaster({
  title: "DARK", background: { color: HEX.dk1 },
  objects: [],
  slideNumber: { x: W - 1.1, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  objects: [
    { text: { text: "Semantic & Concept Search  |  End-to-end flow, models and metrics", options: { x: MX, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: CW, h: 0.9, fontSize: 32, bold: true, color: C.text1, valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - 1.1, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent4, align: "right" },
});

// ------------------------------------------------------------------ helpers
const f2 = (x) => Number(x).toFixed(2);
const f3 = (x) => Number(x).toFixed(3);
const pct = (x) => `${(x * 100).toFixed(1)}%`;
const shadow = () => ({ type: "outer", color: "0F172A", blur: 8, offset: 2, angle: 90, opacity: 0.12 });

function addTitle(slide, text) { slide.addText(text, { placeholder: "title" }); }

function card(slide, x, y, w, h, opts = {}) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.08, fill: { color: opts.fill || HEX.lt2 }, line: { color: opts.line || "E2E8F0", width: 0.75 },
    shadow: opts.noShadow ? undefined : shadow(), objectName: opts.name || "card",
  });
}

function stat(slide, x, y, w, h, value, label, color = HEX.accent1, valSize = 30) {
  card(slide, x, y, w, h, { name: "stat card" });
  slide.addText(value, { x: x + 0.15, y: y + 0.08, w: w - 0.3, h: h * 0.55, fontSize: valSize, bold: true, color, fontFace: "Cambria", valign: "middle", margin: 0, isTextBox: true, fit: "shrink" });
  slide.addText(label, { x: x + 0.15, y: y + h * 0.6, w: w - 0.3, h: h * 0.36, fontSize: 12, color: HEX.dk2, valign: "top", margin: 0, isTextBox: true });
}

function bullets(slide, items, x, y, w, h, size = 16, color = HEX.dk1) {
  const runs = items.map((t, i) => ({ text: t, options: { bullet: { indent: 16 }, breakLine: i < items.length - 1, paraSpaceAfter: 6 } }));
  slide.addText(runs, { x, y, w, h, fontSize: size, color, valign: "top", margin: 0, isTextBox: true });
}

function label(slide, text, x, y, w, color = HEX.accent1, size = 13) {
  slide.addText(text.toUpperCase(), { x, y, w, h: 0.3, fontSize: size, bold: true, color, charSpacing: 1, margin: 0, isTextBox: true });
}

function table(slide, rows, colW, x, y, opts = {}) {
  const fs = opts.fontSize || 12;
  const body = rows.map((r, ri) => r.map((c, ci) => {
    const cell = typeof c === "object" && c !== null && c.text !== undefined ? c : { text: String(c) };
    const o = { fontSize: fs, color: HEX.dk1, valign: "middle", border: { type: "solid", pt: 0.5, color: "E2E8F0" }, margin: [0.04, 0.08, 0.04, 0.08], ...(cell.options || {}) };
    if (ri === 0) { o.bold = true; o.color = "FFFFFF"; o.fill = { color: HEX.dk1 }; }
    else if (!o.fill && ri % 2 === 0) o.fill = { color: "F8FAFC" };
    if (ci === 0 && ri > 0 && opts.boldFirst !== false) o.bold = true;
    return { text: cell.text, options: o };
  }));
  slide.addTable(body, { x, y, w: colW.reduce((a, b) => a + b, 0), colW, rowH: opts.rowH, autoPage: false, fontFace: opts.fontFace });
}

async function fit(file, maxW, maxH) {
  const m = await sharp(file).metadata();
  const r = Math.min(maxW / m.width, maxH / m.height);
  return { w: m.width * r, h: m.height * r };
}
async function picture(slide, file, x, y, maxW, maxH, opts = {}) {
  const s = await fit(file, maxW, maxH);
  const px = opts.alignRight ? x + maxW - s.w : opts.center === false ? x : x + (maxW - s.w) / 2;
  slide.addImage({ path: file, x: px, y: y + (opts.top ? 0 : (maxH - s.h) / 2), w: s.w, h: s.h, altText: opts.alt || path.basename(file), objectName: opts.alt || path.basename(file) });
  if (opts.border) slide.addShape(pres.shapes.RECTANGLE, { x: px, y: y + (opts.top ? 0 : (maxH - s.h) / 2), w: s.w, h: s.h, fill: { color: "FFFFFF", transparency: 100 }, line: { color: "CBD5E1", width: 1 } });
  return s;
}

const marks = {};
function begin(sectionTitle) { marks[sectionTitle] = pres.slides.length + 1; pres.addSection({ title: sectionTitle }); }

function section(sectionTitle, number, headline, blurb) {
  begin(sectionTitle);
  const s = pres.addSlide({ masterName: "DARK", sectionTitle });
  s.addText(number, { x: MX, y: 1.7, w: 3, h: 1.7, fontSize: 96, bold: true, color: HEX.accent3, fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText(headline, { x: MX, y: 3.5, w: CW, h: 1.0, fontSize: 40, bold: true, color: "FFFFFF", fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText(blurb, { x: MX, y: 4.6, w: 10.5, h: 1.0, fontSize: 18, color: "CBD5E1", margin: 0, valign: "top", isTextBox: true });
  return s;
}
function content(sectionTitle, title, notes) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle });
  addTitle(s, title);
  if (notes) s.addNotes(notes);
  return s;
}

// ------------------------------------------------------------------ data shortcuts
const E = D.eval.models, B = D.eval_baseline.models;
const FL = D.flow.stages;
const GR = D.encoder_doc_grid_exact_search;
const LAT = D.latency_by_mode_ms;
const TR = D.training;
const modelRows = [
  ["BM25 Lexical", E["BM25 Lexical"], MODEL_COL.bm25],
  ["BGE dense (base)", B["BGE-large Dense"], MODEL_COL.denseB],
  ["BGE dense (fine-tuned)", E["BGE-large Dense"], MODEL_COL.denseF],
  ["Hybrid RRF (base)", B["Hybrid RRF"], MODEL_COL.hybB],
  ["Hybrid RRF (fine-tuned)", E["Hybrid RRF"], MODEL_COL.hybF],
];
const METRICS = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10"];

(async () => {
  // =============================================================== 1 TITLE
  begin("Front matter");
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Front matter" });
  s.addText("Semantic & Concept Search", { x: MX, y: 1.9, w: CW, h: 1.2, fontSize: 54, bold: true, color: "FFFFFF", fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText("Closing the retail vocabulary gap: end-to-end flow, five models compared, metrics at every stage", { x: MX, y: 3.2, w: 10.8, h: 1.1, fontSize: 24, color: "CBD5E1", margin: 0, valign: "top", isTextBox: true });
  s.addText("BGE-large  |  FAISS HNSW  |  BM25 + RRF  |  Qwen3-Coder enrichment  |  Flask API  |  Streamlit", { x: MX, y: 4.7, w: CW, h: 0.4, fontSize: 16, color: HEX.accent3, bold: true, margin: 0, isTextBox: true });
  s.addText("Measured on one NVIDIA RTX 3090  |  500 synthetic SKUs  |  60 zero-overlap benchmark queries  |  Qwen3 server offline (rule-based fallbacks)", { x: MX, y: 6.3, w: CW, h: 0.4, fontSize: 13, color: HEX.accent4, margin: 0, isTextBox: true });
  s.addNotes("Title slide. All numbers in this deck come from outputs/metrics/*.json and presentation/data/deck_metrics.json, produced by the repository's own pipeline.");

  // =============================================================== 2 TOC
  s = content("Front matter", "Table of contents");
  s.addNotes("Four main sections plus an appendix and a glossary. Slide numbers are in the right-hand column.");
  const tocSlide = s;
  const fillToc = () => {
    const total = pres.slides.length;
    const order = ["1 Summary and problem", "2 Documentation and flow", "3 Detailed flow", "4 Models compared", "5 Scenarios", "6 Lessons and next steps", "Appendix", "Glossary"];
    const rng = (k) => { const i = order.indexOf(k); const a0 = marks[k]; const b0 = i + 1 < order.length ? marks[order[i + 1]] - 1 : total; return a0 === b0 ? `${a0}` : `${a0}-${b0}`; };
    const toc = [
      ["1", "Executive summary and the problem", "Why keyword search fails and what we built", rng(order[0])],
      ["2", "High-level documentation and flow", "Architecture, artifacts, the 7-stage flow", rng(order[1])],
      ["3", "Detailed flow with stage metrics", "Stages 1-7, each with metrics and two examples", rng(order[2])],
      ["4", "Models compared across the flow", "BM25, dense, hybrid; base vs fine-tuned; all metrics", rng(order[3])],
      ["5", "Scenarios: a Streamlit story", "Six personas walk through the app screenshots", rng(order[4])],
      ["6", "Lessons, limits and next steps", "What worked, what did not, what to do next", rng(order[5])],
      ["A", "Appendix", "Stack, API, outputs, full metrics, protocol, how to run", rng(order[6])],
      ["G", "Glossary", "Abbreviations, domain terms, metric definitions", rng(order[7])],
    ];
    toc.forEach((r, i) => {
      const y = 1.5 + i * 0.66;
      tocSlide.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.04, w: 0.5, h: 0.5, fill: { color: i >= 6 ? HEX.accent4 : HEX.accent1 }, line: { color: "FFFFFF", width: 0 }, objectName: "toc number" });
      tocSlide.addText(r[0], { x: MX, y: y + 0.04, w: 0.5, h: 0.5, fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
      tocSlide.addText(r[1], { x: MX + 0.7, y, w: 5.4, h: 0.58, fontSize: 18, bold: true, color: HEX.dk1, valign: "middle", margin: 0, isTextBox: true });
      tocSlide.addText(r[2], { x: MX + 6.2, y, w: 4.9, h: 0.58, fontSize: 14, color: HEX.dk2, valign: "middle", margin: 0, isTextBox: true });
      tocSlide.addText(r[3], { x: W - MX - 1.0, y, w: 1.0, h: 0.58, fontSize: 14, bold: true, color: HEX.accent1, align: "right", valign: "middle", margin: 0, isTextBox: true });
    });
  };

  // =============================================================== 3 EXEC SUMMARY
  begin("1 Summary and problem");
  s = content("1 Summary and problem", "Executive summary",
    "Headline: a fine-tuned dense retriever finds the right product in the top 10 for 73% of zero-keyword-overlap queries, vs 40% for BM25. Gains come from two separable steps: catalog enrichment and contrastive fine-tuning. Everything runs offline with rule-based fallbacks.");
  const dF = E["BGE-large Dense"], bm = E["BM25 Lexical"];
  stat(s, MX, 1.5, 2.9, 1.5, f2(dF["Recall@10"]), `Recall@10, fine-tuned dense (BM25: ${f2(bm["Recall@10"])})`, HEX.accent2, 40);
  stat(s, MX + 3.07, 1.5, 2.9, 1.5, f2(dF["MRR@10"]), `MRR@10, fine-tuned dense (BM25: ${f2(bm["MRR@10"])})`, HEX.accent2, 40);
  stat(s, MX + 6.14, 1.5, 2.9, 1.5, "0", "shared title tokens in all 60 benchmark queries", HEX.accent1, 40);
  stat(s, MX + 9.21, 1.5, 2.92, 1.5, "12-29 ms", "end-to-end query latency (GPU encode dominates)", HEX.accent3, 34);
  label(s, "What we learned", MX, 3.3, 6);
  bullets(s, [
    "Keyword search misses most vocabulary-gap queries: BM25 finds the target in the top 10 only 40% of the time.",
    `Dense retrieval over enriched catalog text lifts Recall@10 to ${f2(B["BGE-large Dense"]["Recall@10"])}; contrastive fine-tuning lifts it to ${f2(dF["Recall@10"])}.`,
    "Fusing BM25 with dense (RRF) did not beat pure dense on this benchmark: the lexical list adds noise.",
    "Every LLM step has a rule-based fallback, so the system runs end to end with the Qwen3 server off.",
  ], MX, 3.7, 7.4, 3.1, 16);
  card(s, 8.4, 3.3, 4.33, 3.45, { name: "caveat card", fill: "FFF7ED", line: "FED7AA" });
  label(s, "Read with care", 8.6, 3.45, 4, HEX.accent5);
  bullets(s, [
    "Synthetic catalog (500 SKUs), not real retail traffic.",
    "Qwen3 was offline: all enrichment and pairs came from rules.",
    "One benchmark target per query; 60 queries is small.",
  ], 8.6, 3.85, 3.95, 2.8, 14);

  // =============================================================== 4 PROBLEM
  s = content("1 Summary and problem", "The problem: the retail vocabulary gap",
    "Shoppers describe situations; catalogs describe products. The example query shares zero tokens with the target title. BM25 ranks recovery clogs and sandals first; dense retrieval ranks trail running shoes, with the exact target at rank 3.");
  card(s, MX, 1.5, 5.6, 1.6, { name: "query card" });
  label(s, "Shopper types", MX + 0.2, 1.62, 5, HEX.accent1);
  s.addText("footwear for muddy trails", { x: MX + 0.2, y: 1.95, w: 5.2, h: 0.9, fontSize: 26, italic: true, bold: true, color: HEX.dk1, fontFace: "Cambria", margin: 0, valign: "middle", isTextBox: true });
  s.addShape(pres.shapes.RIGHT_ARROW, { x: 6.4, y: 2.0, w: 0.9, h: 0.5, fill: { color: HEX.accent3 }, line: { color: HEX.accent3, width: 0 }, objectName: "arrow" });
  s.addText("0 shared tokens", { x: 6.1, y: 2.55, w: 1.5, h: 0.5, fontSize: 12, bold: true, color: HEX.accent5, align: "center", margin: 0, isTextBox: true });
  card(s, 7.5, 1.5, 5.23, 1.6, { name: "catalog card" });
  label(s, "Catalog says", 7.7, 1.62, 4.8, HEX.accent1);
  s.addText("Salomon Speedcross 6 Trail Running Shoes", { x: 7.7, y: 1.95, w: 4.85, h: 0.9, fontSize: 22, bold: true, color: HEX.dk1, fontFace: "Cambria", margin: 0, valign: "middle", isTextBox: true });
  const colW3 = 3.9;
  const probCards = [
    ["BM25 (keywords)", "Top results", ["1. Crocs Echo Clog Clogs", "2. Teva Ora Sandals", "3. Birkenstock Plush Sandals"], "Target not in top 10: matches generic words like 'footwear'", HEX.accent5],
    ["BGE dense (concepts)", "Top results", ["1. Salomon Sense Ride 5", "2. Brooks Cascadia 17 GTX", "3. Salomon Speedcross 6  <- target"], "Right family of products; target at rank 3", HEX.accent2],
    ["Hybrid RRF", "Top results", ["1. Salomon Sense Ride 5", "2. Crocs Echo Clog Clogs", "3. Brooks Cascadia 17 GTX"], "Target at rank 5: lexical noise pushes it down", MODEL_COL.hybF],
  ];
  probCards.forEach((c, i) => {
    const x = MX + i * (colW3 + 0.215);
    card(s, x, 3.45, colW3, 3.3, { name: "result card" });
    s.addText(c[0], { x: x + 0.2, y: 3.58, w: colW3 - 0.4, h: 0.4, fontSize: 18, bold: true, color: c[4], fontFace: "Cambria", margin: 0, isTextBox: true });
    bullets(s, c[2], x + 0.2, 4.1, colW3 - 0.4, 1.5, 14);
    s.addText(c[3], { x: x + 0.2, y: 5.7, w: colW3 - 0.4, h: 0.9, fontSize: 13, italic: true, color: HEX.dk2, margin: 0, valign: "top", isTextBox: true });
  });

  // =============================================================== 5 HIGH-LEVEL FLOW
  section("2 Documentation and flow", "2", "High-level documentation and flow", "How the system is documented, how the pieces fit together, and the seven stages at a glance.");
  s = content("2 Documentation and flow", "High-level flow: seven stages, build then serve",
    "Stages 1-3 and 6 are build-time; stages 4-5 run per query; stage 7 measures everything. Fine-tuning feeds back into the index: after training the catalog is re-encoded with the new model.");
  const stages = [
    ["1", "Data", "Seeded catalog of 500 SKUs and 60 zero-overlap queries", "catalog.jsonl"],
    ["2", "Enrich", "Add shopper language to each SKU (Qwen3 or rules)", "catalog_enriched.jsonl"],
    ["3", "Index", "Encode with BGE-large on GPU; build FAISS HNSW", "catalog.index"],
    ["4", "Understand", "Expand the query; extract price, stock, waterproof filters", "parsed query"],
    ["5", "Retrieve", "BM25, dense, or hybrid RRF; apply filters; rank", "ranked SKUs"],
    ["6", "Fine-tune", "Contrastive training on synthetic pairs; rebuild index", "bge-large-finetuned"],
    ["7", "Evaluate", "Recall, MRR, NDCG, latency; plots and reports", "metrics, plots"],
  ];
  const bw = 1.6, gap = 0.155;
  stages.forEach((st, i) => {
    const x = MX + i * (bw + gap);
    const col = [HEX.accent1, HEX.accent1, HEX.accent1, HEX.accent2, HEX.accent2, HEX.accent5, HEX.accent3][i];
    card(s, x, 1.5, bw, 2.95, { name: "stage card" });
    s.addShape(pres.shapes.OVAL, { x: x + 0.12, y: 1.62, w: 0.46, h: 0.46, fill: { color: col }, line: { color: "FFFFFF", width: 0 }, objectName: "stage number" });
    s.addText(st[0], { x: x + 0.12, y: 1.62, w: 0.46, h: 0.46, fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(st[1], { x: x + 0.12, y: 2.18, w: bw - 0.24, h: 0.4, fontSize: 18, bold: true, color: HEX.dk1, fontFace: "Cambria", margin: 0, isTextBox: true });
    s.addText(st[2], { x: x + 0.12, y: 2.62, w: bw - 0.24, h: 1.25, fontSize: 13, color: HEX.dk2, margin: 0, valign: "top", isTextBox: true });
    s.addText(st[3], { x: x + 0.12, y: 3.9, w: bw - 0.24, h: 0.45, fontSize: 11, bold: true, color: col, margin: 0, valign: "middle", isTextBox: true });
  });
  const bands = [["Build time (offline): stages 1-3", 0, 3, HEX.accent1], ["Query time (online): 4-5", 3, 2, HEX.accent2], ["Train + measure: 6-7", 5, 2, HEX.accent5]];
  bands.forEach((b) => {
    const x = MX + b[1] * (bw + gap);
    const w = b[2] * bw + (b[2] - 1) * gap;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 4.65, w, h: 0.5, rectRadius: 0.06, fill: { color: b[3] }, line: { color: b[3], width: 0 }, objectName: "phase band" });
    s.addText(b[0], { x, y: 4.65, w, h: 0.5, fontSize: 13, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
  });
  label(s, "Design principles", MX, 5.4, 6);
  bullets(s, [
    "Every LLM step has a rule-based fallback; the system never blocks on the model server.",
    "Same artifacts and logs for every run: outputs/ is the single source of truth.",
  ], MX, 5.75, 6.0, 1.2, 14);
  bullets(s, [
    "Queries and documents are encoded asymmetrically (instruction prefix on queries only).",
    "A fine-tuned model is promoted only if it beats the baseline on held-out validation.",
  ], 6.9, 5.75, 5.83, 1.2, 14);

  // =============================================================== 6 ARCHITECTURE
  s = content("2 Documentation and flow", "Architecture at a glance",
    "Four layers. Data and LLM at the top feed the model layer; retrieval and training sit on top of the index; Flask and Streamlit expose everything; every layer writes into outputs/.");
  const layers = [
    ["Data and LLM", HEX.accent1, ["data_generator.py: SKUs + gap queries", "llm_enricher.py: Qwen3 client, enrichment, query parsing, pairs, rule fallbacks", "Disk cache keyed by SKU content"]],
    ["Models and index", HEX.accent2, ["embeddings.py: BGE-large, bf16/fp16, query prefix", "vector_index.py: FAISS HNSW, inner product, save/load", "Optional GPU flat index"]],
    ["Retrieval and training", HEX.accent3, ["hybrid_retriever.py: BM25, dense, RRF (k=60), filters", "trainer.py: MNRL fine-tuning, AMP, accumulation", "evaluator.py + visualizer.py"]],
    ["Interfaces and artifacts", HEX.accent5, ["api/app.py: Flask + Swagger, validation, telemetry", "ui/streamlit_app.py: 6 tabs", "outputs/: models, plots, metrics, logs, screenshots"]],
  ];
  layers.forEach((l, i) => {
    const x = MX + i * 3.06, w = 2.9;
    card(s, x, 1.5, w, 4.3, { name: "layer card" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.15, y: 1.65, w: w - 0.3, h: 0.5, rectRadius: 0.06, fill: { color: l[1] }, line: { color: l[1], width: 0 }, objectName: "layer header" });
    s.addText(l[0], { x: x + 0.15, y: 1.65, w: w - 0.3, h: 0.5, fontSize: 15, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
    bullets(s, l[2], x + 0.2, 2.35, w - 0.4, 3.35, 13);
  });
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y: 6.0, w: CW, h: 0.75, rectRadius: 0.06, fill: { color: HEX.dk1 }, line: { color: HEX.dk1, width: 0 }, objectName: "runtime strip" });
  s.addText("Runtime: PyTorch + SentenceTransformers on CUDA  |  faiss-cpu  |  rank_bm25  |  pydantic-settings (.env)  |  Flask 3 + flasgger  |  Streamlit + Plotly", { x: MX + 0.2, y: 6.0, w: CW - 0.4, h: 0.75, fontSize: 14, color: "FFFFFF", valign: "middle", margin: 0, isTextBox: true });

  // =============================================================== 7 DOCUMENTATION MAP
  s = content("2 Documentation and flow", "Where the documentation and artifacts live",
    "High-level documentation map. README is the entry point; Swagger documents the API; outputs/ is the artifact store that every stage writes to; scripts and tests make the whole flow reproducible and verifiable.");
  table(s, [
    ["Document / artifact", "Location", "What it gives you"],
    ["README.md", "repo root", "Architecture diagrams, setup, GPU notes, Qwen3 launch (vLLM / llama.cpp), API curl, flow with metrics, screenshots"],
    ["Swagger / OpenAPI", "/apidocs (running API)", "Interactive docs and try-it-out for every REST endpoint"],
    ["Artifact store", "outputs/", "models, FAISS index, plots, feature visualizations, metrics (JSON/CSV), logs, screenshots"],
    ["Flow report", "outputs/metrics/flow_report.json", "Per-stage metrics and worked examples; served at GET /api/v1/flow"],
    ["Automation", "scripts/ and Makefile", "run_end_to_end.py, verify_e2e.py, capture_screenshots.py; make install/pipeline/api/ui/train/verify/test"],
    ["Tests", "tests/", "24 pytest tests: retrieval math, filters, prefixing, index persistence, every API route"],
    ["This deck", "presentation/", "build_deck.js, collect_metrics.py, data/deck_metrics.json: rebuildable from the repo"],
  ], [2.6, 3.0, 6.53], MX, 1.5, { fontSize: 13, rowH: 0.62 });

  // =============================================================== 8 FLOW WITH METRICS
  section("3 Detailed flow", "3", "Detailed flow with metrics at every stage", "Stages 1 to 7: what happens, the stage metrics, and two worked examples each.");
  s = content("3 Detailed flow", "The end-to-end flow with metrics at each stage",
    "This is the diagram from tab 0 of the Streamlit app. Each box carries its own stage metrics. The dashed arrow shows fine-tuning feeding back into index rebuild. Pipeline wall time on the RTX 3090: about 28 s without training, about 118 s including fine-tuning.");
  await picture(s, IMG("outputs", "screenshots", "parts", "flow_overview.png"), MX, 1.4, 5.5, 5.45, { alt: "Flow overview with stage metrics", border: true });
  stat(s, 6.6, 1.5, 2.9, 1.35, "28 s", "full pipeline run, no training (observed)", HEX.accent1, 32);
  stat(s, 9.75, 1.5, 2.98, 1.35, "118 s", "pipeline incl. 3-epoch fine-tuning", HEX.accent5, 32);
  stat(s, 6.6, 3.05, 2.9, 1.35, f2(dF["Recall@10"]), "final Recall@10 (dense, fine-tuned)", HEX.accent2, 32);
  stat(s, 9.75, 3.05, 2.98, 1.35, "12.4 ms", "P50 query latency (eval run)", HEX.accent3, 32);
  label(s, "Reading the diagram", 6.6, 4.65, 6);
  bullets(s, [
    "Each box shows the headline metric of its stage; slides 9-15 detail them.",
    "The dashed loop: after fine-tuning the catalog is re-encoded and the index rebuilt.",
    "Stage 7 compares all five models (section 4).",
  ], 6.6, 5.0, 6.13, 1.85, 14);

  // ---------- stage slide helper
  async function stageSlide(num, title, what, tiles, examples, notes) {
    const sl = content("3 Detailed flow", `Stage ${num}: ${title}`, notes);
    const tw = (CW - 0.17 * (tiles.length - 1)) / tiles.length;
    tiles.forEach((t, i) => stat(sl, MX + i * (tw + 0.17), 1.45, tw, 1.3, t[0], t[1], t[2] || HEX.accent1, 28));
    label(sl, "What happens", MX, 2.95, 6);
    sl.addText(what, { x: MX, y: 3.25, w: CW, h: 0.9, fontSize: 14, color: HEX.dk1, margin: 0, valign: "top", isTextBox: true });
    label(sl, "Two examples", MX, 4.2, 6, HEX.accent2);
    examples.forEach((ex, i) => {
      const x = MX + i * 6.14, w = 5.99;
      card(sl, x, 4.55, w, 2.3, { name: "example card" });
      sl.addText(ex[0], { x: x + 0.2, y: 4.65, w: w - 0.4, h: 0.4, fontSize: 14, bold: true, color: HEX.accent1, margin: 0, valign: "middle", isTextBox: true });
      sl.addText(ex[1], { x: x + 0.2, y: 5.08, w: w - 0.4, h: 1.7, fontSize: 13, color: HEX.dk1, margin: 0, valign: "top", isTextBox: true });
    });
    return sl;
  }
  const trunc = (t, n) => (t.length > n ? t.slice(0, n - 1).trimEnd() + "..." : t);

  // =============================================================== 9 STAGE 1
  const m1 = FL["1_data"].metrics, e1 = FL["1_data"].examples;
  await stageSlide(1, "Data generation", "A seeded generator builds 500 SKUs over 6 categories plus 60 benchmark queries (and 25 held-out validation queries). Each query is checked at generation time: no token may appear in its target title.",
    [[String(m1.products), "products in 6 categories"], [`${m1.eval_queries} / ${m1.val_queries}`, "benchmark / validation queries"], [String(m1.max_title_overlap_tokens), "max shared tokens with target title", HEX.accent2], [`${m1.in_stock_pct}%`, `in stock (${m1.waterproof_pct}% waterproof)`, HEX.accent3]],
    e1.map((e) => [`"${e.query}"`, `Target: ${e.target_title} (${e.target_sku})\nShared title tokens: ${e.overlap_tokens}\n${trunc(e.raw_description, 150)}`]),
    "Stage 1 creates the catalog and the zero-overlap benchmark. The benchmark targets are always in stock. Validation queries are separate from benchmark queries and are used only to gate fine-tuning.");

  // =============================================================== 10 STAGE 2
  const m2 = FL["2_enrichment"].metrics, e2 = FL["2_enrichment"].examples;
  await stageSlide(2, "Catalog enrichment", "Each SKU gets use cases, terrain contexts and buyer synonyms appended to its text, so shopper words appear in the document. With Qwen3 online the LLM writes them; today the rule-based fallback did (all 500 SKUs).",
    [[`${m2.mean_cosine_before.toFixed(3)} -> ${m2.mean_cosine_after.toFixed(3)}`, "mean query-to-target cosine", HEX.accent2], [`${m2.queries_improved_pct}%`, "of queries score higher after enrichment"], [String(m2.avg_buyer_synonyms), "buyer synonyms added per SKU"], [`${m2.records}`, "records enriched (source: rules)", HEX.accent3]],
    e2.map((e) => [`${e.title}`, `Query: "${e.query}"\nCosine to query: ${e.cosine_before.toFixed(3)} -> ${e.cosine_after.toFixed(3)}\nSynonyms added: ${e.buyer_synonyms.slice(0, 7).join(", ")}`]),
    "Enrichment raises the similarity between the shopper query and the correct document. It is measured here with the fine-tuned encoder. Raw-vs-enriched Recall@10 is on the attribution slide in section 4.");

  // =============================================================== 11 STAGE 3
  const m3 = FL["3_index"].metrics, e3 = FL["3_index"].examples;
  await stageSlide(3, "Encoding and HNSW indexing", "BGE-large encodes every document (no prefix) on the GPU in bf16 and L2-normalizes it; FAISS builds an HNSW graph over inner product (= cosine for unit vectors). Index, embeddings and metadata are saved to outputs/models/faiss_hnsw/.",
    [[`${m3.ntotal} x ${m3.dim}`, "vectors x dimensions"], [`${m3.encode_seconds} s`, "GPU encode, whole catalog (bf16)", HEX.accent2], [`${m3.build_seconds} s`, `HNSW build (M=${m3.M}, efC=${m3.efConstruction})`], [f2(m3["self_recall@1"]), "self-recall@1 on 100 sampled SKUs", HEX.accent3]],
    e3.map((e) => [e.title, `L2 norm: ${e.l2_norm} (unit length, bf16 rounding)\nFirst dims: ${e.embedding_head.join(", ")}\nIndex file: ${m3.index_file_mb} MB for all 500 vectors`]),
    "Self-recall@1 of 1.00 confirms the graph returns each vector as its own nearest neighbour, i.e. the index is built correctly. At 500 vectors HNSW search is sub-millisecond; the encoder dominates query time.");

  // =============================================================== 12 STAGE 4
  const m4 = FL["4_parse"].metrics, e4 = FL["4_parse"].examples;
  await stageSlide(4, "Query understanding", "Qwen3 (when online) expands the query and extracts hard filters; otherwise a rule parser does it. Filters: waterproof, max price, in-stock only. The health probe has a short timeout (2 s configured, about 4 s observed when the server is down) and is cached for 30 s, so an offline server costs one slow probe, not one per request.",
    [["Rules", "parser used (Qwen3 offline)", HEX.accent5], [`${m4.mean_parse_ms} ms`, "mean parse time"], ["3", "filter types extracted", HEX.accent2], ["30 s", "LLM health-probe cache (short timeout)", HEX.accent3]],
    e4.map((e) => [`"${e.query}"`, `Expanded: ${trunc(e.expanded_query, 70)}\nFilters: waterproof=${e.filters.waterproof}, max_price=${e.filters.max_price}, in_stock_only=${e.filters.in_stock_only}\nSource: ${e.source}, ${e.parse_ms} ms`]),
    "Query understanding is optional per request (use_llm_parser). The rule fallback recognises price phrases, waterproof words and in-stock phrases, and adds a few concept expansions.");

  // =============================================================== 13 STAGE 5 (custom)
  const m5 = FL["5_retrieval"].metrics, e5 = FL["5_retrieval"].examples;
  s = content("3 Detailed flow", "Stage 5: Retrieval with BM25, dense and hybrid",
    "Per-query flow. Dense encodes the query with the instruction prefix, searches HNSW and returns cosine scores. BM25 scores the raw fields. Hybrid fuses both rankings with RRF (k=60). In example 1 only the dense model finds the target at rank 3; in example 2 all three miss.");
  [[`${m5.latency_ms.total_ms.toFixed(1)} ms`, "P50 total latency"], [`${m5.p95_total_ms.toFixed(1)} ms`, "P95 total latency", HEX.accent2], [`${m5.latency_ms.encode_ms.toFixed(1)} ms`, "GPU encode (P50)"], [`${m5.latency_ms.ann_ms.toFixed(2)} ms`, "HNSW search (P50)", HEX.accent3]].forEach((t, i) =>
    stat(s, MX + i * 3.06, 1.45, 2.9, 1.2, t[0], t[1], t[2] || HEX.accent1, 28));
  const strips = ["flow_example_1.png", "flow_example_2.png"];
  for (let i = 0; i < 2; i++) {
    const ex = e5[i];
    const r = (m) => (ex.modes[m].target_rank ? `rank ${ex.modes[m].target_rank}` : "miss");
    s.addText(`Example ${i + 1}: "${ex.query}"   ->   BM25 ${r("lexical")}  |  dense ${r("dense")}  |  hybrid ${r("hybrid")}`, { x: MX, y: 2.9 + i * 2.0, w: CW, h: 0.35, fontSize: 14, bold: true, color: HEX.dk1, margin: 0, isTextBox: true });
    await picture(s, IMG("outputs", "screenshots", "parts", strips[i]), MX, 3.3 + i * 2.0, CW, 1.55, { alt: `Retrieval flow example ${i + 1}`, border: true });
  }

  // =============================================================== 14 STAGE 6 (custom)
  const m6 = FL["6_training"].metrics, e6 = FL["6_training"].examples;
  s = content("3 Detailed flow", "Stage 6: Contrastive fine-tuning",
    "MultipleNegativesRankingLoss (InfoNCE) with in-batch negatives: each query must score its own document above every other document in the batch. Batches never contain the same SKU twice. Benchmark and validation target SKUs are excluded from training, so gains are generalisation. The checkpoint is promoted only if validation MRR beats the baseline.");
  [[String(m6.pairs), "synthetic training pairs"], [`${m6.baseline_val_mrr.toFixed(3)} -> ${m6.final_val_mrr.toFixed(3)}`, "validation MRR@10", HEX.accent2], [`${m6.optimizer_steps} steps`, `${m6.epochs} epochs, ${m6.seconds} s on GPU`], [String(m6.accepted), "promoted (beats baseline)", HEX.accent3]].forEach((t, i) =>
    stat(s, MX + i * 3.06, 1.45, 2.9, 1.2, t[0], t[1], t[2] || HEX.accent1, 26));
  await picture(s, IMG("outputs", "plots", "contrastive_training_loss.png"), MX, 2.85, 7.2, 3.95, { alt: "Training loss and validation MRR", border: true });
  label(s, "Two training pairs (rule-generated)", 8.1, 2.85, 4.6, HEX.accent2);
  e6.forEach((e, i) => {
    card(s, 8.1, 3.2 + i * 1.25, 4.63, 1.1, { name: "pair card" });
    s.addText(`"${trunc(e.query, 70)}"`, { x: 8.25, y: 3.25 + i * 1.25, w: 4.33, h: 0.6, fontSize: 12, italic: true, color: HEX.dk1, margin: 0, valign: "middle", isTextBox: true });
    s.addText(`-> ${e.title}`, { x: 8.25, y: 3.85 + i * 1.25, w: 4.33, h: 0.4, fontSize: 12, bold: true, color: HEX.accent1, margin: 0, valign: "middle", isTextBox: true });
  });
  s.addText("Held-out SKUs: benchmark and validation targets are never trained on.", { x: 8.1, y: 5.8, w: 4.63, h: 0.9, fontSize: 13, color: HEX.dk2, margin: 0, valign: "top", isTextBox: true });

  // =============================================================== 15 STAGE 7
  s = content("3 Detailed flow", "Stage 7: Evaluation protocol and headline results",
    "Protocol: 60 queries, one correct SKU each. Recall@K is whether it is in the top K; MRR@10 and NDCG@10 reward earlier ranks. Results use approximate HNSW search for dense and hybrid.");
  label(s, "Protocol", MX, 1.5, 5);
  bullets(s, [
    "60 vocabulary-gap queries, each with one target SKU and zero shared title tokens.",
    "Models compared on identical queries: BM25, dense, hybrid; base and fine-tuned encoder.",
    "Metrics: Recall@1/5/10, MRR@10, NDCG@10, zero-hit rate (target missing from top 10).",
    "Fine-tuning never saw benchmark or validation targets.",
    "Latency measured per query after a warm-up call.",
  ], MX, 1.85, 5.9, 4.9, 15);
  [[f2(dF["Recall@10"]), "Recall@10 dense, fine-tuned", HEX.accent2], [f2(bm["Recall@10"]), "Recall@10 BM25", HEX.accent4], [f2(E["Hybrid RRF"]["Recall@10"]), "Recall@10 hybrid, fine-tuned", MODEL_COL.hybF], [f2(dF["MRR@10"]), "MRR@10 dense, fine-tuned", HEX.accent2]].forEach((t, i) =>
    stat(s, 6.9 + (i % 2) * 3.0, 1.5 + Math.floor(i / 2) * 1.65, 2.85, 1.5, t[0], t[1], t[2], 36));
  card(s, 6.9, 4.9, 5.85, 1.85, { name: "insight card", fill: "EFF6FF", line: "BFDBFE" });
  s.addText(`Fine-tuned dense reaches ${pct(dF["Recall@10"])} Recall@10 vs ${pct(bm["Recall@10"])} for BM25: ${((dF["Recall@10"] / bm["Recall@10"] - 1) * 100).toFixed(0)}% more targets found. Section 4 breaks this down by model, stage and category.`, { x: 7.1, y: 5.0, w: 5.45, h: 1.65, fontSize: 15, color: HEX.dk1, margin: 0, valign: "middle", isTextBox: true });

  // =============================================================== SECTION 4: MODELS
  section("4 Models compared", "4", "Models compared across the flow", "Five contenders, one benchmark: how each model behaves at every stage, and where the gains come from.");

  // =============================================================== 17 CONTENDERS
  s = content("4 Models compared", "The five models",
    "BM25 is the lexical baseline. Dense uses the BGE-large bi-encoder over enriched documents with a FAISS HNSW index. Hybrid fuses the two ranked lists with RRF. Base means the pretrained BGE-large; fine-tuned means after contrastive training on synthetic pairs.");
  table(s, [
    ["Model", "How it ranks", "Enrichment", "Fine-tuned", "Strength", "Weakness"],
    [{ text: "BM25 Lexical", options: { fill: { color: "E5E7EB" } } }, "Okapi BM25 over raw fields (title, brand, category, terrain, description, specs)", "No", "No", "Fast (<1 ms), exact keyword hits, no GPU", "Blind to synonyms; 40% Recall@10"],
    [{ text: "Dense (base)", options: { fill: { color: "DBE7FD" } } }, "BGE-large embeddings + HNSW, cosine on enriched text", "Yes", "No", "Understands concepts without training", "Generic: confuses sibling products"],
    [{ text: "Dense (fine-tuned)", options: { fill: { color: "BFD3FA" } } }, "Same, after MNRL contrastive training on 2,490 pairs", "Yes", "Yes", "Best on every metric", "Needs training data; GPU for queries"],
    [{ text: "Hybrid (base)", options: { fill: { color: "FDEBC8" } } }, "RRF (k=60) of BM25 list and dense list", "Yes (dense side)", "No", "Rescues exact-keyword cases", "Lexical noise on gap queries"],
    [{ text: "Hybrid (fine-tuned)", options: { fill: { color: "FAD9A0" } } }, "RRF of BM25 and fine-tuned dense", "Yes (dense side)", "Yes", "Better than hybrid base", "Still below pure dense here"],
  ], [1.75, 3.2, 1.25, 1.05, 2.45, 2.43], MX, 1.5, { fontSize: 13, rowH: 0.88 });

  // =============================================================== 18 MODEL x STAGE MATRIX
  s = content("4 Models compared", "Model by stage: what each model does and measures",
    "Read across a row to compare models at the same stage; read down a column to follow one model through the flow. Latencies are means over the 60 benchmark queries, warm GPU. Recall@10 for dense and hybrid is shown base -> fine-tuned.");
  table(s, [
    ["Stage", "BM25 Lexical", "Dense (BGE + HNSW)", "Hybrid RRF"],
    ["1 Data", "Same 500 SKUs, same 60 queries", "Same", "Same"],
    ["2 Enrichment", "Not used (raw fields only)", `Uses enriched text; Recall@10 ${f2(GR["base/raw"]["Recall@10"])} -> ${f2(GR["base/enriched"]["Recall@10"])} (base)`, "Dense side benefits; BM25 side does not"],
    ["3 Index", "In-memory BM25 statistics, no GPU", `HNSW ${m3.ntotal}x${m3.dim}, ${m3.index_file_mb} MB, build ${m3.build_seconds} s`, "Both structures"],
    ["4 Query parsing", "Receives expanded query + filters", "Receives expanded query + filters", "Same parsed query for both lists"],
    ["5 Retrieval", `Mean ${LAT.lexical.mean.toFixed(1)} ms, P95 ${LAT.lexical.p95.toFixed(1)} ms`, `Mean ${LAT.dense.mean.toFixed(1)} ms, P95 ${LAT.dense.p95.toFixed(1)} ms`, `Mean ${LAT.hybrid.mean.toFixed(1)} ms, P95 ${LAT.hybrid.p95.toFixed(1)} ms`],
    ["6 Fine-tuning", "Not applicable", `Val MRR ${m6.baseline_val_mrr.toFixed(3)} -> ${m6.final_val_mrr.toFixed(3)}`, "Inherits via dense list"],
    ["7 Recall@10", f2(bm["Recall@10"]), `${f2(B["BGE-large Dense"]["Recall@10"])} -> ${f2(dF["Recall@10"])}`, `${f2(B["Hybrid RRF"]["Recall@10"])} -> ${f2(E["Hybrid RRF"]["Recall@10"])}`],
  ], [1.8, 3.2, 4.0, 3.13], MX, 1.5, { fontSize: 13, rowH: 0.62 });

  // =============================================================== 19 OVERALL CHART
  s = content("4 Models compared", "Overall metrics: all five models",
    "Fine-tuned dense is best on every metric. Fine-tuning lifts dense Recall@1 from 0.25 to 0.45. Hybrid sits between BM25 and dense, and fine-tuning also helps it. Chart values are from outputs/metrics/eval_metrics.json and eval_metrics_baseline.json.");
  s.addChart(pres.charts.BAR, modelRows.map((r) => ({ name: r[0], labels: METRICS, values: METRICS.map((m) => Number(r[1][m].toFixed(3))) })), {
    x: MX, y: 1.4, w: CW, h: 5.45, barDir: "col", barGrouping: "clustered", chartColors: modelRows.map((r) => r[2]),
    showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelFormatCode: "0.00", dataLabelColor: HEX.dk2, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.dk2, valAxisLabelFontFace: "+mn-lt",
    valAxisMaxVal: 0.9, valAxisMinVal: 0, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
    showTitle: true, title: "60 zero-overlap queries (higher is better)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt", barGapWidthPct: 60,
  });

  // =============================================================== 20 OVERALL TABLE
  s = content("4 Models compared", "Overall metrics table and deltas",
    "Best value per column is highlighted. Deltas show what fine-tuning adds to dense and hybrid, and how far dense moves ahead of BM25. Zero-hit rate is the share of queries whose target is not in the top 10.");
  const cols = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10", "Zero-Hit Rate"];
  const best = {};
  cols.forEach((c) => { best[c] = (c === "Zero-Hit Rate" ? Math.min : Math.max)(...modelRows.map((r) => r[1][c])); });
  const rows = [["Model", ...cols]];
  modelRows.forEach((r) => rows.push([{ text: r[0], options: { fill: { color: { [MODEL_COL.bm25]: "E5E7EB", [MODEL_COL.denseB]: "DBE7FD", [MODEL_COL.denseF]: "BFD3FA", [MODEL_COL.hybB]: "FDEBC8", [MODEL_COL.hybF]: "FAD9A0" }[r[2]] } } },
    ...cols.map((c) => ({ text: f3(r[1][c]), options: { align: "center", bold: r[1][c] === best[c], fill: r[1][c] === best[c] ? { color: "D1FAE5" } : undefined } }))]));
  const delta = (a, b, c) => { const d = a[c] - b[c]; return `${d >= 0 ? "+" : ""}${d.toFixed(3)}`; };
  rows.push([{ text: "Dense: fine-tuned vs base", options: { italic: true } }, ...cols.map((c) => ({ text: delta(E["BGE-large Dense"], B["BGE-large Dense"], c), options: { align: "center", italic: true } }))]);
  rows.push([{ text: "Hybrid: fine-tuned vs base", options: { italic: true } }, ...cols.map((c) => ({ text: delta(E["Hybrid RRF"], B["Hybrid RRF"], c), options: { align: "center", italic: true } }))]);
  rows.push([{ text: "Dense (ft) vs BM25", options: { italic: true } }, ...cols.map((c) => ({ text: delta(E["BGE-large Dense"], E["BM25 Lexical"], c), options: { align: "center", italic: true } }))]);
  table(s, rows, [3.1, 1.5, 1.5, 1.5, 1.5, 1.5, 1.53], MX, 1.5, { fontSize: 14, rowH: 0.5 });
  s.addText("Zero-hit rate: lower is better. Dense and hybrid use approximate HNSW search (efSearch=64).", { x: MX, y: 6.45, w: CW, h: 0.35, fontSize: 12, color: HEX.dk2, margin: 0, isTextBox: true });

  // =============================================================== 21 ATTRIBUTION
  s = content("4 Models compared", "Where the gains come from: enrichment vs fine-tuning",
    "A 2x2 ablation using exact (brute-force) cosine search so the index is not a factor: base or fine-tuned encoder, over raw or enriched documents. Enrichment adds about 3 to 7 points of Recall@10; fine-tuning adds about 12 to 15; together 55 -> 73. Exact search gives 0.583 for base+enriched where HNSW gave 0.567, one query of difference.");
  const gk = ["base/raw", "base/enriched", "finetuned/raw", "finetuned/enriched"];
  const gchart = (metric, x, ttl) => s.addChart(pres.charts.BAR, [
    { name: "Raw documents", labels: ["Base encoder", "Fine-tuned encoder"], values: [GR["base/raw"][metric], GR["finetuned/raw"][metric]].map((v) => Number(v.toFixed(3))) },
    { name: "Enriched documents", labels: ["Base encoder", "Fine-tuned encoder"], values: [GR["base/enriched"][metric], GR["finetuned/enriched"][metric]].map((v) => Number(v.toFixed(3))) },
  ], {
    x, y: 1.4, w: 6.0, h: 3.9, barDir: "col", barGrouping: "clustered", chartColors: ["B8C2D1", HEX.accent2], showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 12, dataLabelFormatCode: "0.000", dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.dk2, valAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 0.9, valAxisMajorUnit: 0.3, valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
    showTitle: true, title: ttl, titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt", barGapWidthPct: 70,
  });
  gchart("Recall@10", MX, "Recall@10 (exact search)");
  gchart("MRR@10", MX + 6.13, "MRR@10 (exact search)");
  const enrDelta = [GR["base/enriched"]["Recall@10"] - GR["base/raw"]["Recall@10"], GR["finetuned/enriched"]["Recall@10"] - GR["finetuned/raw"]["Recall@10"]];
  const ftDelta = [GR["finetuned/raw"]["Recall@10"] - GR["base/raw"]["Recall@10"], GR["finetuned/enriched"]["Recall@10"] - GR["base/enriched"]["Recall@10"]];
  stat(s, MX, 5.5, 3.9, 1.3, `+${enrDelta[0].toFixed(3)} to +${enrDelta[1].toFixed(3)}`, "Recall@10 from enrichment", HEX.accent1, 26);
  stat(s, MX + 4.12, 5.5, 3.9, 1.3, `+${ftDelta[0].toFixed(3)} to +${ftDelta[1].toFixed(3)}`, "Recall@10 from fine-tuning", HEX.accent5, 26);
  stat(s, MX + 8.24, 5.5, 3.89, 1.3, `${f2(GR["base/raw"]["Recall@10"])} -> ${f2(GR["finetuned/enriched"]["Recall@10"])}`, "both together (raw+base -> enriched+ft)", HEX.accent2, 26);

  // =============================================================== 22 PER-CATEGORY
  const cats = Object.keys(D.eval.per_category["BM25 Lexical"]);
  s = content("4 Models compared", "Recall@10 by product category",
    "BM25 is competitive on Road Running and Camping Gear where titles and descriptions contain distinctive nouns; it fails on Trail Running and Recovery Footwear where shoppers describe terrain or situation. Fine-tuned dense is at or above BM25 in every category except where noted. 10 queries per category.");
  const catSeries = [
    { name: "BM25 Lexical", vals: D.eval.per_category["BM25 Lexical"], color: MODEL_COL.bm25 },
    { name: "Dense (base)", vals: D.eval_baseline.per_category["BGE-large Dense"], color: MODEL_COL.denseB },
    { name: "Dense (fine-tuned)", vals: D.eval.per_category["BGE-large Dense"], color: MODEL_COL.denseF },
  ];
  s.addChart(pres.charts.BAR, catSeries.map((c) => ({ name: c.name, labels: cats, values: cats.map((k) => Number(c.vals[k]["Recall@10"].toFixed(3))) })), {
    x: MX, y: 1.4, w: 8.2, h: 5.45, barDir: "col", barGrouping: "clustered", chartColors: catSeries.map((c) => c.color), showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 9, dataLabelFormatCode: "0.00", dataLabelColor: HEX.dk2, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 11, catAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.dk2, valAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
    showTitle: true, title: "Recall@10 per category (10 queries each)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt", barGapWidthPct: 50,
  });
  const gains = cats.map((k) => [k, D.eval.per_category["BGE-large Dense"][k]["Recall@10"] - D.eval.per_category["BM25 Lexical"][k]["Recall@10"]]).sort((a, b) => b[1] - a[1]);
  label(s, "Reading the chart", 9.0, 1.5, 3.7);
  bullets(s, [
    `Biggest gain over BM25: ${gains[0][0]} (+${gains[0][1].toFixed(2)}), then ${gains[1][0]} (+${gains[1][1].toFixed(2)}).`,
    `Smallest: ${gains[gains.length - 1][0]} (${gains[gains.length - 1][1] >= 0 ? "+" : ""}${gains[gains.length - 1][1].toFixed(2)}): keyword hits already work there.`,
    "Fine-tuning helps most where base dense confused sibling products.",
    "Only 10 queries per category: one query moves a bar by 0.10.",
  ], 9.0, 1.85, 3.73, 4.9, 14);

  // =============================================================== 23 LATENCY
  s = content("4 Models compared", "Flow-level metrics: query latency by model and stage",
    "Latency by model comes from a dedicated run (60 queries, warm GPU). The stage breakdown comes from the evaluation run. The two runs measured 12 ms and 29 ms for dense total latency: run-to-run variation on a shared GPU. In both, GPU encoding of the query is more than 95% of the time and HNSW search is a fraction of a millisecond.");
  s.addChart(pres.charts.BAR, [
    { name: "Mean", labels: ["BM25", "Dense", "Hybrid RRF"], values: [LAT.lexical.mean, LAT.dense.mean, LAT.hybrid.mean].map((v) => Number(v.toFixed(2))) },
    { name: "P95", labels: ["BM25", "Dense", "Hybrid RRF"], values: [LAT.lexical.p95, LAT.dense.p95, LAT.hybrid.p95].map((v) => Number(v.toFixed(2))) },
  ], {
    x: MX, y: 1.4, w: 6.0, h: 4.3, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent2, HEX.accent3], showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk2,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 11, dataLabelFormatCode: "0.0", dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.dk2, valAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
    showTitle: true, title: "Total query latency, ms (60 queries)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt", barGapWidthPct: 60,
  });
  const LS = D.eval.latency_summary;
  table(s, [
    ["Stage (evaluation run)", "P50 ms", "P95 ms"],
    ["Query parse (rules)", LS.parse_ms.p50.toFixed(3), LS.parse_ms.p95.toFixed(3)],
    ["GPU BGE encode", LS.encode_ms.p50.toFixed(1), LS.encode_ms.p95.toFixed(1)],
    ["FAISS HNSW search", LS.ann_ms.p50.toFixed(3), LS.ann_ms.p95.toFixed(3)],
    ["Total", LS.total_ms.p50.toFixed(1), LS.total_ms.p95.toFixed(1)],
  ], [3.0, 1.5, 1.5], 6.9, 1.6, { fontSize: 14, rowH: 0.5 });
  bullets(s, [
    "BM25 is about 30x faster than dense, but needs no GPU and cannot cross the vocabulary gap.",
    "Hybrid costs one extra BM25 pass over dense (about 1 ms).",
    "Encoding dominates: batching queries or caching embeddings is the lever, not ANN tuning.",
  ], 6.9, 4.4, 5.83, 2.4, 14);
  bullets(s, ["Latency varied between runs (12 to 29 ms dense): treat as order-of-magnitude on a shared GPU."], MX, 5.95, 6.0, 0.8, 12, HEX.dk2);

  // =============================================================== 24 EFSEARCH
  s = content("4 Models compared", "HNSW tuning: efSearch vs recall and latency",
    "efSearch is the HNSW search breadth. At 500 vectors the graph is tiny: recall saturates at efSearch 64 and ANN time stays below 0.15 ms. At millions of vectors the trade-off becomes meaningful. Default efSearch=64.");
  const SW = D.eval.ef_sweep;
  s.addChart(pres.charts.LINE, [{ name: "Recall@10", labels: SW.map((r) => String(r.efSearch)), values: SW.map((r) => Number(r["recall@10"].toFixed(3))) }], {
    x: MX, y: 1.4, w: 6.6, h: 4.6, chartColors: [HEX.accent2], lineSize: 3, lineDataSymbolSize: 9, showLegend: false,
    showValue: true, dataLabelPosition: "t", dataLabelFontSize: 12, dataLabelFormatCode: "0.000", dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
    catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk2, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontSize: 11, valAxisLabelColor: HEX.dk2, valAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 0.7, valAxisMaxVal: 0.75, valAxisMajorUnit: 0.01, valGridLine: { color: "E2E8F0", size: 0.5 }, catGridLine: { style: "none" },
    showCatAxisTitle: true, catAxisTitle: "efSearch", catAxisTitleFontSize: 12, catAxisTitleColor: HEX.dk2, catAxisTitleFontFace: "+mn-lt",
    showTitle: true, title: "Recall@10 vs efSearch (dense, fine-tuned)", titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  });
  table(s, [["efSearch", "Recall@10", "Mean ANN ms", "P95 ANN ms"], ...SW.map((r) => [String(r.efSearch), f3(r["recall@10"]), r.mean_ann_ms.toFixed(3), r.p95_ann_ms.toFixed(3)])],
    [1.3, 1.5, 1.7, 1.6], 7.4, 1.6, { fontSize: 14, rowH: 0.5 });
  bullets(s, ["Recall moves by one query (0.017) across the whole sweep.", "Even efSearch=256 costs only fractions of a millisecond at this scale."], 7.4, 5.1, 5.3, 1.6, 14);

  // =============================================================== 25 SCOREBOARD
  s = content("4 Models compared", "Stage-level scoreboard",
    "One line per stage: the metric that best summarises it, its value, and what it tells us. Together they show where quality is added (stages 2 and 6), where speed is spent (stage 5), and what is verified (stages 1, 3, 7).");
  table(s, [
    ["Stage", "Key metric", "Value", "What it tells us"],
    ["1 Data", "Max shared title tokens", String(m1.max_title_overlap_tokens), "Benchmark is a true vocabulary-gap test"],
    ["2 Enrichment", "Mean query-target cosine", `${m2.mean_cosine_before.toFixed(3)} -> ${m2.mean_cosine_after.toFixed(3)}`, `Shopper language helps ${m2.queries_improved_pct}% of queries`],
    ["3 Index", "Self-recall@1", f2(m3["self_recall@1"]), "HNSW graph built correctly"],
    ["4 Query parsing", "Mean parse time (rules)", `${m4.mean_parse_ms} ms`, "Negligible overhead; LLM optional"],
    ["5 Retrieval", "P50 total latency", `${m5.latency_ms.total_ms.toFixed(1)} ms`, "Encoder-bound; interactive speed"],
    ["6 Fine-tuning", "Validation MRR@10", `${m6.baseline_val_mrr.toFixed(3)} -> ${m6.final_val_mrr.toFixed(3)}`, "Real gain on held-out queries; checkpoint promoted"],
    ["7 Evaluation", "Dense Recall@10 (ft vs BM25)", `${f2(dF["Recall@10"])} vs ${f2(bm["Recall@10"])}`, "Semantic retrieval closes the gap"],
  ], [2.0, 3.0, 2.2, 4.93], MX, 1.5, { fontSize: 14, rowH: 0.6 });

  // =============================================================== 26 DECISION GUIDE
  s = content("4 Models compared", "Which model when?",
    "A practical guide. On this benchmark fine-tuned dense is the clear winner. Hybrid is worth reconsidering on a real catalog where exact part numbers and brand names matter; here the benchmark is deliberately keyword-free, which penalises the lexical side.");
  const guide = [
    ["Fine-tuned dense", MODEL_COL.denseF, "Default for natural-language and situational queries.", "Recall@10 0.73, MRR 0.52. Needs the GPU encoder at query time (about 12 to 29 ms)."],
    ["Hybrid RRF", MODEL_COL.hybF, "Mixed traffic with model numbers, SKUs and brand names.", "Costs about 1 ms more than dense; below dense on this keyword-free benchmark."],
    ["BM25", MODEL_COL.bm25, "Exact or near-exact lookups; CPU-only or ultra-low-latency paths.", "Under 1 ms, no GPU, Recall@10 0.40 on gap queries."],
    ["Base dense", MODEL_COL.denseB, "Day-one baseline before any training data exists.", "Recall@10 0.57 with zero training; fine-tuning adds +0.17."],
  ];
  guide.forEach((g, i) => {
    const x = MX + (i % 2) * 6.14, y = 1.5 + Math.floor(i / 2) * 2.7, w = 5.99;
    card(s, x, y, w, 2.5, { name: "guide card" });
    s.addShape(pres.shapes.RECTANGLE, { x: x + 0.2, y: y + 0.22, w: 0.32, h: 0.32, fill: { color: g[1] }, line: { color: g[1], width: 0 }, objectName: "model swatch" });
    s.addText(g[0], { x: x + 0.65, y: y + 0.15, w: w - 0.85, h: 0.45, fontSize: 20, bold: true, color: HEX.dk1, fontFace: "Cambria", margin: 0, valign: "middle", isTextBox: true });
    s.addText("Use when: " + g[2], { x: x + 0.2, y: y + 0.8, w: w - 0.4, h: 0.7, fontSize: 14, color: HEX.dk1, margin: 0, valign: "top", isTextBox: true });
    s.addText(g[3], { x: x + 0.2, y: y + 1.55, w: w - 0.4, h: 0.85, fontSize: 13, color: HEX.dk2, margin: 0, valign: "top", isTextBox: true });
  });

  // =============================================================== SECTION 5: SCENARIOS
  section("5 Scenarios", "5", "Scenarios: the app as a story", "Six people, six tabs. Each slide pairs a real screenshot of the running app with what the persona did and what the numbers said.");

  // ---------- scenario helper
  async function scenario(num, persona, title, shot, steps, saw, sowhat, maxW = 5.9, notes) {
    const sl = content("5 Scenarios", `Scenario ${num}: ${title}`, notes);
    await picture(sl, shot, MX, 1.4, maxW, 5.45, { alt: `Screenshot: ${title}`, border: true, center: false });
    const x = MX + maxW + 0.35, w = W - MX - x;
    label(sl, persona, x, 1.45, w, HEX.accent2);
    label(sl, "What they do", x, 1.9, w);
    bullets(sl, steps, x, 2.25, w, 1.75, 14);
    label(sl, "What they see", x, 4.05, w);
    sl.addText(saw, { x, y: 4.4, w, h: 1.3, fontSize: 14, color: HEX.dk1, margin: 0, valign: "top", isTextBox: true });
    card(sl, x, 5.75, w, 1.1, { name: "so what card", fill: "EFF6FF", line: "BFDBFE" });
    sl.addText(sowhat, { x: x + 0.15, y: 5.8, w: w - 0.3, h: 1.0, fontSize: 13, bold: true, color: HEX.dk1, margin: 0, valign: "middle", isTextBox: true });
    return sl;
  }
  s = content("5 Scenarios", "Meet the app: six tabs, six jobs",
    "The Streamlit app talks to the Flask API and falls back to an in-process pipeline if the API is down. Tab 0 is the end-to-end flow; the others are the original five tabs.");
  const tabsInfo = [
    ["0", "End-to-End Flow", "Every stage with metrics and examples", "ML lead"],
    ["1", "Search Explorer", "Live search with modes, filters, latency bar", "Shopper"],
    ["2", "Model Comparison", "BM25 vs dense vs hybrid, side by side", "Relevance analyst"],
    ["3", "Enrichment and Fine-Tuning", "Enrich a SKU, inspect pairs, train", "Merchandiser"],
    ["4", "Evaluation and Visuals", "Metrics, plots, embedding map", "Data scientist"],
    ["5", "Telemetry and API", "GPU, index, Qwen3 health, logs, playground", "On-call engineer"],
  ];
  tabsInfo.forEach((t, i) => {
    const x = MX + (i % 3) * 4.1, y = 1.5 + Math.floor(i / 3) * 2.65, w = 3.93;
    card(s, x, y, w, 2.45, { name: "tab card" });
    s.addShape(pres.shapes.OVAL, { x: x + 0.2, y: y + 0.2, w: 0.55, h: 0.55, fill: { color: HEX.accent1 }, line: { color: "FFFFFF", width: 0 }, objectName: "tab number" });
    s.addText(t[0], { x: x + 0.2, y: y + 0.2, w: 0.55, h: 0.55, fontSize: 18, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
    s.addText(t[1], { x: x + 0.9, y: y + 0.15, w: w - 1.05, h: 0.65, fontSize: 17, bold: true, color: HEX.dk1, fontFace: "Cambria", margin: 0, valign: "middle", isTextBox: true });
    s.addText(t[2], { x: x + 0.2, y: y + 0.95, w: w - 0.4, h: 0.85, fontSize: 14, color: HEX.dk2, margin: 0, valign: "top", isTextBox: true });
    s.addText("Persona: " + t[3], { x: x + 0.2, y: y + 1.85, w: w - 0.4, h: 0.4, fontSize: 13, bold: true, color: HEX.accent2, margin: 0, isTextBox: true });
  });

  await scenario(1, "Persona: online shopper", "Searching in plain language", IMG("presentation", "assets", "story_search.png"),
    ["Clicks the example pill 'footwear for muddy trails'.", "Leaves mode on Dense BGE-HNSW, Top-K 5, efSearch 64.", "Reads the latency bar and the ranked cards."],
    "Five trail running shoes, cosine 0.435 down to 0.397. Salomon Speedcross 6 (the intended product) is #3. Latency 28.5 ms, of which 28.0 ms is GPU encode.",
    "The shopper never typed 'trail' as a product word, yet every result is trail footwear.", 5.9,
    "Tab 1. The query has zero keyword overlap with the title. The latency bar splits LLM parse (0, Qwen3 offline), GPU encode and HNSW search.");
  await scenario(2, "Persona: relevance analyst", "Comparing the three engines", IMG("presentation", "assets", "story_compare.png"),
    ["Runs the same query across all three engines at once.", "Looks for where keyword search fails.", "Notes score types: BM25, cosine, RRF."],
    "BM25 (0.8 ms) returns clogs and sandals: it matched generic words. Dense (27.5 ms) returns trail shoes. Hybrid (27.4 ms) mixes both and pushes the target to #5.",
    "Fastest is not best: BM25 is about 30x quicker and wrong here.", 7.4,
    "Tab 2. This is the clearest demonstration of the vocabulary gap. RRF scores are tiny (0.016) because they are sums of reciprocal ranks, not similarities.");
  await scenario(3, "Persona: merchandiser", "Enriching a new product and training", IMG("presentation", "assets", "story_enrich.png"),
    ["Enters a new SKU: 'Acme Mudgrip 3 Trail Running Shoes'.", "Clicks Enrich to see the before/after text.", "Samples training pairs; can start GPU fine-tuning."],
    "After text adds use cases (grip on slippery ground), terrain (boggy terrain) and synonyms (trail sneakers, grippy). Source: fallback; Qwen3 would write richer text.",
    "Sparse SKUs become searchable in shopper language without manual copywriting.", 5.9,
    "Tab 3. Training reloads BGE-large in fp32 with autocast, rebuilds the index afterwards, and only promotes the checkpoint if validation MRR improves.");

  // scenario 4: flow tab
  s = content("5 Scenarios", "Scenario 4: Reviewing the whole flow", "Tab 0. The ML lead checks every stage on one page. The retrieval examples show both a success (muddy trails, dense rank 3) and a failure (downpour jacket, all models miss). Honest failure cases build trust in the numbers.");
  await picture(s, IMG("outputs", "screenshots", "parts", "flow_overview.png"), MX, 1.4, 5.3, 5.45, { alt: "Flow tab overview", border: true, center: false });
  label(s, "Persona: ML lead", 6.2, 1.45, 6.5, HEX.accent2);
  label(s, "What they do", 6.2, 1.9, 6.5);
  bullets(s, ["Reads the overview diagram: each stage carries its metric.", "Expands stages 2 and 5 for before/after text and per-example flows.", "Scrolls to overall metrics and per-category recall."], 6.2, 2.25, 6.53, 1.5, 14);
  label(s, "What they see", 6.2, 3.85, 6.5);
  bullets(s, [
    "Enrichment lifts query-target cosine from 0.359 to 0.426.",
    "Muddy-trails query: dense finds the target at rank 3, BM25 misses.",
    "Downpour-jacket query: all three miss. The jacket category has many near-identical items.",
  ], 6.2, 4.2, 6.53, 1.6, 14);
  card(s, 6.2, 5.85, 6.53, 1.0, { name: "so what card", fill: "EFF6FF", line: "BFDBFE" });
  s.addText("One page shows both the win and the failure, so the aggregate numbers can be trusted.", { x: 6.35, y: 5.9, w: 6.23, h: 0.9, fontSize: 13, bold: true, color: HEX.dk1, margin: 0, valign: "middle", isTextBox: true });

  // scenario 5: evaluation
  s = content("5 Scenarios", "Scenario 5: Inspecting evaluation and embeddings", "Tab 4. The data scientist views the metric comparison and the 2-D UMAP projection of the 1024-d catalog embeddings. Stars are benchmark queries connected to their top-1 result; categories form distinct clusters.");
  await picture(s, IMG("outputs", "plots", "retrieval_metrics_comparison.png"), MX, 1.4, 5.95, 3.7, { alt: "Retrieval metrics comparison plot", border: true, center: false });
  await picture(s, IMG("outputs", "feature_visualizations", "embedding_space_projection.png"), MX + 6.15, 1.4, 5.98, 3.7, { alt: "UMAP embedding projection", border: true, center: false });
  s.addText("Metrics comparison (tab 4)", { x: MX, y: 5.15, w: 5.95, h: 0.3, fontSize: 12, color: HEX.dk2, margin: 0, isTextBox: true });
  s.addText("UMAP projection of catalog embeddings (tab 4)", { x: MX + 6.15, y: 5.15, w: 5.98, h: 0.3, fontSize: 12, color: HEX.dk2, margin: 0, isTextBox: true });
  label(s, "Persona: data scientist", MX, 5.5, 6, HEX.accent2);
  bullets(s, ["Compares models with grouped bars and the summary CSV table; re-runs evaluation with one click.", "Checks that embeddings cluster by category and that query stars land near their target."], MX, 5.85, CW, 1.0, 14);

  await scenario(6, "Persona: on-call engineer", "Checking system health", IMG("presentation", "assets", "story_telemetry.png"),
    ["Opens telemetry after a deploy.", "Checks GPU, VRAM, FAISS parameters, Qwen3 endpoint.", "Tails pipeline and API request logs."],
    "RTX 3090, 640 of 24,576 MB VRAM in use, CUDA 13.2, SM 8.6. HNSW: 500 vectors, M=32, efSearch=64. Qwen3 endpoint: online false after a probe timeout (fallback active).",
    "Qwen3 offline is visible at a glance; search keeps working on rules.", 5.9,
    "Tab 5. The same data is available from GET /api/v1/health. Logs are structured JSONL for audit.");

  // =============================================================== LESSONS
  begin("6 Lessons and next steps");
  s = content("6 Lessons and next steps", "Lessons, limits and next steps",
    "Be explicit about limits: synthetic data, Qwen3 never exercised, small benchmark. The first fine-tuning run used generic template pairs and made validation MRR worse (0.43 -> 0.18); that is why pairs are now SKU-specific and the promotion gate exists.");
  const lessonCols = [
    ["What worked", HEX.accent6, ["Dense retrieval crosses the vocabulary gap: Recall@10 0.40 -> 0.73.", "Enrichment and fine-tuning each add measurable, separable gains.", "Rule-based fallbacks keep the full flow runnable offline.", "One artifact store and flow report make every claim traceable."]],
    ["What did not", HEX.accent5, ["Hybrid RRF stayed below pure dense on this keyword-free benchmark.", "First fine-tune on generic template pairs regressed validation MRR 0.43 -> 0.18.", "Downpour-jacket query: all models miss.", "Latency varies 12 to 29 ms between runs on a shared GPU."]],
    ["Next steps", HEX.accent2, ["Run with a live Qwen3 server: compare LLM vs rule enrichment and pairs.", "Evaluate on a real catalog and query logs, with graded relevance.", "Add a cross-encoder reranker for sibling-product confusion.", "GPU FAISS and batched query encoding for scale."]],
  ];
  lessonCols.forEach((c, i) => {
    const x = MX + i * 4.1, w = 3.93;
    card(s, x, 1.5, w, 5.3, { name: "lesson card" });
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: x + 0.15, y: 1.65, w: w - 0.3, h: 0.5, rectRadius: 0.06, fill: { color: c[1] }, line: { color: c[1], width: 0 }, objectName: "lesson header" });
    s.addText(c[0], { x: x + 0.15, y: 1.65, w: w - 0.3, h: 0.5, fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
    bullets(s, c[2], x + 0.2, 2.35, w - 0.4, 4.35, 14);
  });

  // =============================================================== APPENDIX
  section("Appendix", "A", "Appendix", "Technology stack, API reference, artifact map, full metrics, training protocol, how to run, repository structure.");

  s = content("Appendix", "A1. Technology stack and configuration", "Key configuration knobs live in config/settings.py and .env (see .env.example).");
  table(s, [
    ["Component", "Choice", "Notes"],
    ["Encoder", "BAAI/bge-large-en-v1.5 (1024-d)", "SentenceTransformers; bf16 on sm>=8.0, fp16 older GPUs, fp32 CPU; TF32 + cudnn.benchmark"],
    ["Query/document prompting", "Asymmetric", "Prefix 'Represent this sentence for searching relevant passages: ' on queries only"],
    ["ANN index", "FAISS IndexHNSWFlat, inner product", "M=32, efConstruction=200, efSearch=64; optional GPU flat index with faiss-gpu"],
    ["Lexical", "rank_bm25 BM25Okapi", "Over raw fields: title, brand, category, terrain, description, specs"],
    ["Fusion", "Reciprocal Rank Fusion", "k=60; candidate depth max(100, 5 x top_k); filters applied before fusion"],
    ["LLM", "qwen3-coder-30b-a3b-instruct", "OpenAI-compatible endpoint (vLLM / llama.cpp), default http://localhost:8000/v1; probe timeout 2 s configured, result cached 30 s"],
    ["Fine-tuning", "MultipleNegativesRankingLoss", "AdamW lr 1e-5, warmup 10%, batch 32 x accumulation 2, 3 epochs, autocast bf16"],
    ["Serving", "Flask 3 + flasgger", "pydantic request validation, JSONL request audit log, CORS"],
    ["UI", "Streamlit + Plotly + Graphviz", "Calls the API; falls back to in-process pipeline"],
  ], [2.4, 3.3, 6.43], MX, 1.4, { fontSize: 12, rowH: 0.5 });

  s = content("Appendix", "A2. REST API reference", "All endpoints return JSON. Validation errors return HTTP 400 with an error and a details list. Interactive docs at /apidocs.");
  table(s, [
    ["Method", "Path", "Purpose"],
    ["GET", "/api/v1/health", "GPU status, FAISS index size, encoder path, Qwen3 endpoint status"],
    ["POST", "/api/v1/search", "query, top_k, mode (dense | lexical | hybrid), use_llm_parser, filters, ef_search -> ranked SKUs, scores, explanations, stage latencies"],
    ["POST", "/api/v1/index/build", "Regenerate/enrich catalog, rebuild HNSW index, regenerate visualizations"],
    ["POST", "/api/v1/enrich", "Enrich one product on the fly; returns before/after representation"],
    ["GET", "/api/v1/evaluate", "Cached benchmark metrics (?refresh=1 recomputes)"],
    ["GET", "/api/v1/artifacts", "All files under outputs/models, plots, feature_visualizations, metrics, logs"],
    ["POST", "/api/v1/train", "Extra: run GPU contrastive fine-tuning"],
    ["GET", "/api/v1/flow", "Extra: per-stage metrics and two examples per stage"],
    ["GET", "/api/v1/logs", "Extra: tail an allow-listed log file"],
  ], [1.1, 3.0, 8.03], MX, 1.4, { fontSize: 13, rowH: 0.55 });

  s = content("Appendix", "A3. outputs/ artifact map", "Everything the pipeline, trainer, API and UI produce lands under outputs/. Model weight files are git-ignored because they exceed GitHub's file size limit.");
  table(s, [
    ["Folder", "Contents"],
    ["models/faiss_hnsw/", "catalog.index, embeddings.npy, catalog_meta.json (aligned enriched SKUs + build info)"],
    ["models/bge-large-finetuned/", "Fine-tuned weights, tokenizer, config (weights git-ignored; created by make train)"],
    ["plots/", "retrieval_metrics_comparison, latency_breakdown_p50_p95, hnsw_efsearch_tradeoff, contrastive_training_loss"],
    ["feature_visualizations/", "embedding_space_projection (UMAP), query_sku_cosine_heatmap, catalog_enrichment_impact"],
    ["metrics/", "eval_metrics.json, eval_metrics_baseline.json, eval_metrics_summary.csv, latency_benchmark.csv, training_history.json, flow_report.json"],
    ["logs/", "pipeline_execution.log, pipeline_events.jsonl, training.log, flask_api.log, api_requests.jsonl"],
    ["screenshots/", "Streamlit tab screenshots (00 to 05) and flow diagram parts, from scripts/capture_screenshots.py"],
  ], [3.4, 8.73], MX, 1.4, { fontSize: 13, rowH: 0.62 });

  s = content("Appendix", "A4. Full metrics, all models", "Complete metric table, plus the exact-search 2x2 ablation behind the attribution slide. n=60 queries.");
  const fullCols = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10", "Zero-Hit Rate"];
  const fr = [["Model / configuration", ...fullCols]];
  modelRows.forEach((r) => fr.push([r[0] + " (HNSW)", ...fullCols.map((c) => f3(r[1][c]))]));
  [["Dense base + raw docs (exact)", "base/raw"], ["Dense base + enriched (exact)", "base/enriched"], ["Dense ft + raw docs (exact)", "finetuned/raw"], ["Dense ft + enriched (exact)", "finetuned/enriched"]].forEach((g) => fr.push([g[0], ...fullCols.map((c) => f3(GR[g[1]][c]))]));
  table(s, fr, [4.1, 1.3, 1.3, 1.3, 1.3, 1.3, 1.53], MX, 1.4, { fontSize: 13, rowH: 0.48 });
  s.addText("HNSW rows: approximate search used in production. Exact rows: brute-force cosine, used to isolate encoder and document effects.", { x: MX, y: 6.45, w: CW, h: 0.4, fontSize: 12, color: HEX.dk2, margin: 0, isTextBox: true });

  s = content("Appendix", "A5. Training and evaluation protocol", "Pairs: 415 training SKUs x 6 pairs = 2,490. 85 SKUs are excluded: 60 benchmark targets and 25 validation targets.");
  label(s, "Training", MX, 1.5, 5.8);
  bullets(s, [
    "415 training SKUs (500 minus 85 held-out targets), 6 pairs each = 2,490 pairs.",
    "Loss: MultipleNegativesRankingLoss; in-batch negatives, no SKU twice per batch.",
    "AdamW, lr 1e-5, 10% warmup, grad clip 1.0, autocast bf16.",
    "Micro-batch 32, accumulation 2 (negatives per query: 31).",
    "3 epochs = 117 optimizer steps, about 65 s on an RTX 3090.",
  ], MX, 1.85, 5.9, 4.9, 14);
  label(s, "Evaluation and gating", 6.9, 1.5, 5.8);
  bullets(s, [
    "Validation: 25 separate queries; MRR@10 computed each epoch.",
    "Promotion gate: checkpoint saved to bge-large-finetuned/ only if final validation MRR >= baseline; otherwise saved as -rejected and ignored.",
    "Benchmark: 60 queries, one target each, evaluated after rebuilding the index with the promoted encoder.",
    "Baseline metrics preserved in eval_metrics_baseline.json for before/after comparison.",
    "Known limit: pairs here were rule-generated; Qwen3 pairs are untested.",
  ], 6.9, 1.85, 5.83, 4.9, 14);

  s = content("Appendix", "A6. How to run", "Everything has a plain python command; make targets are optional on Windows.");
  const cmds = [
    "pip install -r requirements.txt          # make install",
    "python scripts/run_end_to_end.py         # make pipeline: data > enrich > index > eval > plots",
    "python scripts/run_end_to_end.py --train # add fine-tuning, re-evaluate, keep baseline",
    "python -m src.trainer                    # make train (GPU fine-tuning only)",
    "python -m api.app                        # make api  -> http://127.0.0.1:5000/apidocs",
    "streamlit run ui/streamlit_app.py        # make ui",
    "python scripts/verify_e2e.py             # make verify: artifacts + every API route",
    "python -m pytest -q tests                # make test (24 tests)",
    "python scripts/capture_screenshots.py    # regenerate outputs/screenshots",
    "python presentation/collect_metrics.py && node presentation/build_deck.js",
  ];
  card(s, MX, 1.45, CW, 4.55, { name: "code card", fill: "0F172A", line: "0F172A", noShadow: true });
  s.addText(cmds.map((c, i) => ({ text: c, options: { breakLine: i < cmds.length - 1 } })), { x: MX + 0.25, y: 1.6, w: CW - 0.5, h: 4.3, fontSize: 13, fontFace: "Courier New", color: "E2E8F0", margin: 0, valign: "top", paraSpaceAfter: 4, isTextBox: true });
  bullets(s, ["Optional Qwen3 server: vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct --served-model-name qwen3-coder-30b-a3b-instruct --port 8000", "Copy .env.example to .env to change endpoint, model names, HNSW parameters and ports."], MX, 6.1, CW, 0.85, 13, HEX.dk2);

  s = content("Appendix", "A7. Repository structure", "Module responsibilities map one-to-one onto the flow stages.");
  const tree = [
    "semantic-concept-search/",
    "  config/settings.py        pydantic-settings: CUDA, BGE, Qwen3, FAISS, Flask, outputs/",
    "  src/data_generator.py     stage 1: catalog + zero-overlap queries",
    "  src/llm_enricher.py       stages 2, 4, 6: Qwen3 client + rule fallbacks",
    "  src/embeddings.py         stage 3: GPU BGE encoder, asymmetric prefix",
    "  src/vector_index.py       stage 3: FAISS HNSW build / save / load",
    "  src/hybrid_retriever.py   stage 5: BM25, dense, RRF, filters",
    "  src/trainer.py            stage 6: MNRL contrastive fine-tuning",
    "  src/evaluator.py          stage 7: metrics, latency, efSearch sweep",
    "  src/visualizer.py         plots + embedding visualizations",
    "  src/pipeline.py           orchestrator + flow report",
    "  api/app.py, schemas.py    Flask REST API + validation",
    "  ui/streamlit_app.py       6-tab dashboard",
    "  scripts/                  run_end_to_end, verify_e2e, capture_screenshots",
    "  tests/                    24 pytest tests;  presentation/  this deck",
  ];
  card(s, MX, 1.45, CW, 5.35, { name: "tree card", fill: "F8FAFC", noShadow: true });
  s.addText(tree.map((t, i) => ({ text: t, options: { breakLine: i < tree.length - 1 } })), { x: MX + 0.25, y: 1.55, w: CW - 0.5, h: 5.15, fontSize: 13, fontFace: "Courier New", color: HEX.dk1, margin: 0, valign: "top", paraSpaceAfter: 3, isTextBox: true });

  // =============================================================== GLOSSARY
  section("Glossary", "G", "Glossary", "Abbreviations, retail and search terms, and metric definitions used throughout this deck.");
  const gl = (title, notes, rows, colW, size = 12, rowH = 0.42) => {
    const sl = content("Glossary", title, notes);
    table(sl, rows, colW, MX, 1.4, { fontSize: size, rowH });
    return sl;
  };
  gl("Abbreviations (1 of 2)", "Abbreviations in alphabetical order.", [
    ["Abbrev.", "Stands for", "Meaning in this project"],
    ["AMP", "Automatic Mixed Precision", "Run parts of training in 16-bit for speed and memory"],
    ["ANN", "Approximate Nearest Neighbour", "Fast vector search that trades a little accuracy for speed"],
    ["API", "Application Programming Interface", "The Flask REST endpoints under /api/v1"],
    ["BF16", "Brain Floating Point 16", "16-bit float with FP32 range; used on Ampere or newer GPUs"],
    ["BGE", "BAAI General Embedding", "The bge-large-en-v1.5 text embedding model family"],
    ["BM25", "Best Match 25", "Classic keyword ranking function (Okapi BM25)"],
    ["CUDA", "Compute Unified Device Architecture", "NVIDIA's GPU programming platform used by PyTorch"],
    ["efC / efSearch", "HNSW construction / search breadth", "Candidate-list sizes when building / querying the graph"],
    ["FAISS", "Facebook AI Similarity Search", "Library for vector indexes and nearest-neighbour search"],
    ["FP16 / FP32", "16-bit / 32-bit floating point", "Numeric precisions; FP16 for older GPUs, FP32 on CPU"],
    ["GPU / VRAM", "Graphics Processing Unit / video memory", "Hardware running the encoder; VRAM is its memory"],
    ["GTX / WP", "GORE-TEX / Waterproof (product naming)", "Suffixes in titles marking waterproof-membrane products"],
  ], [1.9, 4.0, 6.23]);
  gl("Abbreviations (2 of 2)", "Abbreviations continued.", [
    ["Abbrev.", "Stands for", "Meaning in this project"],
    ["HNSW", "Hierarchical Navigable Small World", "Graph-based ANN index; M links per node, efConstruction/efSearch"],
    ["InfoNCE", "Info Noise-Contrastive Estimation", "Contrastive loss; MNRL is its in-batch form"],
    ["JSON / JSONL", "JavaScript Object Notation / JSON Lines", "Metrics files / one-record-per-line logs and datasets"],
    ["LLM", "Large Language Model", "Qwen3-Coder, used for enrichment, parsing and pair generation"],
    ["MNRL", "Multiple Negatives Ranking Loss", "Fine-tuning loss using other in-batch items as negatives"],
    ["MRR", "Mean Reciprocal Rank", "Average of 1 / rank of the correct result"],
    ["NDCG", "Normalized Discounted Cumulative Gain", "Rank-aware score with a log discount for lower positions"],
    ["RRF", "Reciprocal Rank Fusion", "Merges ranked lists by summing 1 / (k + rank)"],
    ["SKU", "Stock Keeping Unit", "Unique id of one sellable product"],
    ["SM", "Streaming Multiprocessor (compute capability)", "GPU generation tag, e.g. SM 8.6 = Ampere (RTX 3090)"],
    ["TF32", "TensorFloat-32", "Ampere matmul mode: FP32 range, reduced mantissa, faster"],
    ["UMAP / PCA", "UMAP / Principal Component Analysis", "Methods to project 1024-d vectors to 2-D for plots"],
    ["vLLM", "Virtual LLM (inference server)", "Server that hosts Qwen3 behind an OpenAI-compatible API"],
  ], [1.9, 4.0, 6.23], 12, 0.37);
  gl("Domain terms: retail search (1 of 2)", "The most important domain terms. Read the first two rows first: they define the problem.", [
    ["Term", "High-level definition"],
    ["Vocabulary gap", "Shoppers and catalogs use different words for the same thing ('muddy trails' vs 'Speedcross lugs'); exact keyword search cannot bridge it."],
    ["Zero-overlap query", "A benchmark query sharing no token with its target product title; a pure test of meaning over keywords."],
    ["Semantic / concept search", "Retrieval by meaning: queries and products become vectors, and nearness in vector space means relatedness."],
    ["Lexical search", "Retrieval by shared words (BM25): fast and exact, but blind to synonyms and situations."],
    ["Catalog enrichment", "Appending shopper-oriented text (use cases, terrain, synonyms) to each product so it can be found by how people ask."],
    ["Query understanding", "Turning raw text into an expanded query plus hard filters (price, waterproof, in stock)."],
    ["Metadata filter", "A hard condition on structured fields, e.g. max price or in stock, applied before ranking is returned."],
    ["Zero-hit rate", "Share of queries whose correct product is missing from the top 10 results."],
  ], [2.8, 9.33], 13, 0.55);
  gl("Domain terms: models and index (2 of 2)", "Model and index vocabulary. 'Bi-encoder' and 'asymmetric prompting' explain why queries and documents are encoded differently.", [
    ["Term", "High-level definition"],
    ["Embedding", "A list of numbers (1024 for BGE-large) that places a text in a space where similar meanings are close."],
    ["Bi-encoder (dense retrieval)", "Encodes query and document separately into vectors; matching is a fast dot product. Contrast: cross-encoder, slower and more exact."],
    ["Cosine similarity / inner product", "Closeness of two vectors by angle. For unit-length vectors the inner product equals cosine."],
    ["Asymmetric prompting", "BGE expects an instruction prefix on queries only; documents are encoded without it."],
    ["Vector index (HNSW)", "A structure for finding nearest vectors quickly without scanning all of them; HNSW is a layered graph."],
    ["Hybrid search", "Running keyword and vector search together and merging the lists; here with Reciprocal Rank Fusion."],
    ["Contrastive fine-tuning", "Training so matched query-product pairs score above all mismatches in the batch (in-batch negatives)."],
    ["Held-out / promotion gate", "Held-out data is never trained on; the gate promotes a new model only if it beats the baseline on it."],
  ], [2.8, 9.33], 13, 0.55);
  gl("Metric and system terms", "How to read the numbers. Recall@10 is the headline metric: how often the right product is in the top 10.", [
    ["Term", "Definition (as used here)"],
    ["Recall@K", "Share of queries whose single correct product appears in the top K results (K = 1, 5, 10)."],
    ["MRR@10", "Mean of 1/rank of the correct result within the top 10 (0 if absent); rewards ranking it first."],
    ["NDCG@10", "Rank-discounted gain: with one correct item per query, 1 / log2(rank + 1) within the top 10."],
    ["P50 / P95 latency", "Median and 95th-percentile query time; P95 shows what the slowest 5% of users see."],
    ["Mixed precision", "Using 16-bit numbers where safe (BF16/FP16) for speed and memory, with FP32 where needed."],
    ["Graceful fallback", "If the LLM server is unreachable the system switches to deterministic rules rather than failing."],
    ["RRF (k=60)", "Score = sum over lists of 1/(60 + rank); the constant 60 damps the effect of top ranks."],
    ["Telemetry", "Runtime measurements (GPU use, latency, request logs) written to outputs/logs and shown in tab 5."],
  ], [2.8, 9.33], 13, 0.55);

  // =============================================================== WRITE
  fillToc();
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
