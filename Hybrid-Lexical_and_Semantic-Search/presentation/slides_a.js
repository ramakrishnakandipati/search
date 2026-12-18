/* Part A: title, table of contents, summary + problem, documentation view, the models. */
module.exports = async function partA(L, X) {
  const { pres, HEX, MC, ML, MK, W, MX, CW, f1, f2, f3, n0, pc, card, text, label, bullets, stat, pill, arrow, box, table, begin, content, divider, marks } = L;
  const { D, nd, S, FV, MD, F, O, lat, noRerank, methodLatency } = X;
  const SEC = X.SEC;

  // ============================================================ 1 TITLE
  begin("Front matter");
  let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Front matter" });
  s.addText("GPU Hybrid Lexical + Semantic Search", { x: MX, y: 1.15, w: CW, h: 1.0, fontSize: 48, bold: true, color: "FFFFFF", fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText("End-to-end flow, six retrieval methods compared, and metrics at every stage", { x: MX, y: 2.3, w: 11, h: 0.9, fontSize: 24, color: "CBD5E1", margin: 0, valign: "top", isTextBox: true });
  s.addText("BM25  |  SPLADE  |  BGE-large + FAISS  |  RRF + query router  |  bge-reranker-large  |  Flask API  |  Streamlit", { x: MX, y: 3.3, w: CW, h: 0.4, fontSize: 15, bold: true, color: "6EE7B7", margin: 0, isTextBox: true });
  const hy = nd("hybrid_bm25_rerank", "overall");
  const tiles = [
    [f3(hy), "NDCG@10 overall, hybrid + reranker", "6EE7B7"],
    [`${f3(nd("dense", "exact_sku"))} → ${f3(nd("hybrid_bm25", "exact_sku"))}`, "exact-SKU NDCG@10, dense alone → hybrid", "FCD34D"],
    [`${f1(lat.total_ms)} ms`, `mean query with reranker (${f1(noRerank)} ms without)`, "93C5FD"],
    [`${O.reload_seconds} s`, "to reload all persisted indexes", "F9A8D4"],
  ];
  tiles.forEach((t, i) => stat(s, MX + i * 3.07, 4.25, 2.9, 1.55, t[0], t[1], t[2], i === 1 ? 24 : 30, true));
  s.addText(`Measured on one NVIDIA ${D.gpu.device_name.replace("NVIDIA ", "")} (${D.gpu.precision})  |  ${n0(D.catalog)} synthetic products  |  ${D.eval.n_queries} labelled queries in three slices`, { x: MX, y: 6.4, w: CW, h: 0.4, fontSize: 13, color: "94A3B8", margin: 0, isTextBox: true });
  s.addNotes("Title slide. Every number in this deck comes from outputs/metrics/*.json and presentation/data/deck_data.json, produced by the repository's own scripts (scripts/run_e2e.py, scripts/capture_screenshots.py, presentation/collect_metrics.py).");

  // ============================================================ 2 TOC (filled after all slides exist)
  s = content("Front matter", "Table of contents", "Agenda", "Eight sections, an appendix and a glossary. The right-hand column gives slide numbers.");
  const tocSlide = s;
  const fillToc = () => {
    const total = pres.slides.length;
    const rows = SEC.map((sec, i) => {
      const a = marks[sec.key];
      const b = i + 1 < SEC.length ? marks[SEC[i + 1].key] - 1 : total;
      return [sec.no, sec.title, sec.sub, a === b ? `${a}` : `${a}–${b}`];
    });
    rows.forEach((r, i) => {
      const y = 1.5 + i * 0.52;
      const appx = i >= SEC.length - 2;
      tocSlide.addShape(pres.shapes.OVAL, { x: MX, y: y + 0.03, w: 0.42, h: 0.42, fill: { color: appx ? "64748B" : HEX.accent1 }, line: { color: "FFFFFF", width: 0 }, objectName: "toc number" });
      tocSlide.addText(r[0], { x: MX, y: y + 0.03, w: 0.42, h: 0.42, fontSize: 14, bold: true, color: "FFFFFF", align: "center", valign: "middle", margin: 0, isTextBox: true });
      tocSlide.addText(r[1], { x: MX + 0.6, y, w: 5.2, h: 0.48, fontSize: 17, bold: true, color: HEX.dk1, valign: "middle", margin: 0, isTextBox: true });
      tocSlide.addText(r[2], { x: MX + 5.9, y, w: 5.2, h: 0.48, fontSize: 13, color: HEX.dk2, valign: "middle", margin: 0, isTextBox: true });
      tocSlide.addText(r[3], { x: W - MX - 1.2, y, w: 1.2, h: 0.48, fontSize: 14, bold: true, color: HEX.accent1, align: "right", valign: "middle", margin: 0, isTextBox: true });
    });
  };

  // ============================================================ SECTION 1: summary + problem
  begin(SEC[0].key);
  s = content(SEC[0].key, "Executive summary", "1 · Summary and problem",
    "Headline: neither lexical nor dense retrieval wins everywhere. Fusing them with a SKU-aware router removes the worst failures of each; a cross-encoder reranker then lifts overall NDCG@10 to 0.972 for about 37 ms.");
  stat(s, MX, 1.5, 2.9, 1.45, f3(hy), "NDCG@10 overall, hybrid + reranker", HEX.accent4, 38);
  stat(s, MX + 3.07, 1.5, 2.9, 1.45, f3(nd("hybrid_bm25", "overall")), `NDCG@10 hybrid RRF (best single index: ${f3(Math.max(nd("bm25", "overall"), nd("splade", "overall"), nd("dense", "overall")))})`, HEX.accent3, 38);
  stat(s, MX + 6.14, 1.5, 2.9, 1.45, `${f1(lat.total_ms)} ms`, `mean query incl. reranker; ${f1(noRerank)} ms without`, HEX.accent1, 34);
  stat(s, MX + 9.21, 1.5, 2.92, 1.45, `${f1(O.ingest_ms)} ms`, "to add a product so it is searchable immediately", HEX.accent6, 34);
  label(s, "What we learned", MX, 3.2, 6);
  bullets(s, [
    `Dense search alone fails on part numbers: exact-SKU NDCG@10 is ${f3(nd("dense", "exact_sku"))} because sibling revisions (PRT-4092-A/B/C) embed almost identically.`,
    `BM25 alone fails on paraphrases: semantic NDCG@10 is ${f3(nd("bm25", "semantic_intent"))}; "footwear for muddy trails" shares no words with the right product.`,
    `Fusion with a SKU router gets ${f3(nd("hybrid_bm25", "exact_sku"))} on exact SKUs and ${f3(nd("hybrid_bm25", "semantic_intent"))} on semantic queries; reranking lifts semantic to ${f3(nd("hybrid_bm25_rerank", "semantic_intent"))}.`,
    "No single model wins every slice, which is why the platform is a pipeline of five models and one fusion rule, not one model.",
  ], MX, 3.55, 7.5, 3.3, 15);
  card(s, 8.4, 3.2, 4.33, 3.6, { name: "caveat card", fill: "FFF7ED", line: "FED7AA" });
  label(s, "Read with care", 8.6, 3.35, 4, HEX.accent2);
  bullets(s, [
    "Synthetic catalog and template-generated queries: absolute scores are optimistic.",
    "Rare-brand slice is saturated (about 1.0 for every method) and does not discriminate.",
    "faiss-gpu is not installed here: all FAISS numbers are CPU; encoders and reranker run on GPU.",
    "Plain RRF trails the best single index on two slices; the reranker closes most of the gap.",
  ], 8.6, 3.7, 3.95, 3.0, 13);

  // ---- problem
  s = content(SEC[0].key, "Each search style fails where the other succeeds", "1 · Summary and problem",
    "Show the two failure modes with real numbers from the 400-query benchmark. Miss@20 = share of queries whose relevant product is not in the first 20 results.");
  const colW = 5.95;
  card(s, MX, 1.5, colW, 4.0, { name: "dense failure" });
  pill(s, "Dense (semantic) search", MX + 0.25, 1.7, 2.3, MC.dense);
  text(s, "Blurs part numbers", MX + 0.25, 2.1, colW - 0.5, 0.45, { fontSize: 20, bold: true, fontFace: "Cambria" });
  bullets(s, [
    "Query PRT-4092-B: the exact part sits at dense rank #17 behind similar parts.",
    "Revisions -A, -B, -C embed almost identically, so the vector cannot tell them apart.",
    `${pc(S.dense.exact_sku.miss20_pct)} of exact-SKU queries have no relevant hit in the dense top-20.`,
  ], MX + 0.25, 2.65, colW - 0.5, 1.9, 14);
  text(s, `Exact-SKU NDCG@10: ${f3(nd("dense", "exact_sku"))}`, MX + 0.25, 4.75, colW - 0.5, 0.5, { fontSize: 22, bold: true, color: MC.dense, fontFace: "Cambria" });
  card(s, MX + colW + 0.23, 1.5, colW, 4.0, { name: "lexical failure" });
  pill(s, "Lexical (BM25) search", MX + colW + 0.48, 1.7, 2.3, MC.bm25);
  text(s, "Blind to intent", MX + colW + 0.48, 2.1, colW - 0.5, 0.45, { fontSize: 20, bold: true, fontFace: "Cambria" });
  bullets(s, [
    "Query footwear for muddy trails: BM25 finds zero documents, no shared words with the product text.",
    "Synonyms and paraphrases ('make river water safe to drink') need meaning, not tokens.",
    `${pc(S.bm25.semantic_intent.miss20_pct)} of semantic queries have no relevant hit in the BM25 top-20.`,
  ], MX + colW + 0.48, 2.65, colW - 0.5, 1.9, 14);
  text(s, `Semantic NDCG@10: ${f3(nd("bm25", "semantic_intent"))}`, MX + colW + 0.48, 4.75, colW - 0.5, 0.5, { fontSize: 22, bold: true, color: MC.bm25, fontFace: "Cambria" });
  card(s, MX, 5.75, CW, 0.9, { name: "need band", fill: HEX.dk1, line: HEX.dk1, noShadow: true });
  text(s, "Needed: run both, fuse the rankings, and give the right branch more weight for each query.", MX + 0.3, 5.75, CW - 0.6, 0.9, { fontSize: 20, bold: true, color: "FFFFFF", valign: "middle", fontFace: "Cambria" });

  // ---- solution at a glance
  s = content(SEC[0].key, "The solution at a glance: dual-index fusion", "1 · Summary and problem",
    "One query fans out to a lexical branch and a dense branch in parallel. RRF merges the two rankings; the router sets the weights; the reranker is optional.");
  const by = 2.4;
  box(s, MX, by, 1.6, 2.7, "Query", "text, SKU or code", HEX.dk1);
  box(s, MX + 5.3, by - 0.95, 2.0, 0.75, "Router", "sets weights", "64748B");
  box(s, MX + 2.2, by, 2.4, 1.1, "Sparse branch", "BM25  or  SPLADE (GPU)", MC.bm25);
  box(s, MX + 2.2, by + 1.6, 2.4, 1.1, "Dense branch", "BGE-large (GPU) + FAISS", MC.dense);
  box(s, MX + 5.3, by, 2.0, 2.7, "RRF fusion", "weighted, zero-hit guard", MC.hybrid_bm25);
  box(s, MX + 7.9, by + 0.8, 2.0, 1.1, "Reranker", "cross-encoder, optional", MC.hybrid_bm25_rerank);
  box(s, MX + 10.5, by + 0.8, 1.63, 1.1, "Results", "hits + badges", HEX.dk1);
  arrow(s, MX + 1.6, by + 0.55, MX + 2.2, by + 0.55);
  arrow(s, MX + 1.6, by + 2.15, MX + 2.2, by + 2.15);
  arrow(s, MX + 4.6, by + 0.55, MX + 5.3, by + 0.55);
  arrow(s, MX + 4.6, by + 2.15, MX + 5.3, by + 2.15);
  arrow(s, MX + 6.3, by - 0.2, MX + 6.3, by, "64748B");
  arrow(s, MX + 7.3, by + 1.35, MX + 7.9, by + 1.35);
  arrow(s, MX + 9.9, by + 1.35, MX + 10.5, by + 1.35);
  const dec = [
    ["Parallel retrieval", `Both branches run at once: sparse ${f1(lat.sparse_ms)} ms, dense ${f1(lat.dense_ms)} ms.`],
    ["Rank-based fusion", "RRF uses ranks, not scores, so BM25 and cosine scales never need calibrating."],
    ["Query-aware weights", "SKU-like queries get sparse 2.0 / dense 0.5; natural language gets 1.0 / 1.2."],
  ];
  dec.forEach((d, i) => {
    card(s, MX + i * 4.12, 5.75, 3.95, 1.1, { name: "decision card" });
    text(s, d[0], MX + i * 4.12 + 0.18, 5.82, 3.6, 0.3, { fontSize: 14, bold: true, color: HEX.accent1 });
    text(s, d[1], MX + i * 4.12 + 0.18, 6.15, 3.6, 0.65, { fontSize: 12, color: HEX.dk2 });
  });

  // ---- capabilities
  s = content(SEC[0].key, "What the platform delivers", "1 · Summary and problem", "Six capabilities, each backed by a module in the repository and a test.");
  const caps = [
    ["Hybrid retrieval", "BM25 or SPLADE or both, fused with BGE + FAISS by weighted RRF and a zero-hit guard.", HEX.accent3],
    ["Explainability", "Every hit shows sparse/dense/RRF/rerank ranks and scores, matched tokens, routing weights, stage latencies.", HEX.accent1],
    ["Live ingestion", `Upsert a product and find it on the next query: ${f1(O.ingest_ms)} ms to index, no rebuild, replaced docs tombstoned.`, HEX.accent6],
    ["GPU with fallbacks", "FP16 on CUDA, batch halving on out-of-memory, CPU/FP32 and faiss-cpu fallbacks, reranker optional.", HEX.accent2],
    ["REST API", "Flask + Pydantic validation, Swagger UI, CORS, JSON logs; search, compare, upsert, build, evaluate, flows.", HEX.accent5],
    ["Streamlit dashboard", "Six tabs: search, comparator, token inspector, benchmark, catalog + GPU telemetry, end-to-end flow.", HEX.accent4],
  ];
  caps.forEach((c, i) => {
    const x = MX + (i % 3) * 4.12, y = 1.55 + Math.floor(i / 3) * 2.6;
    card(s, x, y, 3.95, 2.4, { name: "capability card" });
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.5, h: 0.5, fill: { color: c[2] }, line: { color: c[2], width: 0 }, objectName: "capability dot" });
    text(s, String(i + 1), x + 0.25, y + 0.25, 0.5, 0.5, { fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    text(s, c[0], x + 0.95, y + 0.25, 2.8, 0.5, { fontSize: 18, bold: true, fontFace: "Cambria", valign: "middle" });
    text(s, c[1], x + 0.25, y + 0.95, 3.5, 1.35, { fontSize: 13, color: HEX.dk2 });
  });

  // ============================================================ SECTION 2: documentation view
  divider(SEC[1].key, "2", "High-level documentation and end-to-end flow", "How the platform is organised, how a request travels through it, and where each piece is documented.");
  s = content(SEC[1].key, "End-to-end flow at a glance: five flows, A to E", "2 · Documentation and flow",
    "The five flows follow the original brief. A-D run in order the first time; E can happen at any time after B and updates the indexes in place.");
  const flowDefs = [
    ["A", "Data & benchmark", MC.bm25, "Seeded generator → catalog.jsonl + labelled queries.jsonl", "data/generate_catalog.py", "GET /api/v1/flows/data_generation"],
    ["B", "Index build", MC.splade, "Tokens → BM25; SPLADE CSR; BGE → FAISS; persist to disk", "src/pipeline.py (build, save, load)", "POST /api/v1/index/build"],
    ["C", "Hybrid search", MC.hybrid_bm25, "Route → sparse ‖ dense → RRF → optional rerank", "pipeline.py · fusion.py · reranker.py", "POST /api/v1/search · /search/compare"],
    ["D", "Offline evaluation", MC.dense, "Recall@5/20, MRR@10, NDCG@10 per slice, charts", "src/evaluator.py", "POST /api/v1/evaluate · UI tab 4"],
    ["E", "Live ingestion", MC.hybrid_bm25_rerank, "Upsert → all three indexes updated → searchable now", "pipeline.upsert", "POST /api/v1/index/upsert · UI tab 5"],
  ];
  flowDefs.forEach((f, i) => {
    const x = MX + i * 2.46;
    box(s, x, 1.5, 2.3, 0.85, `${f[0]} · ${f[1]}`, null, f[2], { size: 14 });
    if (i < 4) arrow(s, x + 2.3, 1.93, x + 2.46, 1.93, "64748B");
  });
  table(s, [["Flow", "What happens", "Code", "API / UI entry"],
    ...flowDefs.map((f) => [{ text: `${f[0]} · ${f[1]}`, options: { color: f[2], bold: true } }, f[3], f[4], f[5]])],
    [2.1, 4.0, 2.9, 3.13], MX, 2.5, { fontSize: 12, rowH: 0.58 });
  card(s, MX, 6.35, CW, 0.5, { name: "flow note", fill: "EFF6FF", line: "BFDBFE", noShadow: true });
  text(s, "Flow E feeds back into B's indexes: new products become part of the same BM25 / SPLADE / FAISS structures that flow C reads.", MX + 0.25, 6.35, CW - 0.5, 0.5, { fontSize: 13, color: HEX.dk1, valign: "middle" });

  // ---- runtime path
  s = content(SEC[1].key, "How one request travels: seven steps, with mean latency", "2 · Documentation and flow",
    "Latencies are the per-stage means from the end-to-end flow report (production-shaped: top-30 candidates reranked). Steps 3 and 4 run in parallel threads.");
  const steps = [
    ["1", "Validate", "Pydantic request model (api/schemas.py)", "Blank, oversized or unknown fields → HTTP 400 with field-level details", "<0.1"],
    ["2", "Route", "QueryRouter (src/fusion.py)", "SKU/part-number regex picks weights: SKU 2.0 / 0.5, natural 1.0 / 1.2, or manual override", "<0.1"],
    ["3", "Sparse retrieve", "BM25 or SPLADE", "Top-100 lexical candidates; docs with score 0 are never returned", f1(lat.sparse_ms)],
    ["4", "Dense retrieve", "BGE-large + FAISS", "Encode query with instruction prefix, L2-normalise, top-100 by inner product", f1(lat.dense_ms)],
    ["5", "Fuse", "rrf_fuse + zero-hit guard", "w_sparse/(k+rank_s) + w_dense/(k+rank_d), k = 60", f1(lat.rrf_ms)],
    ["6", "Rerank (optional)", "bge-reranker-large", "Cross-encoder rescored top-30 fused candidates", f1(lat.rerank_ms)],
    ["7", "Respond", "pipeline._hit", "Hit cards: ranks, scores, matched tokens, badge, routing, stage timings", "-"],
  ];
  table(s, [["#", "Step", "Component", "What happens", "Mean ms"], ...steps.map((r) => [r[0], { text: r[1], options: { bold: true, color: HEX.accent1 } }, r[2], r[3], { text: r[4], options: { align: "right", bold: true } }])],
    [0.5, 1.9, 2.9, 6.1, 1.0], MX, 1.55, { fontSize: 13, rowH: 0.56, boldFirst: false });
  text(s, `Total: ${f1(lat.total_ms)} ms mean, ${f1(O.p95_total_ms)} ms p95 with the reranker; ${f1(noRerank)} ms mean without it.`, MX, 6.35, CW, 0.45, { fontSize: 15, bold: true, color: HEX.dk1 });

  // ---- architecture layers
  s = content(SEC[1].key, "Architecture: five layers", "2 · Documentation and flow", "Each layer only depends on the one below it, which is what makes the fake-encoder tests possible.");
  const layers = [
    ["Presentation", "Streamlit dashboard (6 tabs)  ·  Swagger UI at /apidocs", HEX.accent4, "ui/streamlit_app.py"],
    ["API", "Flask routes · Pydantic validation · CORS · JSON error handlers · rotating JSON logs", HEX.accent5, "api/app.py, api/schemas.py"],
    ["Orchestration", "HybridSearchPipeline (build, save/load, search, compare, upsert) · flows · evaluator", HEX.accent1, "src/pipeline.py, flows.py, evaluator.py"],
    ["Retrieval", "SKU tokenizer · BM25 · SPLADE · BGE + FAISS · RRF + router · cross-encoder reranker", HEX.accent3, "src/tokenizer.py … reranker.py"],
    ["Infrastructure", "YAML + env config · CUDA/FP16 helpers, OOM retry · persisted indexes · outputs/", "64748B", "config/, src/config.py, gpu_utils.py"],
  ];
  layers.forEach((l, i) => {
    const y = 1.5 + i * 1.04;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: MX, y, w: 2.3, h: 0.92, rectRadius: 0.08, fill: { color: l[2] }, line: { color: l[2], width: 0 }, objectName: "layer name" });
    text(s, l[0], MX, y, 2.3, 0.92, { fontSize: 17, bold: true, color: "FFFFFF", align: "center", valign: "middle", fontFace: "Cambria" });
    card(s, MX + 2.45, y, CW - 2.45, 0.92, { name: "layer body" });
    text(s, l[1], MX + 2.65, y + 0.06, 6.4, 0.8, { fontSize: 13, valign: "middle" });
    text(s, l[3], MX + 9.15, y + 0.06, 2.85, 0.8, { fontSize: 11, color: "64748B", valign: "middle", fontFace: "Courier New" });
  });
  text(s, "Models are loaded lazily and shared; fake encoders replace the GPU models in all 33 unit and API tests.", MX, 6.75, CW, 0.3, { fontSize: 12, color: HEX.dk2 });

  // ---- documentation map
  s = content(SEC[1].key, "Documentation and artifact map", "2 · Documentation and flow", "Everything a reader needs is generated or versioned in the repository; this deck is built from those same files.");
  table(s, [["Artifact", "Location", "What it documents"],
    ["README.md", "repository root", "Setup, Mermaid architecture, curl for every endpoint, flows A-E with metrics and screenshots, results"],
    ["settings.yaml", "config/", "Model names, FAISS parameters, RRF defaults and weights, paths; HYBRID_<SECTION>__<KEY> env overrides"],
    ["Swagger / OpenAPI", "/apidocs", "Interactive documentation for all endpoints, including /api/v1/flows"],
    ["eval_report.json", "outputs/metrics/", "Recall@5/20, MRR@10, NDCG@10 per slice for six methods (400 queries)"],
    ["flows_report.json", "outputs/metrics/", "Stage-level metrics, worked examples and the overall scorecard for flows A-E"],
    ["Comparison charts", "outputs/plots/", "Four 200-DPI grouped bar charts, one per metric"],
    ["Screenshots", "outputs/screenshots/", "Swagger, all six Streamlit tabs, per-flow crops, real sample API responses"],
    ["Tests", "tests/", "33 tests: tokenizer, fusion, API, flows (fake encoders, no downloads)"],
    ["This deck", "presentation/", "PPTX + PDF, build scripts, metric collector (collect_metrics.py), data snapshot"]],
    [2.4, 2.3, 7.43], MX, 1.45, { fontSize: 11, rowH: 0.46 });

  // ============================================================ SECTION 3: the models
  divider(SEC[2].key, "3", "The models", "Six retrieval methods built from five components: BM25, SPLADE, BGE + FAISS, RRF with a router, and a cross-encoder reranker.");
  s = content(SEC[2].key, "Model line-up: what each component is and costs", "3 · The models",
    "Parameter counts and FP16 weight sizes were measured by loading each model; throughput and latency by timing the retrievers on the benchmark queries.");
  const mr = (name, kind, role, params, vram, runs) => [{ text: name, options: { bold: true } }, kind, role, params, vram, runs];
  table(s, [["Component", "Type", "Role in the flow", "Parameters", "Weights (FP16)", "Runs on"],
    mr("BM25", "Lexical, classic", "Exact tokens, SKUs, brands", "none", "none", "CPU"),
    mr("SPLADE", "Learned sparse", "Lexical + term expansion", `${f1(MD.splade.params_m)} M`, `${n0(MD.splade.weights_mb_fp16)} MB`, "GPU"),
    mr("BGE-large-en-v1.5", "Dense bi-encoder", "Meaning, paraphrase", `${f1(MD.dense.params_m)} M`, `${n0(MD.dense.weights_mb_fp16)} MB`, "GPU"),
    mr("FAISS", "Vector index", "Nearest-neighbour search (Flat / HNSW)", "none", `${f1(D.index_mb.dense)} MB index`, D.faiss.backend.includes("cpu") ? "CPU (faiss-cpu)" : "GPU"),
    mr("RRF + router", "Algorithm", "Merge rankings, set weights", "none", "none", "CPU"),
    mr("bge-reranker-large", "Cross-encoder", "Re-score top-30 candidates", `${f1(MD.reranker.params_m)} M`, `${n0(MD.reranker.weights_mb_fp16)} MB`, "GPU")],
    [2.4, 1.9, 3.2, 1.4, 1.8, 1.43], MX, 1.55, { fontSize: 13, rowH: 0.55 });
  const gpuMb = MD.splade.weights_mb_fp16 + MD.dense.weights_mb_fp16 + MD.reranker.weights_mb_fp16;
  stat(s, MX, 5.55, 3.9, 1.2, `${f2(gpuMb / 1024)} GB`, "FP16 weights of all three neural models", HEX.accent1, 28);
  stat(s, MX + 4.12, 5.55, 3.9, 1.2, `${f2(D.peak_vram_mb / 1024)} GB`, `peak VRAM measured over the full run (of ${n0(D.gpu.vram_total_mb / 1024)} GB)`, HEX.accent2, 28);
  stat(s, MX + 8.24, 5.55, 3.89, 1.2, "6 methods", "BM25, SPLADE, BGE; hybrid with BM25 or SPLADE; hybrid + reranker", HEX.accent3, 28);

  // ---- BM25
  const modelSlide = (title, eyebrow, color, leftFn, tiles, notes) => {
    const sl = content(SEC[2].key, title, eyebrow, notes);
    leftFn(sl);
    tiles.forEach((t, i) => stat(sl, 8.55, 1.5 + i * 1.28, 4.18, 1.15, t[0], t[1], color, 26));
    return sl;
  };
  modelSlide("BM25 with a part-number-aware tokenizer", "3 · The models", MC.bm25, (sl) => {
    label(sl, "How it works", MX, 1.5, 6, MC.bm25);
    bullets(sl, [
      "Okapi BM25 (rank_bm25): scores a document by how many query terms it contains, weighted by rarity and length.",
      "Custom tokenizer: PRT-4092-B is indexed as prt-4092-b, prt4092b and its parts, so both spellings match.",
      "Only documents that share a token are scored: no match means no hit (this feeds the zero-hit guard).",
      "Runs on CPU; rebuilt in under a second, so live upserts simply refit it.",
    ], MX, 1.85, 7.6, 2.9, 14);
    card(sl, MX, 4.75, 7.6, 2.0, { name: "tokenizer example" });
    label(sl, "Example: indexing vs typing", MX + 0.2, 4.88, 6, MC.bm25, 11);
    const ex = F.index_build.examples[0].input;
    text(sl, `Indexed:  ${ex.indexed_as.join("  ·  ")}`, MX + 0.2, 5.2, 7.2, 0.35, { fontSize: 14, fontFace: "Courier New" });
    text(sl, `Typed:  ${F.index_build.examples[0].label.split("  vs  ")[1]}  →  ${ex.typed_as.join(", ")}`, MX + 0.2, 5.6, 7.2, 0.35, { fontSize: 14, fontFace: "Courier New" });
    text(sl, `Shared token ${ex.shared_tokens.join(", ")} makes the stripped spelling find the hyphenated part.`, MX + 0.2, 6.05, 7.2, 0.55, { fontSize: 13, color: HEX.dk2 });
  }, [
    [f3(nd("bm25", "overall")), "NDCG@10 overall (exact SKU " + f3(nd("bm25", "exact_sku")) + ")"],
    [`${f2(D.latency_ms.branches.bm25.mean)} ms`, "mean query latency (p95 " + f2(D.latency_ms.branches.bm25.p95) + " ms)"],
    [`${n0(MD.bm25.docs_per_s)} docs/s`, `indexing speed; index ${f2(D.index_mb.bm25)} MB on disk`],
    [`${pc(S.bm25.semantic_intent.miss20_pct)}`, "semantic queries with no hit in top-20: the weakness"],
  ], "BM25 is the exact-match specialist: best on exact SKUs, weakest on paraphrases.");

  // ---- SPLADE
  modelSlide("SPLADE: learned sparse retrieval on the GPU", "3 · The models", MC.splade, (sl) => {
    label(sl, "How it works", MX, 1.5, 6, MC.splade);
    bullets(sl, [
      `A BERT masked-language-model head (${f1(MD.splade.params_m)} M parameters) scores every one of ${n0(MD.splade.vocab_dim)} vocabulary words for each text; log(1 + ReLU) and max-pooling keep a sparse vector.`,
      "It expands: 'footwear' also activates foot, shoe, wear, clothing, so lexical matching gains some meaning.",
      `Stored as a sparse matrix: ${f1(D.splade_matrix.avg_nonzero)} non-zero terms per product, ${f2(D.splade_matrix.sparsity_pct)}% sparse.`,
      "Query-time scoring is a sparse dot product; weakness: a code like PRT-4092-B becomes word-pieces (pr, ##t, 40), not one token.",
    ], MX, 1.85, 7.6, 3.0, 14);
    card(sl, MX, 4.85, 7.6, 1.9, { name: "splade example" });
    label(sl, `Example: expansion of "${F.index_build.examples[2].label}"`, MX + 0.2, 4.98, 7.2, MC.splade, 11);
    text(sl, F.index_build.examples[2].input.top_terms.join("   "), MX + 0.2, 5.3, 7.2, 1.3, { fontSize: 14, color: HEX.dk1 });
  }, [
    [f3(nd("splade", "overall")), "NDCG@10 overall (semantic " + f3(nd("splade", "semantic_intent")) + ")"],
    [`${f2(D.latency_ms.branches.splade.mean)} ms`, "mean query latency incl. GPU query encoding"],
    [`${n0(MD.splade.docs_per_s)} docs/s`, `GPU indexing speed; ${n0(MD.splade.weights_mb_fp16)} MB FP16 weights`],
    [f3(nd("splade", "exact_sku")), "exact-SKU NDCG@10: below BM25 because codes are split"],
  ], "SPLADE sits between BM25 and dense: it expands terms but is still vocabulary-bound.");

  // ---- BGE + FAISS
  modelSlide("BGE-large dense bi-encoder with FAISS", "3 · The models", MC.dense, (sl) => {
    label(sl, "How it works", MX, 1.5, 6, MC.dense);
    bullets(sl, [
      `A ${f1(MD.dense.params_m)} M-parameter transformer turns each product into a ${MD.dense.embedding_dim}-d vector (CLS pooling, L2-normalised); similar meaning means a nearby vector.`,
      "Queries get the BGE instruction prefix ('Represent this sentence for searching relevant passages: ') for better recall.",
      "FAISS stores the vectors: IndexFlatIP (exact) or IndexHNSWFlat (approximate graph); the GPU index is used when faiss-gpu exists, else CPU.",
      "Strength: paraphrase and intent. Weakness: near-identical strings such as sibling part numbers.",
    ], MX, 1.85, 7.6, 3.1, 14);
    card(sl, MX, 5.0, 7.6, 1.75, { name: "dense example" });
    label(sl, "Example: why exact SKUs are hard", MX + 0.2, 5.12, 7.2, MC.dense, 11);
    text(sl, "PRT-4092-B  →  dense rank #17: the dense top-3 are other V-belts (PRT-4086-B, PRT-4137-B, PRT-3886-B) whose strings look alike. BM25 ranks the exact part #1 and its siblings -C and -A at #2 and #3.", MX + 0.2, 5.45, 7.2, 1.2, { fontSize: 13, color: HEX.dk1 });
  }, [
    [f3(nd("dense", "overall")), "NDCG@10 overall (semantic " + f3(nd("dense", "semantic_intent")) + ")"],
    [`${f2(D.latency_ms.branches.dense.mean)} ms`, "mean query latency: GPU encode + FAISS search"],
    [`${n0(MD.dense.docs_per_s)} docs/s`, `GPU indexing speed; ${n0(MD.dense.weights_mb_fp16)} MB FP16 weights, ${f1(D.index_mb.dense)} MB index`],
    [f3(nd("dense", "exact_sku")), "exact-SKU NDCG@10: the weakness"],
  ], "Dense retrieval is the semantic specialist and the only model that handles zero-overlap queries well.");

  // ---- RRF + router
  s = content(SEC[2].key, "Fusion: weighted RRF, zero-hit guard and query router", "3 · The models",
    "Worked example uses the PRT-4092-B result shown in the Streamlit screenshot: sparse #1, dense #17, weights 2.0/0.5, k=60 gives rrf 0.03928.");
  card(s, MX, 1.5, 6.2, 2.1, { name: "formula card" });
  label(s, "Reciprocal Rank Fusion", MX + 0.25, 1.62, 5.5, MC.hybrid_bm25, 11);
  text(s, "RRF(d) = w_sparse / (k + rank_sparse(d)) + w_dense / (k + rank_dense(d))", MX + 0.25, 1.95, 5.8, 0.6, { fontSize: 15, bold: true, fontFace: "Courier New" });
  text(s, "k = 60. Ranks, not scores, are fused, so BM25 scores and cosine similarities never need calibrating.", MX + 0.25, 2.65, 5.7, 0.8, { fontSize: 13, color: HEX.dk2 });
  card(s, MX, 3.8, 6.2, 2.95, { name: "worked example" });
  label(s, "Worked example: PRT-4092-B", MX + 0.25, 3.92, 5.5, MC.hybrid_bm25, 11);
  const rr = (2.0 / 61 + 0.5 / 77);
  bullets(s, [
    "Router sees a code → weights sparse 2.0, dense 0.5.",
    "Sparse rank 1, dense rank 17.",
    `RRF = 2.0/(60+1) + 0.5/(60+17) = ${(2 / 61).toFixed(5)} + ${(0.5 / 77).toFixed(5)} = ${rr.toFixed(5)}.`,
    "With natural-language weights (1.0 / 1.2) the dense branch would pull other parts above it.",
  ], MX + 0.25, 4.25, 5.75, 2.4, 13);
  label(s, "Query router", 7.1, 1.5, 5, MC.hybrid_bm25);
  table(s, [["Query type", "Detected by", "Sparse", "Dense"],
    ["SKU / part number", "letters + digits regex, ≥4 chars", "2.0", "0.5"],
    ["Natural language", "no code found", "1.0", "1.2"],
    ["Manual override", "weights in request / UI sliders", "any", "any"]],
    [1.8, 2.4, 0.7, 0.73], 7.1, 1.85, { fontSize: 12, rowH: 0.5 });
  label(s, "Zero-hit guard", 7.1, 4.1, 5, MC.hybrid_bm25);
  bullets(s, [
    "A document with sparse score 0 gets no sparse rank and no sparse contribution.",
    "Without it, BM25 'rank 100' padding would add noise to every paraphrase query.",
    `Example: 'footwear for muddy trails' → BM25 finds nothing; the dense branch alone carries the result.`,
  ], 7.1, 4.45, 5.6, 2.3, 13);

  // ---- reranker
  modelSlide("Cross-encoder reranker: the precision stage", "3 · The models", MC.hybrid_bm25_rerank, (sl) => {
    label(sl, "How it works", MX, 1.5, 6, MC.hybrid_bm25_rerank);
    bullets(sl, [
      `bge-reranker-large (${f1(MD.reranker.params_m)} M parameters) reads the query and one product together and outputs a relevance score: slower than a bi-encoder, but it can compare the two texts word by word.`,
      "Applied only to the top-30 fused candidates, so cost is bounded and independent of catalog size.",
      "Optional per request (use_reranker); if the model cannot load, the API returns the RRF order with a warning.",
      `Effect on this benchmark: overall NDCG@10 ${f3(nd("hybrid_bm25", "overall"))} → ${f3(hy)}; semantic ${f3(nd("hybrid_bm25", "semantic_intent"))} → ${f3(nd("hybrid_bm25_rerank", "semantic_intent"))}.`,
    ], MX, 1.85, 7.6, 3.4, 14);
    card(sl, MX, 5.35, 7.6, 1.4, { name: "rerank example" });
    label(sl, "Example: footwear for muddy trails", MX + 0.2, 5.47, 7.2, MC.hybrid_bm25_rerank, 11);
    text(sl, "Dense/RRF already rank a trail shoe #1; the reranker keeps the relevant product at #1 while pushing near-miss shoes from other lines down.", MX + 0.2, 5.8, 7.2, 0.9, { fontSize: 13 });
  }, [
    [f3(hy), "NDCG@10 overall, the best of all six methods"],
    [`${f1(D.latency_ms.branches.reranker_30docs.mean)} ms`, `to score 30 candidates alone (p95 ${f1(D.latency_ms.branches.reranker_30docs.p95)} ms)`],
    [`${n0(MD.reranker.weights_mb_fp16)} MB`, "FP16 weights: the largest model by far"],
    [`+${f1(D.latency_ms.end_to_end.hybrid_bm25_rerank.mean - D.latency_ms.end_to_end.hybrid_bm25.mean)} ms`, "added to a hybrid query end to end"],
  ], "The reranker is the only model that reads query and product jointly; it is the quality ceiling in this deck.");

  // ---- FAISS flat vs hnsw
  s = content(SEC[2].key, "FAISS index types: exact Flat vs approximate HNSW", "3 · The models",
    "Measured on the real 2,670 x 1024 embeddings. At this catalog size Flat is both exact and fast; HNSW pays off only at much larger scale.");
  const fa = D.faiss;
  table(s, [["", "IndexFlatIP", "IndexHNSWFlat (M=32, efSearch=128)"],
    ["Search", "Exact (brute-force inner product)", "Approximate (graph walk)"],
    ["Build time", `${f1(fa.flat.build_ms)} ms`, `${f1(fa.hnsw.build_ms)} ms`],
    ["Search latency, mean (p95)", `${f2(fa.flat.search_ms.mean)} ms (${f2(fa.flat.search_ms.p95)})`, `${f2(fa.hnsw.search_ms.mean)} ms (${f2(fa.hnsw.search_ms.p95)})`],
    ["Top-10 overlap with exact search", "1.000 (by definition)", f3(fa.hnsw.recall_vs_flat_at_10)],
    ["Vectors × dimensions", `${n0(fa.vectors)} × ${fa.dim}`, `${n0(fa.vectors)} × ${fa.dim}`],
    ["GPU variant", "faiss-gpu if installed (not here)", "CPU only in FAISS"]],
    [3.4, 4.3, 4.43], MX, 1.55, { fontSize: 13, rowH: 0.52 });
  card(s, MX, 5.4, CW, 1.35, { name: "faiss takeaway", fill: "EFF6FF", line: "BFDBFE", noShadow: true });
  text(s, "Takeaway", MX + 0.25, 5.5, 3, 0.3, { fontSize: 13, bold: true, color: MC.bm25 });
  text(s, `Both searches finish in well under a millisecond here, so quality, not index speed, decides: Flat keeps results exact (default). HNSW returned ${pc(fa.hnsw.recall_vs_flat_at_10 * 100)} of the exact top-10 and builds about ${Math.round(fa.hnsw.build_ms / fa.flat.build_ms)}× slower; consider it beyond roughly 100k products.`, MX + 0.25, 5.82, CW - 0.5, 0.9, { fontSize: 13 });

  return { fillToc };
};
