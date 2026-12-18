/* Part C: Streamlit scenarios (story), lessons, appendix, glossary, closing. */
module.exports = async function partC(L, X) {
  const { pres, HEX, MC, ML, MK, W, MX, CW, path, f1, f2, f3, n0, pc, card, text, label, bullets, stat, pill, arrow, box, mix, table, chartBase, picture, begin, content, divider } = L;
  const { D, E, F, O, m, nd, S, FV, MD, lat, noRerank, methodLatency, SEC } = X;
  const ST = path.join(__dirname, "assets", "story");
  const img = (n) => path.join(ST, n);
  const hy = (k, sl) => nd(k, sl);

  // =================================================================== SECTION 7: scenarios
  divider(SEC[6].key, "7", "Scenarios: a Streamlit story", "Six people, six screens. Each scenario uses a real screenshot from the app and ties what they see to the metrics.", "Screenshots are captured automatically by scripts/capture_screenshots.py from the running app (Playwright + Chromium) and stored in outputs/screenshots/. The deck crops them to the part of the screen that carries the story.");

  let s = content(SEC[6].key, "The cast and the screens they use", "7 · Scenarios", "Personas are illustrative: the screens, queries and numbers are real.");
  const cast = [
    ["1", "Maria", "Maintenance planner", "Tab 1 · Hybrid Search", "Orders a seal kit by part number", MC.bm25],
    ["2", "Dev", "Shopper", "Tab 1 · Hybrid Search", "Describes what he needs in words", MC.dense],
    ["3", "Priya", "Merchandiser", "Tab 2 · Retrieval Comparator", "Checks what hybrid adds over each branch", MC.hybrid_bm25],
    ["4", "Sam", "Search engineer", "Tab 3 · Token Inspector", "Debugs why a code matches", MC.splade],
    ["5", "Ana", "Data scientist", "Tab 4 · IR Benchmark", "Compares all six methods on 400 queries", MC.hybrid_bm25_rerank],
    ["6", "Leo", "Catalog manager", "Tab 5 · Catalog & GPU, Tab 6 · Flow", "Adds a product and verifies the whole flow", MC.hybrid_splade],
  ];
  cast.forEach((c, i) => {
    const x = MX + (i % 3) * 4.12, y = 1.5 + Math.floor(i / 3) * 2.45;
    card(s, x, y, 3.95, 2.25, { name: "persona card" });
    s.addShape(pres.shapes.OVAL, { x: x + 0.25, y: y + 0.25, w: 0.6, h: 0.6, fill: { color: c[5] }, line: { color: c[5], width: 0 }, objectName: "persona dot" });
    text(s, c[0], x + 0.25, y + 0.25, 0.6, 0.6, { fontSize: 20, bold: true, color: "FFFFFF", align: "center", valign: "middle", fontFace: "Cambria" });
    text(s, c[1], x + 1.0, y + 0.2, 2.8, 0.4, { fontSize: 20, bold: true, fontFace: "Cambria" });
    text(s, c[2], x + 1.0, y + 0.6, 2.8, 0.3, { fontSize: 13, color: HEX.dk2 });
    text(s, c[3], x + 0.25, y + 1.2, 3.5, 0.3, { fontSize: 13, bold: true, color: c[5] });
    text(s, c[4], x + 0.25, y + 1.55, 3.5, 0.6, { fontSize: 14 });
  });
  text(s, "Each scenario slide: the screenshot on the left; situation, action, what the screen shows and the supporting metric on the right.", MX, 6.5, CW, 0.4, { fontSize: 12, color: HEX.dk2 });

  async function story(no, persona, role, tab, file, color, situation, actions, shows, tiles, notes, maxH = 5.25) {
    const sl = content(SEC[6].key, `Scenario ${no} · ${persona}: ${tab.split("·").pop().trim()}`, `7 · Scenarios · ${role}`, notes);
    await picture(sl, img(file), MX, 1.45, 7.55, maxH, { top: true });
    const x = 8.4, w = 4.33;
    pill(sl, tab, x, 1.45, Math.min(w, 0.34 + tab.length * 0.092), color, { size: 10.5 });
    label(sl, "Situation", x, 1.9, w, color, 11);
    text(sl, situation, x, 2.2, w, 0.75, { fontSize: 13 });
    label(sl, "What they do", x, 3.0, w, color, 11);
    bullets(sl, actions, x, 3.3, w, 1.0, 12, HEX.dk1, 3);
    label(sl, "What the screen shows", x, 4.35, w, color, 11);
    bullets(sl, shows, x, 4.65, w, 1.2, 12, HEX.dk1, 3);
    tiles.forEach((t, i) => stat(sl, x + i * (w / tiles.length), 5.8, w / tiles.length - 0.1, 1.1, t[0], t[1], color, 18));
    return sl;
  }

  await story(1, "Maria", "Maintenance planner", "Tab 1 · Hybrid Search", "s1_sku_search.png", MC.bm25,
    "A press is leaking. Maria needs seal kit PRT-4092-B, and the revisions -A and -C look almost identical.",
    ["Types the exact part number.", "Reads the routing line and the badges on the first hit."],
    ["Route: sku, weights sparse 2.0 / dense 0.5, detected code prt-4092-b.", "#1 is the exact part: badges Sparse #1, Dense #17, RRF #1; rrf 0.03928."],
    [["#1", "exact part first"], ["#17", "dense alone"], [f3(hy("hybrid_bm25", "exact_sku")), "SKU NDCG@10"]],
    "Maria's query is the canonical failure of dense search: the dense branch ranks the part #17 behind similar V-belts. The router gives the sparse branch weight 2.0, so RRF puts it first. rrf = 2.0/61 + 0.5/77 = 0.03928.");

  await story(2, "Dev", "Shopper", "Tab 1 · Hybrid Search", "s2_semantic_search.png", MC.dense,
    "Dev is hiking in the rain and does not know product names. He types what he needs.",
    ["Types footwear for muddy trails.", "Looks for the notice about the lexical branch."],
    ["Route: natural, weights 1.0 / 1.2.", "'No lexical matches; dense branch only': BM25 finds nothing, the zero-hit guard keeps it out.", "#1 Dravenko Trail Running Shoes Trek 6 (Dense #1 → RRF #1)."],
    [["0", "BM25 hits"], ["#1", "dense and RRF"], [f3(hy("dense", "semantic_intent")), "dense NDCG@10"]],
    "No word of the query appears in the product text, so BM25 returns nothing. This is where the zero-hit guard matters: padding the fused list with zero-score lexical rows would add noise.");

  await story(3, "Priya", "Merchandiser", "Tab 2 · Retrieval Comparator", "s3_comparator.png", MC.hybrid_bm25,
    "Priya wants evidence that hybrid is worth its cost before approving it for the catalog.",
    ["Runs Krova ultralight backpacking stove side by side.", "Looks for the 'rescued by hybrid' marks."],
    ["Three columns: BM25 only, dense only, hybrid RRF.", "Hybrid #6 and #7 are marked 'rescued': found by one branch deep in its list (Sparse #3 / Dense #11, Sparse #15 / Dense #2)."],
    [[String(FV.exact_sku.rescued_from_dense_miss), "SKU rescues"], [String(FV.semantic_intent.rescued_from_bm25_miss), "semantic rescues"], [String(FV.semantic_intent.lost_vs_dense), "semantic losses"]],
    "The comparator makes the fusion value visible per query. Across the 400-query benchmark fusion rescues 76 exact-SKU and 28 semantic queries and loses 16 semantic ones; the slide shows the trade-off honestly.", 5.3);

  await story(4, "Sam", "Search engineer", "Tab 3 · Token Inspector", "s4_token_inspector.png", MC.splade,
    "A user reports that PRT4092B works but 'PRT 4092 B' does not. Sam needs to see what the engine sees.",
    ["Pastes PRT-4092-B footwear for trails.", "Compares the tokenizer table with the SPLADE bar chart."],
    ["Tokenizer: prt-4092-b, prt4092b, prt, 4092 are all indexed; 'for' is a stop word.", "SPLADE expansion: the code becomes word-pieces (pr, 40, ##t) while trail, trails, foot, clothing are added."],
    [["4", "tokens for one code"], ["99.55%", "SPLADE sparsity"], [f1(D.splade_matrix.avg_nonzero), "non-zero terms / doc"]],
    "This tab explains the SPLADE weakness measured in the benchmark: codes are split into word-pieces, so SPLADE's exact-SKU NDCG@10 is 0.856 against BM25's 0.996.", 5.3);

  await story(5, "Ana", "Data scientist", "Tab 4 · IR Benchmark", "s5_benchmark.png", MC.hybrid_bm25_rerank,
    "Ana must justify the architecture with numbers, not anecdotes.",
    ["Opens the saved benchmark, metric set to ndcg@10.", "Reads the heat-mapped table and the grouped chart."],
    ["Best per column highlighted: BM25 on Exact SKU (0.996), BGE on Semantic (0.947), Hybrid + Reranker overall (0.972).", "Rare brand is saturated at about 1.0 for all methods."],
    [[f3(nd("hybrid_bm25_rerank", "overall")), "best overall NDCG@10"], [f3(nd("dense", "overall")), "dense alone"], ["400", "queries"]],
    "The table is the same data as eval_report.json; any metric (recall@5, recall@20, mrr@10, ndcg@10) can be selected.", 5.3);

  await story(6, "Leo", "Catalog manager", "Tab 5 · Catalog & GPU", "s6_catalog_gpu.png", MC.hybrid_splade,
    "A new thermal flask arrives. Leo wants it searchable now, on a GPU that is not already full.",
    ["Fills the ingest form: NEW-9001-X, Krova Thermal Flask.", "Presses 'Add to live indexes', then runs a test query."],
    ["Right panel: RTX 3090, FP16, VRAM allocated / reserved.", `Upsert takes about ${f1(O.ingest_ms)} ms; the next query finds the product.`],
    [[`${f1(O.ingest_ms)} ms`, "upsert"], [`${f1(O.query_after_ingest_ms)} ms`, "query after"], [`${f2(D.peak_vram_mb / 1024)} GB`, "peak VRAM"]],
    "Live ingestion updates BM25, SPLADE and the FAISS index in place under a lock; replacing an existing doc tombstones the old one.", 5.0);

  await story(7, "Leo", "Catalog manager", "Tab 6 · End-to-End Flow", "s6_flow_e_examples.png", MC.hybrid_bm25_rerank,
    "Leo wants proof that ingestion really worked and left the benchmark indexes alone.",
    ["Opens flow E in tab 6.", "Reads the three scenarios: new part, new product, revised document."],
    ["Each scenario shows PASSED, the rank after upsert, upsert ms and stale hits.", "Rollback restores 2,670 products and 0 tombstones."],
    [["3/3", "scenarios passed"], ["0", "stale hits"], [String(F.live_ingestion.stages[3].metrics.catalog_after_rollback), "after rollback"]],
    "Flow E runs on a snapshot in a temp folder and loads it back at the end, so the demonstration does not change the benchmark index.", 5.0);

  await story(8, "Leo", "Catalog manager", "Tab 6 · Overall metrics", "s7_overall.png", MC.hybrid_bm25_rerank,
    "At the end of the day Leo checks the platform scorecard before closing the ticket.",
    ["Opens the 'Overall metrics' band in tab 6.", "Reads the acceptance checks."],
    ["Quality ladder, latency per stage, build / reload / ingest numbers.", `${O.checks.filter((c) => c.passed).length} of ${O.checks.length} checks passed.`],
    [[f3(nd("hybrid_bm25_rerank", "overall")), "NDCG@10"], [`${f1(lat.total_ms)} ms`, "mean query"], [`${f2(O.reload_seconds)} s`, "reload"]],
    "The same scorecard appears in the README, generated from flows_report.json by scripts/render_readme_flows.py.", 5.0);

  // =================================================================== SECTION 8: lessons
  divider(SEC[7].key, "8", "Lessons, limits and next steps", "What the measurements say, where they stop being reliable, and what to do next.");
  s = content(SEC[7].key, "Key takeaways", "8 · Lessons and next steps", "Five messages for the audience to remember.");
  const kt = [
    ["Combine, do not choose", `Exact SKU NDCG@10: dense ${f3(hy("dense", "exact_sku"))}, BM25 ${f3(hy("bm25", "exact_sku"))}. Semantic: BM25 ${f3(hy("bm25", "semantic_intent"))}, dense ${f3(hy("dense", "semantic_intent"))}. Hybrid covers both.`, HEX.accent3],
    ["Route by query type", "A SKU regex that sets weights 2.0 / 0.5 is cheap and removes the worst dense failures.", HEX.accent1],
    ["Spend latency where it pays", `Reranker: +${f1(methodLatency.hybrid_bm25_rerank.mean - methodLatency.hybrid_bm25.mean)} ms for +${f3(hy("hybrid_bm25_rerank", "overall") - hy("hybrid_bm25", "overall"))} NDCG@10; optional per request.`, HEX.accent4],
    ["Measure every stage", "Per-stage ranks and latencies (flow C) explain failures that a single score hides.", HEX.accent2],
    ["Keep it live", `Upsert in ${f1(O.ingest_ms)} ms with no rebuild; tombstones prevent stale hits.`, HEX.accent6],
  ];
  kt.forEach((k, i) => {
    const y = 1.5 + i * 1.04;
    card(s, MX, y, CW, 0.92, { name: "takeaway row" });
    s.addShape(pres.shapes.OVAL, { x: MX + 0.2, y: y + 0.2, w: 0.52, h: 0.52, fill: { color: k[2] }, line: { color: k[2], width: 0 }, objectName: "takeaway dot" });
    text(s, String(i + 1), MX + 0.2, y + 0.2, 0.52, 0.52, { fontSize: 16, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    text(s, k[0], MX + 0.95, y, 3.3, 0.92, { fontSize: 16, bold: true, valign: "middle", fontFace: "Cambria" });
    text(s, k[1], MX + 4.35, y, CW - 4.55, 0.92, { fontSize: 13, valign: "middle", color: HEX.dk2 });
  });

  s = content(SEC[7].key, "Limitations and how much to trust the numbers", "8 · Lessons and next steps", "Be explicit about what the benchmark cannot show.");
  table(s, [["Limitation", "Effect on the numbers", "Mitigation / next step"],
    ["Synthetic catalog and template queries", "Absolute scores are optimistic; rare-brand slice saturates at ~1.0", "Evaluate on real query logs and judged relevance"],
    ["2,670 products", "Latency and FAISS Flat vs HNSW trade-offs will differ at millions of items", "Re-benchmark at 100k+ products; consider HNSW and faiss-gpu"],
    ["faiss-gpu not installed (Windows)", "All FAISS search is CPU; encoders and reranker use the GPU", "Install faiss-gpu on Linux or use WSL"],
    ["Plain RRF trails the best single index on two slices", `Hybrid (BM25) exact SKU ${f3(hy("hybrid_bm25", "exact_sku"))} < BM25 ${f3(hy("bm25", "exact_sku"))}; semantic ${f3(hy("hybrid_bm25", "semantic_intent"))} < dense ${f3(hy("dense", "semantic_intent"))}`, "Tune weights per slice; learn-to-rank fusion"],
    ["Flow C samples only 36 queries", "Stage rank rates are illustrative, not statistically tight", "400-query benchmark in flow D is the reference"],
    ["Single machine, warm caches", "Latencies exclude network, cold model load and concurrency", "Load-test the API under concurrent traffic"]],
    [3.3, 4.8, 4.03], MX, 1.55, { fontSize: 12, rowH: 0.72 });

  s = content(SEC[7].key, "Recommended next steps", "8 · Lessons and next steps", "Ordered by expected value for the effort.");
  const nxt = [
    ["1", "Validate on real traffic", "Replay production queries, collect relevance judgments, re-run flow D.", "Short"],
    ["2", "Tune fusion per slice", "Search weights (sparse/dense) and k; add a learned ranker on top of RRF features.", "Short"],
    ["3", "Fine-tune the dense model", "Train BGE on sibling-revision hard negatives to close the exact-SKU gap.", "Medium"],
    ["4", "Scale the index", "Switch to HNSW or faiss-gpu beyond ~100k products; shard by category.", "Medium"],
    ["5", "Harden operations", "Concurrency load test, health alerts on GPU memory, scheduled re-evaluation in CI.", "Medium"],
  ];
  table(s, [["#", "Action", "What", "Effort"], ...nxt.map((r) => [{ text: r[0], options: { align: "center", bold: true, color: HEX.accent1 } }, { text: r[1], options: { bold: true } }, r[2], { text: r[3], options: { align: "center" } }])], [0.6, 3.3, 7.2, 1.03], MX, 1.55, { fontSize: 13, rowH: 0.78, boldFirst: false });

  // closing
  begin("Closing");
  s = pres.addSlide({ masterName: "DARK", sectionTitle: "Closing" });
  s.addText("Thank you", { x: MX, y: 1.4, w: CW, h: 1.1, fontSize: 54, bold: true, color: "FFFFFF", fontFace: "Cambria", margin: 0, isTextBox: true });
  s.addText("Hybrid retrieval answers both kinds of question: the part number and the paraphrase.", { x: MX, y: 2.6, w: 11, h: 0.9, fontSize: 22, color: "CBD5E1", margin: 0, valign: "top", isTextBox: true });
  [[f3(hy("hybrid_bm25_rerank", "overall")), "NDCG@10"], [`${f1(lat.total_ms)} ms`, "mean query"], [`${f1(O.ingest_ms)} ms`, "to ingest"], ["5 flows", "all checks passed"]].forEach((t, i) => stat(s, MX + i * 3.07, 4.0, 2.9, 1.4, t[0], t[1], ["6EE7B7", "93C5FD", "FCD34D", "F9A8D4"][i], 30, true));
  s.addText("Appendix and glossary follow.", { x: MX, y: 6.0, w: CW, h: 0.4, fontSize: 14, color: "94A3B8", margin: 0, isTextBox: true });

  // =================================================================== APPENDIX
  divider(SEC[8].key, "A", "Appendix", "Configuration, API reference, Streamlit map, dataset, full metric tables, tests and acceptance checks, environment, edge cases and the screenshot gallery.");

  s = content(SEC[8].key, "A1 · Configuration (config/settings.yaml)", "Appendix", "Every value can be overridden by an environment variable HYBRID_<SECTION>__<KEY>.");
  const cfg = D.settings;
  table(s, [["Section", "Key", "Value", "Meaning"],
    ["models", "splade", cfg.models.splade, "Learned sparse encoder"],
    ["models", "dense", cfg.models.dense, "Bi-encoder for the FAISS index"],
    ["models", "reranker", cfg.models.reranker, "Cross-encoder reranker"],
    ["models", "batch sizes", `dense ${cfg.models.dense_batch_size} · splade ${cfg.models.splade_batch_size} · rerank ${cfg.models.rerank_batch_size}`, "Halved automatically on out-of-memory"],
    ["models", "max_doc_len / fp16", `${cfg.models.max_doc_len} / ${cfg.models.fp16}`, "Token limit; half precision on CUDA"],
    ["faiss", "index_type", `${cfg.faiss.index_type} (hnsw: M ${cfg.faiss.hnsw_m}, efC ${cfg.faiss.hnsw_ef_construction}, efS ${cfg.faiss.hnsw_ef_search})`, "Exact Flat or approximate HNSW"],
    ["rrf", "k / candidate_pool", `${cfg.rrf.k} / ${cfg.rrf.candidate_pool}`, "RRF constant; candidates per branch"],
    ["rrf", "natural weights", `sparse ${cfg.rrf.sparse_weight} · dense ${cfg.rrf.dense_weight}`, "Default for descriptive queries"],
    ["rrf", "SKU weights", `sparse ${cfg.rrf.sku_sparse_weight} · dense ${cfg.rrf.sku_dense_weight}`, "Used when the router detects a code"],
    ["rrf", "rerank_top_n", String(cfg.rrf.rerank_top_n), "Candidates sent to the cross-encoder"]],
    [1.3, 2.3, 4.7, 3.83], MX, 1.5, { fontSize: 12, rowH: 0.47, boldFirst: false });

  s = content(SEC[8].key, "A2 · REST API reference", "Appendix", "Interactive documentation is served at /apidocs (Swagger UI). Errors are JSON with a field-level message and an X-Request-ID header.");
  table(s, [["Method", "Path", "Purpose"],
    ["GET", "/api/v1/health", "Liveness, catalog size, index load seconds"],
    ["GET", "/api/v1/health/gpu  (also /health/gpu)", "Device, precision, VRAM, faiss backend"],
    ["POST", "/api/v1/index/build", "Build all indexes from the catalog file or a payload"],
    ["POST", "/api/v1/index/upsert", "Add or replace documents in the live indexes"],
    ["POST", "/api/v1/search", "Hybrid search: mode, top_k, weights, use_reranker; returns hits, routing and timings"],
    ["POST", "/api/v1/search/compare", "Sparse-only, dense-only and hybrid lists with 'rescued' flags"],
    ["POST", "/api/v1/evaluate", "Run the offline benchmark and write eval_report.json"],
    ["GET", "/api/v1/flows", "List flows A-E"],
    ["GET / POST", "/api/v1/flows/<name>  (name = flow or all)", "Run a flow and return stages, examples and metrics"]],
    [1.5, 5.3, 5.33], MX, 1.5, { fontSize: 12, rowH: 0.45, boldFirst: true });
  text(s, "Validation: blank, oversized or unknown-field requests return HTTP 400; searching before an index exists returns 503; paths outside the project are rejected.", MX, 6.35, CW, 0.5, { fontSize: 13, color: HEX.dk2 });

  s = content(SEC[8].key, "A3 · Streamlit dashboard: tab map", "Appendix", "Six tabs, all backed by the same in-process pipeline (st.cache_resource).");
  table(s, [["Tab", "Purpose", "Key controls", "Shows"],
    ["1 · Hybrid Search", "Run a query", "mode, top_k, reranker, weight sliders, presets", "Route, stage timings, hit cards with Sparse/Dense/RRF/Rerank badges"],
    ["2 · Retrieval Comparator", "Compare branches", "query, top_k", "Three columns, 'rescued by hybrid' marks"],
    ["3 · Token Inspector", "Debug tokenization", "free text", "SKU tokenizer table, SPLADE term weights"],
    ["4 · IR Benchmark", "Compare methods", "metric, reranker, max queries, Run", "Heat-mapped table, grouped chart, saved plots"],
    ["5 · Catalog & GPU", "Ingest and monitor", "ingest form, test query, refresh", "GPU telemetry, index statistics"],
    ["6 · End-to-End Flow", "Verify every flow", "Run all / run each flow", "Stages, examples, overall metrics, checks"]],
    [2.5, 2.1, 3.4, 4.13], MX, 1.5, { fontSize: 12, rowH: 0.62 });

  s = content(SEC[8].key, "A4 · Dataset and benchmark details", "Appendix", "All data is synthetic and seeded, so results are reproducible.");
  const am = F.data_generation.stages.map((x) => x.metrics);
  table(s, [["Item", "Value"],
    ["Catalog", `${n0(am[0].products)} products: ${n0(am[0].industrial_parts)} industrial, ${n0(am[0].consumer_products)} consumer; ${am[0].brands} brands (${am[0].rare_brand_share_pct}% of docs from rare brands)`],
    ["SKU formats", `${am[0].distinct_sku_formats} patterns, e.g. ${am[1].top_sku_formats}`],
    ["Hard negatives", `${am[1].sibling_groups} sibling groups × ${am[1].avg_revisions_per_group} revisions; ${n0(am[1].oem_cross_ref_codes)} OEM cross-reference codes`],
    ["Exact-SKU queries", `${am[2].exact_sku_queries}; variants ${am[2].exact_sku_variants}`],
    ["Rare-brand queries", `${am[2].rare_brand_queries}; avg ${am[2].avg_relevant_rare_brand} relevant docs`],
    ["Semantic-intent queries", `${am[2].semantic_intent_queries}; avg ${am[2].avg_relevant_semantic_intent} relevant docs; zero or little word overlap with products`],
    ["Relevance", "Graded relevance labels; Recall@5/@20, MRR@10 and NDCG@10 per slice"]],
    [3.0, 9.13], MX, 1.5, { fontSize: 12, rowH: 0.56 });

  // full metrics tables
  const mt = (metric, ttl) => [[ttl, ...["Exact SKU", "Rare brand", "Semantic", "Overall"]], ...MK.map((k) => [{ text: ML[k], options: { color: MC[k], bold: true } }, ...["exact_sku", "rare_brand", "semantic_intent", "overall"].map((q) => ({ text: f3(m(k, q, metric)), options: { align: "right" } }))])];
  s = content(SEC[8].key, "A5 · Full metric tables: NDCG@10 and MRR@10", "Appendix", "Source: outputs/metrics/eval_report.json.");
  table(s, mt("ndcg@10", "NDCG@10"), [2.3, 0.9, 0.9, 0.9, 0.9], MX, 1.55, { fontSize: 12, rowH: 0.5, boldFirst: false });
  table(s, mt("mrr@10", "MRR@10"), [2.3, 0.9, 0.9, 0.9, 0.9], 6.85, 1.55, { fontSize: 12, rowH: 0.5, boldFirst: false });
  text(s, "NDCG@10 rewards putting every relevant product near the top; MRR@10 looks only at the first relevant one.", MX, 5.3, CW, 0.5, { fontSize: 13, color: HEX.dk2 });
  s = content(SEC[8].key, "A6 · Full metric tables: Recall@5 and Recall@20", "Appendix", "Source: outputs/metrics/eval_report.json.");
  table(s, mt("recall@5", "Recall@5"), [2.3, 0.9, 0.9, 0.9, 0.9], MX, 1.55, { fontSize: 12, rowH: 0.5, boldFirst: false });
  table(s, mt("recall@20", "Recall@20"), [2.3, 0.9, 0.9, 0.9, 0.9], 6.85, 1.55, { fontSize: 12, rowH: 0.5, boldFirst: false });
  text(s, "Recall@k = share of relevant products that appear in the first k results (semantic queries have about 15 relevant products, so Recall@5 is capped well below 1).", MX, 5.3, CW, 0.6, { fontSize: 13, color: HEX.dk2 });

  s = content(SEC[8].key, "A7 · Latency detail", "Appendix", "102 benchmark queries, warm, per-branch and end-to-end.");
  const lb = D.latency_ms;
  table(s, [["Measurement", "Mean ms", "p95 ms"],
    ["BM25 retrieve", f2(lb.branches.bm25.mean), f2(lb.branches.bm25.p95)],
    ["SPLADE retrieve (GPU encode + sparse dot)", f2(lb.branches.splade.mean), f2(lb.branches.splade.p95)],
    ["Dense retrieve (GPU encode + FAISS)", f2(lb.branches.dense.mean), f2(lb.branches.dense.p95)],
    ["Reranker, 30 documents", f2(lb.branches.reranker_30docs.mean), f2(lb.branches.reranker_30docs.p95)],
    ["End to end · Hybrid (BM25)", f2(lb.end_to_end.hybrid_bm25.mean), f2(lb.end_to_end.hybrid_bm25.p95)],
    ["End to end · Hybrid (SPLADE)", f2(lb.end_to_end.hybrid_splade.mean), f2(lb.end_to_end.hybrid_splade.p95)],
    ["End to end · Hybrid + reranker", f2(lb.end_to_end.hybrid_bm25_rerank.mean), f2(lb.end_to_end.hybrid_bm25_rerank.p95)],
    ["FAISS Flat search (2,670 × 1024)", f2(D.faiss.flat.search_ms.mean), f2(D.faiss.flat.search_ms.p95)],
    ["FAISS HNSW search", f2(D.faiss.hnsw.search_ms.mean), f2(D.faiss.hnsw.search_ms.p95)]],
    [6.5, 2.5, 2.5], MX, 1.5, { fontSize: 12, rowH: 0.44, boldFirst: false });
  text(s, "Numbers vary a little from run to run and rise when the machine is busy; the capture script runs flows on an idle machine before it opens the browser.", MX, 6.5, CW, 0.4, { fontSize: 12, color: HEX.dk2 });

  s = content(SEC[8].key, "A8 · Tests and acceptance checks", "Appendix", "33 automated tests run without GPU or model downloads (fake encoders); acceptance checks come from the flows report.");
  table(s, [["Test file", "Tests", "Covers"], ["test_tokenizer.py", "7", "SKU tokens, hyphen/strip variants, stop words"], ["test_fusion.py", "5", "RRF maths, zero-hit guard, router, manual weights"], ["test_api.py", "15", "Every endpoint, validation, JSON errors, upsert-then-search, 503 before build"], ["test_flows.py", "6", "Flows A-E structure, examples, rollback"]], [3.0, 1.0, 3.6], MX, 1.5, { fontSize: 12, rowH: 0.52 });
  label(s, "Acceptance checks (flows report)", 8.5, 1.5, 4.3, HEX.accent3);
  O.checks.forEach((c, i) => {
    const y = 1.85 + i * 0.5;
    s.addShape(pres.shapes.OVAL, { x: 8.5, y: y + 0.05, w: 0.3, h: 0.3, fill: { color: c.passed ? "059669" : "DC2626" }, line: { color: "FFFFFF", width: 0 }, objectName: "check dot" });
    text(s, c.passed ? "✓" : "✗", 8.5, y + 0.05, 0.3, 0.3, { fontSize: 12, bold: true, color: "FFFFFF", align: "center", valign: "middle" });
    text(s, c.check, 8.95, y, 3.8, 0.4, { fontSize: 11, valign: "middle" });
  });
  text(s, "Last full run: pytest 33 passed; scripts/run_e2e.py ALL CHECKS PASSED with the flat index and with HNSW.", MX, 4.7, 7.6, 0.8, { fontSize: 13, color: HEX.dk2 });

  s = content(SEC[8].key, "A9 · Environment and how to reproduce", "Appendix", "Commands are run from the repository root.");
  card(s, MX, 1.5, 6.0, 4.0, { name: "env card" });
  label(s, "Environment used for every number", MX + 0.25, 1.65, 5.5, HEX.accent1, 11);
  bullets(s, [`GPU: ${D.gpu.device_name}, ${n0(D.gpu.vram_total_mb / 1024)} GB, compute capability ${D.gpu.compute_capability}`, `torch ${D.gpu.torch_version}, CUDA ${D.gpu.cuda_version}, precision ${D.gpu.precision}`, "Python 3.12, Windows 11", `FAISS: ${D.faiss.backend} (faiss-gpu not available)`, `Catalog ${n0(D.catalog)} docs, ${D.eval.n_queries} queries`, `Peak VRAM ${f2(D.peak_vram_mb / 1024)} GB`], MX + 0.25, 2.0, 5.5, 4.5, 13);
  card(s, MX + 6.15, 1.5, 5.98, 4.0, { name: "cmd card" });
  label(s, "Reproduce", MX + 6.4, 1.65, 5.5, HEX.accent1, 11);
  text(s, ["pip install -r requirements.txt", "python scripts/run_e2e.py", "pytest -q", "python -m api.app", "streamlit run ui/streamlit_app.py", "python scripts/capture_screenshots.py", "python scripts/render_readme_flows.py", "python presentation/collect_metrics.py", "node presentation/build_deck.js"].join("\n"), MX + 6.4, 2.0, 5.5, 3.2, { fontSize: 13, fontFace: "Courier New", color: HEX.dk1 });
  text(s, "run_e2e.py: generate → build → evaluate → exercise every endpoint → flows. First run downloads about 3 GB of model weights.", MX + 6.4, 4.75, 5.5, 0.7, { fontSize: 12, color: HEX.dk2 });

  s = content(SEC[8].key, "A10 · Edge cases and fallback paths", "Appendix", "Each degraded path is covered by a test or by the end-to-end runner.");
  table(s, [["Situation", "Behaviour"],
    ["Query has no lexical match", "Zero-hit guard: sparse branch contributes nothing; dense carries the result"],
    ["Empty or oversized query / unknown field", "HTTP 400 with the offending field"],
    ["Search before any index exists", "HTTP 503 with a message to build first"],
    ["CUDA out of memory while encoding", "Batch size is halved and the batch retried"],
    ["No CUDA", "CPU and FP32; same results, slower"],
    ["faiss-gpu missing", "faiss-cpu index; reported in /health/gpu"],
    ["Reranker cannot load", "RRF order returned with a warning"],
    ["Single-document catalog", "Build succeeds; search returns the one document"],
    ["Document replaced via upsert", "Old slot is tombstoned in all three indexes; no stale hits"],
    ["Build path outside the project", "Rejected with HTTP 400"]],
    [4.2, 7.93], MX, 1.5, { fontSize: 12, rowH: 0.48 });

  s = content(SEC[8].key, "A11 · Repository map", "Appendix", "The folder is the repository root of this sub-project.");
  const repo = [["api/", "Flask app, Pydantic schemas"], ["config/", "settings.yaml"], ["data/", "catalog + query generator and outputs"], ["src/", "tokenizer, retrievers, fusion, reranker, pipeline, evaluator, flows, gpu_utils"], ["ui/", "Streamlit dashboard"], ["scripts/", "run_e2e, capture_screenshots, render_readme_flows"], ["tests/", "33 tests with fake encoders"], ["outputs/", "indexes (ignored), metrics, plots, screenshots, logs"], ["presentation/", "this deck: build scripts, data snapshot, PPTX and PDF"]];
  table(s, [["Path", "Contents"], ...repo.map((r) => [{ text: r[0], options: { fontFace: "Courier New", bold: true } }, r[1]])], [2.6, 9.53], MX, 1.5, { fontSize: 13, rowH: 0.5, boldFirst: false });

  s = content(SEC[8].key, "A12 · Screenshot gallery: Swagger and the Flow C tab", "Appendix", "Full-size captures are in outputs/screenshots/.");
  await picture(s, img("swagger.png"), MX, 1.5, 6.0, 4.6, { top: true });
  await picture(s, img("s7_flow_c.png"), MX + 6.5, 1.5, 5.6, 5.3, { top: true });
  text(s, "Swagger UI at /apidocs", MX, 6.2, 6, 0.4, { fontSize: 12, color: HEX.dk2 });

  // =================================================================== GLOSSARY
  divider(SEC[9].key, "G", "Glossary", "Abbreviations first, then the domain and retrieval terms that matter most, with a one-line definition and where they appear in this system.");
  const abbr = [
    ["API", "Application Programming Interface", "How programs call the search service (REST over HTTP)"],
    ["BGE", "BAAI General Embedding", "Family of embedding / reranker models used here"],
    ["BM25", "Best Matching 25", "Classic keyword-ranking formula (Okapi BM25)"],
    ["CLS", "Classification token", "Special token whose vector is used as the text embedding"],
    ["CPU / GPU", "Central / Graphics Processing Unit", "General vs parallel hardware; GPU runs the neural models"],
    ["CSR", "Compressed Sparse Row", "Memory-compact storage for the SPLADE matrix"],
    ["CUDA", "Compute Unified Device Architecture", "NVIDIA's GPU programming platform"],
    ["FAISS", "Facebook AI Similarity Search", "Library for fast vector nearest-neighbour search"],
    ["FP16 / FP32", "16 / 32-bit floating point", "Half precision halves memory and speeds up GPU maths"],
    ["HNSW", "Hierarchical Navigable Small World", "Graph index for approximate nearest neighbours"],
    ["IR", "Information Retrieval", "The field of finding relevant items for a query"],
    ["MLM", "Masked Language Model", "BERT head SPLADE uses to score vocabulary terms"],
    ["MRR", "Mean Reciprocal Rank", "Average of 1/rank of the first relevant result"],
    ["NDCG", "Normalised Discounted Cumulative Gain", "Rank-aware quality score between 0 and 1"],
    ["OEM", "Original Equipment Manufacturer", "Maker whose part code other products cross-reference"],
    ["OOM", "Out Of Memory", "GPU memory exhausted; triggers batch halving"],
    ["RRF", "Reciprocal Rank Fusion", "Merges ranked lists using only the ranks"],
    ["SKU", "Stock Keeping Unit", "Unique product / part identifier"],
    ["SPLADE", "SParse Lexical AnD Expansion", "Learned sparse retrieval model"],
    ["VRAM", "Video RAM", "Memory on the GPU"],
  ];
  [[abbr.slice(0, 10), "Abbreviations (1 of 2)"], [abbr.slice(10), "Abbreviations (2 of 2)"]].forEach(([rows, ttl]) => {
    const sl = content(SEC[9].key, ttl, "Glossary", "Alphabetical.");
    table(sl, [["Abbreviation", "Expansion", "Meaning in this project"], ...rows.map((r) => [{ text: r[0], options: { bold: true, color: HEX.accent1 } }, r[1], r[2]])], [1.9, 4.0, 6.23], MX, 1.5, { fontSize: 13, rowH: 0.46, boldFirst: false });
  });

  const terms = [
    ["SKU / part number", "Domain", "The unique code that identifies one product or part, for example PRT-4092-B. Buyers type it exactly, often with different punctuation."],
    ["Sibling revisions", "Domain", "Variants of one part that differ by a suffix (-A, -B, -C). Their text is nearly identical, which is why dense search confuses them."],
    ["OEM cross-reference", "Domain", "A manufacturer's code that several catalog entries share; a second way to find the same part."],
    ["Rare brand", "Domain", "A brand with very few products and no web presence; models have not seen its name, so exact token matching is the safest route."],
    ["Lexical (sparse) search", "Retrieval", "Matches the words typed against the words stored. Fast and exact, blind to meaning."],
    ["Semantic (dense) search", "Retrieval", "Matches meaning by comparing embedding vectors. Understands paraphrase, blurs near-identical codes."],
    ["Embedding", "Retrieval", "A list of numbers (here 1024) that represents the meaning of a text; similar meaning gives nearby vectors."],
    ["Bi-encoder", "Retrieval", "Encodes query and document separately, so documents can be pre-computed (BGE). Fast, less precise."],
    ["Cross-encoder (reranker)", "Retrieval", "Reads query and document together and outputs a relevance score. Slower, more precise; used on the top 30 only."],
    ["Learned sparse (SPLADE)", "Retrieval", "A neural model that produces a sparse bag of words including expansions, searchable like BM25."],
    ["Hybrid search", "Retrieval", "Running lexical and semantic retrieval together and fusing the results."],
    ["Reciprocal Rank Fusion", "Retrieval", "Score(d) = Σ weight / (k + rank). Uses ranks, not scores, so no calibration between methods is needed."],
    ["Zero-hit guard", "System", "A document the lexical branch scored 0 gets no lexical rank and no lexical contribution to the fused score."],
    ["Query router", "System", "Detects code-like queries and sets the branch weights (SKU: sparse 2.0 / dense 0.5)."],
    ["Hard negative", "System", "A wrong product that looks very similar to the right one; used to test whether a model really discriminates."],
    ["Upsert", "System", "Insert a new document or replace an existing one in the live index."],
    ["Tombstone", "System", "A marker that retires a replaced document so it is never returned again, without rebuilding the index."],
    ["Candidate pool", "System", "The number of results each branch contributes to fusion (100)."],
    ["Recall@k", "Metric", "Share of relevant products that appear in the first k results."],
    ["MRR@10", "Metric", "Average of 1 / rank of the first relevant product within the top 10."],
    ["NDCG@10", "Metric", "Rank-aware score that rewards relevant products near the top; 1.0 is a perfect list."],
    ["Top-1 / top-10 rate", "Metric", "Share of queries whose relevant product ranks first / within ten."],
    ["Miss@20", "Metric", "Share of queries with no relevant product in the first 20 results."],
    ["Slice", "Metric", "A subset of benchmark queries: exact SKU, rare brand, semantic intent."],
  ];
  const kc = { Domain: HEX.accent2, Retrieval: HEX.accent1, System: HEX.accent3, Metric: HEX.accent5 };
  const per = 6;
  for (let p = 0; p * per < terms.length; p++) {
    const sl = content(SEC[9].key, `Key terms (${p + 1} of ${Math.ceil(terms.length / per)})`, "Glossary", "Definitions at a high level; categories are Domain, Retrieval, System and Metric.");
    table(sl, [["Term", "Type", "High-level definition"], ...terms.slice(p * per, p * per + per).map((r) => [{ text: r[0], options: { bold: true } }, { text: r[1], options: { bold: true, color: kc[r[1]] } }, r[2]])], [2.7, 1.3, 8.13], MX, 1.5, { fontSize: 13, rowH: 0.72, boldFirst: false });
  }
};
