/* Convenient accessors over data/deck_data.json (produced by collect_metrics.py). */
module.exports = function derive(D) {
  const E = D.eval.metrics;
  const F = D.flows.flows;
  const O = D.flows.overall;
  const SL = ["exact_sku", "rare_brand", "semantic_intent", "overall"];
  const SLL = { exact_sku: "Exact SKU", rare_brand: "Rare brand", semantic_intent: "Semantic intent", overall: "Overall" };
  const m = (method, slice, metric) => E[method][slice][metric];
  const nd = (method, slice) => m(method, slice, "ndcg@10");
  const stg = (flow, i) => F[flow].stages[i].metrics;
  const lat = O.latency_ms; // per-stage means from flows (production-shaped, top-30 reranked)
  const noRerank = Math.round((lat.total_ms - lat.rerank_ms) * 10) / 10;
  const L = D.latency_ms;
  const methodLatency = {
    bm25: L.branches.bm25, splade: L.branches.splade, dense: L.branches.dense,
    hybrid_bm25: L.end_to_end.hybrid_bm25, hybrid_splade: L.end_to_end.hybrid_splade, hybrid_bm25_rerank: L.end_to_end.hybrid_bm25_rerank,
  };
  const ing = F.live_ingestion.stages[1].metrics;
  return { D, E, F, O, SL, SLL, m, nd, stg, lat, noRerank, L, methodLatency, ing, S: D.success, FV: D.fusion_value, MD: D.models };
};
