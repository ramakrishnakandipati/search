"""Measure the alternative models behind each stage on the same eval queries -> outputs/metrics/model_comparison.json.

Cross-encoders (re-rank the same RRF top-20), bi-encoders (dense-only and hybrid), and Qwen3 vs its offline fallback
(query rewrite, LLM-as-a-Judge)."""
import gc, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, torch
from src.config import Paths
from src.data_generator import load_dataset
from src.evaluation.benchmark import business_weight
from src.evaluation.llm_judge import judge
from src.evaluation.metrics import mrr_at_k, ndcg_at_k, percentiles, recall_at_k
from src.flows import _compose, _m, _mean, _run_query
from src.indexing.dense_index import DenseEncoder, DenseIndex
from src.llm_client import LocalLLM
from src.pipeline import SearchEngine
from src.reranking.cross_encoder import CrossEncoder
from src.retrieval.fusion import rrf_fuse

CES = ["BAAI/bge-reranker-v2-m3", "BAAI/bge-reranker-large", "cross-encoder/ms-marco-MiniLM-L-6-v2"]
BES = ["BAAI/bge-large-en-v1.5", "BAAI/bge-small-en-v1.5"]
nparams = lambda m: sum(p.numel() for p in m.parameters()) / 1e6


def by_type(rows, qs):
    return {t: _mean([r for r, q in zip(rows, qs) if q["type"] == t]) for t in sorted({q["type"] for q in qs})}


def main():
    P = Paths(); eng = SearchEngine.load(P); _, qs = load_dataset(P); w = business_weight(eng.docs); out = {}
    for q in qs[:3]: _run_query(eng, q)
    # ---------------- cross-encoders on identical candidates
    cand = []
    for q in qs:
        r = eng._run(q["query"], 100, 20, 60, q["filters"], False, False, False, False, do_ce=False)
        cand.append(([d for d, _ in r["fused"]], [c["doc_id"] for c in r["cands"]]))
    rrf_rows = [_m(f, q["rels"], w) for (f, _), q in zip(cand, qs)]
    out["cross_encoders"] = {"RRF only (no re-rank)": {"overall": _mean(rrf_rows), "by_type": by_type(rrf_rows, qs), "p50_ms_20_pairs": 0.0, "params_m": 0, "vram_gb": 0}}
    for name in CES:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        try:
            ce = CrossEncoder(name)
            assert ce.name == name, f"fell back to {ce.name}"
        except Exception as e:
            out["cross_encoders"][name] = {"error": str(e)[:200]}; continue
        for q, (f, ids) in list(zip(qs, cand))[:3]: ce.score(q["query"], [eng.docs.at[d, "text"] for d in ids])
        rows, ts = [], []
        for q, (f, ids) in zip(qs, cand):
            docs = [eng.docs.at[d, "text"] for d in ids]; t = time.perf_counter(); sc = ce.score(q["query"], docs); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1e3)
            rows.append(_m(_compose([ids[i] for i in np.argsort(-sc)], f), q["rels"], w))
        out["cross_encoders"][name] = {"overall": _mean(rows), "by_type": by_type(rows, qs), "p50_ms_20_pairs": percentiles(ts)["p50"], "p95_ms_20_pairs": percentiles(ts)["p95"],
                                       "params_m": nparams(ce.model), "vram_gb": (torch.cuda.max_memory_allocated() - base) / 2**30}
        del ce; gc.collect(); torch.cuda.empty_cache()
    # ---------------- bi-encoders (dense-only and hybrid with BM25)
    out["bi_encoders"] = {}
    texts = eng.docs["text"].tolist()
    for name in BES:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
        enc = DenseEncoder(name); t = time.perf_counter(); emb = enc.encode(texts); build_s = time.perf_counter() - t
        idx = DenseIndex().build(emb); enc.encode(["warm"], is_query=True)
        dn, hy, ts = [], [], []
        for q in qs:
            allow = eng.retriever.allow_mask(q["filters"]); t = time.perf_counter()
            hits = idx.search(enc.encode([q["query"]], is_query=True)[0], 100, allow); ts.append((time.perf_counter() - t) * 1e3)
            d = [x for x, _ in hits]; b = [x for x, _ in eng.retriever.bm25.search(q["query"], 100, allow)]
            dn.append(_m(d, q["rels"], w)); hy.append(_m([x for x, _ in rrf_fuse([b, d], 60)], q["rels"], w))
        out["bi_encoders"][name] = {"dense_only": _mean(dn), "hybrid_rrf": _mean(hy), "dense_by_type": by_type(dn, qs), "hybrid_by_type": by_type(hy, qs), "dim": int(emb.shape[1]),
                                    "params_m": nparams(enc.model), "query_p50_ms": percentiles(ts)["p50"], "index_build_s": build_s, "vram_gb": (torch.cuda.max_memory_allocated() - base) / 2**30}
        del enc, idx; gc.collect(); torch.cuda.empty_cache()
    # ---------------- Qwen3 vs offline fallback
    mock = LocalLLM(force_mock=True); live = eng.llm; sub = [q for q in qs if q["type"] == "semantic"][:20]
    eng.llm = mock; ex = [_run_query(eng, q, expand=True) for q in sub]; eng.llm = live
    bs = [_run_query(eng, q) for q in sub]
    f = lambda os_: _mean([_m(o["ce"], q["rels"], w) for o, q in zip(os_, sub)])
    out["query_rewrite_offline_fallback"] = {"baseline": f(bs), "synonym_map_fallback": f(ex), "changed_share": float(np.mean([o["q_ret"] != q["query"] for o, q in zip(ex, sub)])),
                                             "rewrite_p50_ms": percentiles([o["T"].get("llm_rewrite_ms", 0) for o in ex])["p50"]}
    res = {"hybrid_rrf": [], "hybrid_ce": []}
    for q in qs[:12]:
        o = _run_query(eng, q)
        for n, k in (("hybrid_rrf", "rrf"), ("hybrid_ce", "ce")):
            items = [{"doc_id": d, "title": eng.docs.at[d, "title"], "sku": eng.docs.at[d, "sku"], "price": float(eng.docs.at[d, "price"])} for d in o[k][:5]]
            j = judge(q["query"], items, mock, P, log=False)
            res[n].append({"judge_mean_grade": j["mean_grade"], "agreement": float(np.mean([(g["grade"] >= 2) == (q["rels"].get(it["doc_id"], 0) >= 2) for g, it in zip(j["grades"], items)]))})
    out["judge_offline_fallback"] = {n: _mean(v) for n, v in res.items()}
    P.write_json(P.metrics / "model_comparison.json", out)
    for n, v in out["cross_encoders"].items(): print(n, {k: round(x, 3) for k, x in v.get("overall", {}).items() if k in ("ndcg@10", "mrr@10")}, round(v.get("p50_ms_20_pairs", 0), 1), "ms", round(v.get("params_m", 0)), "M")
    for n, v in out["bi_encoders"].items(): print(n, round(v["dense_only"]["ndcg@10"], 3), round(v["hybrid_rrf"]["ndcg@10"], 3), round(v["query_p50_ms"], 1), "ms")
    print(out["query_rewrite_offline_fallback"], out["judge_offline_fallback"])


if __name__ == "__main__":
    main()
