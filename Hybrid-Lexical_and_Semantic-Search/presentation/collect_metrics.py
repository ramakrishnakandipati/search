"""Collect every number used in the deck into presentation/data/deck_data.json (needs the built index + a GPU).

    python presentation/collect_metrics.py
Reads: outputs/metrics/eval_report.json, outputs/metrics/flows_report.json, outputs/screenshots/*.png, config/settings.yaml
Measures (fresh, on this machine): model sizes, throughput, per-query latency, index sizes, FAISS Flat vs HNSW,
and per-query win/loss counts for all six retrieval methods over the full 400-query benchmark.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_settings  # noqa: E402
from src.dense_retriever import FaissIndexManager  # noqa: E402
from src.evaluator import Evaluator, load_queries  # noqa: E402
from src.gpu_utils import gpu_info  # noqa: E402
from src.pipeline import HybridSearchPipeline  # noqa: E402

OUT = ROOT / "presentation" / "data" / "deck_data.json"
SLICES = ("exact_sku", "rare_brand", "semantic_intent")


def lat(vals):
    vals = sorted(vals)
    return {"mean": round(statistics.fmean(vals), 2), "p95": round(vals[min(len(vals) - 1, int(0.95 * (len(vals) - 1) + 0.5))], 2)}


def timed(fn, n_warm=3, items=()):
    for it in list(items)[:n_warm]:
        fn(it)
    out = []
    for it in items:
        t0 = time.perf_counter()
        fn(it)
        out.append((time.perf_counter() - t0) * 1000)
    return lat(out)


def first_rank(ids, rel):
    for r, d in enumerate(ids, start=1):
        if rel.get(d, 0) > 0:
            return r
    return None


def main() -> None:
    settings = load_settings()
    pipe = HybridSearchPipeline(settings)
    pipe.load()
    qs = load_queries(settings.paths.abs("queries"))
    texts = pipe._texts
    data: dict = {"gpu": gpu_info(settings.models.fp16), "catalog": len(pipe.docs)}

    # ---- sample of queries for latency (every n-th per slice)
    sample = []
    for sl in SLICES:
        s = [q for q in qs if q["slice"] == sl]
        sample += s[::max(1, len(s) // 34)][:34]
    sq = [q["query"] for q in sample]

    # ---- model facts ------------------------------------------------------------------------------
    pipe.splade._ensure_model()
    pipe.dense.encoder._ensure_model()
    pipe.reranker._ensure_model()

    def facts(model):
        n = sum(p.numel() for p in model.parameters())
        mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
        return {"params_m": round(n / 1e6, 1), "weights_mb_fp16": round(mb, 0)}

    models = {"splade": facts(pipe.splade._model), "dense": facts(pipe.dense.encoder._model),
              "reranker": facts(pipe.reranker._model)}
    models["splade"]["vocab_dim"] = int(pipe.splade.vocab_size)
    models["dense"]["embedding_dim"] = int(pipe.dense.encoder.dim)

    # ---- throughput (documents/second) ---------------------------------------------------------------
    batch = texts[:512]
    pipe.splade.encode_dense(batch[:32])
    t0 = time.perf_counter(); pipe.splade.encode_dense(batch); t_sp = time.perf_counter() - t0
    pipe.dense.encoder.encode_documents(batch[:32])
    t0 = time.perf_counter(); pipe.dense.encoder.encode_documents(batch); t_de = time.perf_counter() - t0
    t0 = time.perf_counter(); pipe.bm25.build(texts); t_bm = time.perf_counter() - t0
    models["bm25"] = {"params_m": 0, "weights_mb_fp16": 0}
    models["splade"]["docs_per_s"] = round(512 / t_sp, 0)
    models["dense"]["docs_per_s"] = round(512 / t_de, 0)
    models["bm25"]["docs_per_s"] = round(len(texts) / t_bm, 0)

    # ---- per-query latency, each branch alone (sequential, warm) ---------------------------------------------
    lat_models = {
        "bm25": timed(lambda q: pipe.bm25.search(q, 100), items=sq),
        "splade": timed(lambda q: pipe.splade.search(q, 100), items=sq),
        "dense": timed(lambda q: pipe.dense.search(q, 100), items=sq),
    }
    pairs = [(q["query"], [texts[i] for i in range(30)]) for q in sample[:20]]
    lat_models["reranker_30docs"] = timed(lambda p: pipe.reranker.score(p[0], p[1]), items=pairs)
    e2e = {}
    for mode in ("bm25", "splade"):
        e2e[f"hybrid_{mode}"] = lat([pipe.search(q, top_k=10, sparse_mode=mode)["timings"]["total_ms"] for q in sq])
    e2e["hybrid_bm25_rerank"] = lat([pipe.search(q, top_k=10, use_reranker=True)["timings"]["total_ms"] for q in sq])
    data["latency_ms"] = {"branches": lat_models, "end_to_end": e2e, "queries": len(sq)}

    # ---- index sizes ----------------------------------------------------------------------------------------
    d = pipe.index_dir
    sz = lambda n: round((d / n).stat().st_size / 2**20, 2)  # noqa: E731
    data["index_mb"] = {"bm25": sz("bm25_tokens.json"), "splade": sz("splade_csr.npz"), "dense": sz("dense.faiss"),
                        "catalog": sz("catalog.jsonl")}
    m = pipe.splade.matrix
    data["splade_matrix"] = {"avg_nonzero": round(m.nnz / m.shape[0], 1), "sparsity_pct": round(100 * (1 - m.nnz / (m.shape[0] * m.shape[1])), 2)}
    data["models"] = models

    # ---- FAISS flat vs HNSW -----------------------------------------------------------------------------------
    flat = pipe.dense.faiss_index
    vecs = flat.index.reconstruct_n(0, flat.index.ntotal)
    qv = np.concatenate([pipe.dense.encoder.encode_query(q) for q in sq])
    from src.config import FaissConfig
    hn = FaissIndexManager(FaissConfig(index_type="hnsw", hnsw_m=32, hnsw_ef_construction=200, hnsw_ef_search=128, use_gpu=False), vecs.shape[1])
    t0 = time.perf_counter(); hn.add(vecs); hnsw_build = time.perf_counter() - t0
    fl = FaissIndexManager(FaissConfig(index_type="flat", use_gpu=False), vecs.shape[1])
    t0 = time.perf_counter(); fl.add(vecs); flat_build = time.perf_counter() - t0
    def per_q(mgr):
        out = []
        for i in range(len(qv)):
            t0 = time.perf_counter(); mgr.search(qv[i:i + 1], 100); out.append((time.perf_counter() - t0) * 1000)
        return lat(out)
    overlap = []
    for i in range(len(qv)):
        a = {x for x, _ in fl.search(qv[i:i + 1], 10)}; b = {x for x, _ in hn.search(qv[i:i + 1], 10)}
        overlap.append(len(a & b) / 10)
    data["faiss"] = {"vectors": int(vecs.shape[0]), "dim": int(vecs.shape[1]),
                     "flat": {"build_ms": round(flat_build * 1000, 1), "search_ms": per_q(fl), "exact": True},
                     "hnsw": {"build_ms": round(hnsw_build * 1000, 1), "search_ms": per_q(hn), "recall_vs_flat_at_10": round(statistics.fmean(overlap), 3)},
                     "backend": flat.backend}

    # ---- per-query rankings for all six methods over the full benchmark ------------------------------------------------
    ev = Evaluator(pipe)
    methods = ["bm25", "splade", "dense", "hybrid_bm25", "hybrid_splade", "hybrid_bm25_rerank"]
    ranks = {m: {sl: [] for sl in SLICES} for m in methods}
    t0 = time.perf_counter()
    for q in qs:
        r = ev._rank_all(q["query"], with_rerank=True, with_splade=True)
        for m in methods:
            ranks[m][q["slice"]].append(first_rank(r.get(m, []), q["relevant"]))
    data["rank_eval_seconds"] = round(time.perf_counter() - t0, 1)
    summ = {}
    for m in methods:
        summ[m] = {}
        for sl in SLICES:
            rs = ranks[m][sl]
            n = len(rs)
            summ[m][sl] = {"n": n, "top1_pct": round(100 * sum(1 for r in rs if r == 1) / n, 1),
                           "top10_pct": round(100 * sum(1 for r in rs if r and r <= 10) / n, 1),
                           "miss20_pct": round(100 * sum(1 for r in rs if not r or r > 20) / n, 1)}
    data["success"] = summ
    resc = {}
    for sl in SLICES:
        h, b, de = ranks["hybrid_bm25"][sl], ranks["bm25"][sl], ranks["dense"][sl]
        ok = lambda r: bool(r and r <= 10)  # noqa: E731
        resc[sl] = {"n": len(h),
                    "rescued_from_dense_miss": sum(1 for x, y in zip(h, de) if ok(x) and not ok(y)),
                    "rescued_from_bm25_miss": sum(1 for x, y in zip(h, b) if ok(x) and not ok(y)),
                    "lost_vs_bm25": sum(1 for x, y in zip(h, b) if ok(y) and not ok(x)),
                    "lost_vs_dense": sum(1 for x, y in zip(h, de) if ok(y) and not ok(x)),
                    "both_branches_miss": sum(1 for y, z in zip(b, de) if not ok(y) and not ok(z))}
    data["fusion_value"] = resc
    data["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 0) if torch.cuda.is_available() else 0

    # ---- reports + settings ---------------------------------------------------------------------------------------
    data["eval"] = json.loads((ROOT / "outputs/metrics/eval_report.json").read_text(encoding="utf-8"))
    data["flows"] = json.loads((ROOT / "outputs/metrics/flows_report.json").read_text(encoding="utf-8"))
    data["samples"] = json.loads((ROOT / "outputs/screenshots/sample_api_responses.json").read_text(encoding="utf-8"))
    data["settings"] = {"rrf": vars(settings.rrf), "faiss": vars(settings.faiss), "models": vars(settings.models)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    print("wrote", OUT, f"({OUT.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
