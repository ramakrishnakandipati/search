"""Unified end-to-end orchestrator."""
from __future__ import annotations

import json
import shutil
import threading
import time

import numpy as np

from config.settings import get_settings
from src import data_generator as dg
from src import evaluator, llm_enricher, visualizer
from src.embeddings import BGEEncoder, resolve_model_path
from src.hybrid_retriever import HybridRetriever, dense_text, tokenize
from src.logging_utils import get_logger, gpu_info, log_event, tail
from src.logging_utils import vram_mb as vram_info
from src.vector_index import VectorIndex

log = get_logger("pipeline")


class SearchPipeline:
    def __init__(self):
        self.s = get_settings()
        self.encoder: BGEEncoder | None = None
        self.index: VectorIndex | None = None
        self.items: list[dict] = []
        self.retriever: HybridRetriever | None = None
        self.lock = threading.RLock()

    # ---------------------------------------------------------------- stages
    def generate_data(self, force: bool = False) -> dict:
        with self.lock:
            if force or not (self.s.raw_dir / "catalog.jsonl").exists():
                out = dg.generate()
                return {"products": len(out["catalog"]), "eval_queries": len(out["eval_queries"])}
            return {"products": len(dg.load_catalog()), "eval_queries": len(dg.load_eval_queries()), "cached": True}

    def enrich(self, use_llm: bool = True) -> list[dict]:
        with self.lock:
            self.generate_data()
            return llm_enricher.enrich_catalog_batch(dg.load_catalog(), use_llm=use_llm)

    def _get_encoder(self, reload: bool = False) -> BGEEncoder:
        want = resolve_model_path()
        if reload or self.encoder is None or self.encoder.model_path != want:
            self.encoder = None
            self._free_gpu()
            self.encoder = BGEEncoder(want)
        return self.encoder

    @staticmethod
    def _free_gpu() -> None:
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def build_index(self, use_llm: bool = True, re_enrich: bool = False) -> dict:
        """(Re)build the FAISS HNSW index from the enriched catalog and persist it."""
        with self.lock:
            t0 = time.time()
            enriched_path = self.s.enriched_dir / "catalog_enriched.jsonl"
            if re_enrich or not enriched_path.exists():
                items = self.enrich(use_llm=use_llm)
            else:
                items = dg.load_catalog(enriched=True)
            enc = self._get_encoder()
            t1 = time.time()
            emb = enc.encode_documents([dense_text(i) for i in items], progress=False)
            encode_s = time.time() - t1
            idx = VectorIndex()
            idx.build(emb, items, {"model_path": enc.model_path, "dtype": enc.info()["dtype"],
                                   "encode_seconds": round(encode_s, 2)})
            idx.save()
            self.index, self.items = idx, items
            self.retriever = HybridRetriever(enc, idx, items)
            log_event("index_build", vectors=len(items), dim=emb.shape[1], model=enc.model_path,
                      encode_seconds=round(encode_s, 2), seconds=round(time.time() - t0, 2))
            return {"vectors": len(items), "dim": int(emb.shape[1]), "model_path": enc.model_path,
                    "seconds": round(time.time() - t0, 2), "index": idx.stats()}

    def ensure_ready(self) -> HybridRetriever:
        with self.lock:
            if self.retriever is not None and self.encoder is not None and \
                    self.encoder.model_path == resolve_model_path():
                return self.retriever
            if VectorIndex.exists():
                idx = VectorIndex.load()
                if idx.build_info.get("model_path") == resolve_model_path():
                    enc = self._get_encoder()
                    self.index, self.items = idx, idx.meta
                    self.retriever = HybridRetriever(enc, idx, idx.meta)
                    return self.retriever
                log.info("Index was built with a different encoder; rebuilding")
            self.build_index(use_llm=False)
            return self.retriever

    # ---------------------------------------------------------------- search
    def search(self, query: str, mode: str = "dense", top_k: int = 10, filters: dict | None = None,
               use_llm_parser: bool = False, ef_search: int | None = None) -> dict:
        ret = self.ensure_ready()
        return ret.search(query, mode, top_k, filters, use_llm_parser, ef_search)

    # ---------------------------------------------------------------- evaluation / viz
    def evaluate(self, refresh: bool = False) -> dict:
        p = self.s.metrics_dir / "eval_metrics.json"
        if p.exists() and not refresh:
            return json.loads(p.read_text(encoding="utf-8"))
        ret = self.ensure_ready()
        res = evaluator.run_full_evaluation(ret, dg.load_eval_queries())
        self.visualize(res)
        res.pop("_latency_df", None)
        return json.loads(json.dumps(res, default=float))

    def visualize(self, res: dict | None = None) -> list[str]:
        ret = self.ensure_ready()
        enc, items = ret.encoder, ret.items
        queries = dg.load_eval_queries()
        sku_idx = {it["sku"]: i for i, it in enumerate(items)}
        files = []
        if res is None:
            p = self.s.metrics_dir / "eval_metrics.json"
            res = json.loads(p.read_text(encoding="utf-8")) if p.exists() else evaluator.run_full_evaluation(ret, queries)
        lat_csv = self.s.metrics_dir / "latency_benchmark.csv"
        import pandas as pd
        lat_df = res.get("_latency_df")
        if lat_df is None:
            lat_df = pd.read_csv(lat_csv)
        files += [visualizer.plot_metrics_comparison(res), visualizer.plot_latency(res, lat_df),
                  visualizer.plot_ef_tradeoff(res)]

        doc_emb = ret.index.embeddings
        q_emb = enc.encode_queries([q["query"] for q in queries])
        _, top1 = ret.index.search(q_emb, 1)
        files.append(visualizer.plot_embedding_space(doc_emb, items, q_emb, queries, top1[:, 0].tolist()))

        sub = queries[:10]
        tgt = np.vstack([doc_emb[sku_idx[q["target_sku"]]] for q in sub])
        overlap = np.array([[len(set(tokenize(a["query"])) & set(tokenize(b["target_title"]))) /
                             max(len(set(tokenize(a["query"]))), 1) for b in sub] for a in sub])
        files.append(visualizer.plot_cosine_heatmap(q_emb[:10], tgt, sub, overlap))

        raw_docs = [dense_text({k: v for k, v in items[sku_idx[q["target_sku"]]].items() if k != "enriched_text"})
                    for q in queries]
        raw_emb = enc.encode_documents(raw_docs)
        before = np.einsum("ij,ij->i", q_emb, raw_emb)
        after = np.einsum("ij,ij->i", q_emb, np.vstack([doc_emb[sku_idx[q["target_sku"]]] for q in queries]))
        srcs = {it.get("enrichment_source", "?") for it in items}
        files.append(visualizer.plot_enrichment_impact(before, after, "/".join(sorted(srcs))))
        log_event("visualization", files=[str(f.name) for f in files])
        return [str(f) for f in files]

    # ---------------------------------------------------------------- training
    def train(self, **kw) -> dict:
        from src import trainer
        with self.lock:
            self.retriever, self.encoder, self.index = None, None, None
            self._free_gpu()
            hist = trainer.train(**kw)
            self.build_index(use_llm=False)
            return hist

    # ---------------------------------------------------------------- end-to-end flow report
    FLOW_QUERIES = ("footwear for muddy trails", "jacket that keeps me dry in a downpour")
    PARSE_QUERIES = ("waterproof jacket under $200 in stock", "breathable shoes for hot pavement")

    def flow_report(self, refresh: bool = False) -> dict:
        """Per-stage metrics + two worked examples per stage; cached in outputs/metrics/flow_report.json."""
        path = self.s.metrics_dir / "flow_report.json"
        if path.exists() and not refresh:
            return json.loads(path.read_text(encoding="utf-8"))
        ret = self.ensure_ready()
        enc, items = ret.encoder, ret.items
        by_sku = {it["sku"]: it for it in items}
        sku_pos = {it["sku"]: i for i, it in enumerate(items)}
        queries = dg.load_eval_queries()
        val = dg.load_val_queries()
        rep: dict = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "stages": {}}

        # 1. data generation ------------------------------------------------------------
        raw = dg.load_catalog()
        cats: dict = {}
        for r in raw:
            cats[r["category"]] = cats.get(r["category"], 0) + 1
        overlaps = [len(dg.lexical_overlap(q["query"], q["target_title"])) for q in queries]
        pick = [next((q for q in queries if q["query"] == t), None) for t in self.FLOW_QUERIES]
        ex_q = [q or queries[i] for i, q in enumerate(pick)]
        rep["stages"]["1_data"] = {
            "metrics": {"products": len(raw), "categories": cats, "eval_queries": len(queries), "val_queries": len(val),
                        "max_title_overlap_tokens": max(overlaps), "in_stock_pct": round(100 * sum(r["in_stock"] for r in raw) / len(raw), 1),
                        "waterproof_pct": round(100 * sum(r["waterproof"] for r in raw) / len(raw), 1),
                        "price_min": min(r["price"] for r in raw), "price_max": max(r["price"] for r in raw)},
            "examples": [{"query": q["query"], "target_title": q["target_title"], "target_sku": q["target_sku"],
                          "overlap_tokens": len(dg.lexical_overlap(q["query"], q["target_title"])),
                          "raw_description": by_sku[q["target_sku"]]["description"]} for q in ex_q]}

        # 2. enrichment -----------------------------------------------------------------
        src = {}
        for it in items:
            src[it.get("enrichment_source", "none")] = src.get(it.get("enrichment_source", "none"), 0) + 1
        avg = lambda k: round(sum(len(it.get(k, [])) for it in items) / len(items), 2)  # noqa: E731
        q_emb = enc.encode_queries([q["query"] for q in queries])
        raw_docs = [dense_text({k: v for k, v in by_sku[q["target_sku"]].items() if k != "enriched_text"}) for q in queries]
        raw_emb = enc.encode_documents(raw_docs)
        enr_emb = np.vstack([ret.index.embeddings[sku_pos[q["target_sku"]]] for q in queries])
        before, after = np.einsum("ij,ij->i", q_emb, raw_emb), np.einsum("ij,ij->i", q_emb, enr_emb)
        rep["stages"]["2_enrichment"] = {
            "metrics": {"records": len(items), "source_counts": src, "avg_use_cases": avg("use_cases"),
                        "avg_terrain_contexts": avg("terrain_contexts"), "avg_buyer_synonyms": avg("buyer_synonyms"),
                        "mean_cosine_before": round(float(before.mean()), 4), "mean_cosine_after": round(float(after.mean()), 4),
                        "queries_improved_pct": round(100 * float((after > before).mean()), 1)},
            "examples": [{"title": by_sku[q["target_sku"]]["title"], "source": by_sku[q["target_sku"]].get("enrichment_source"),
                          "before": raw_docs[i], "after": by_sku[q["target_sku"]].get("enriched_text", ""),
                          "buyer_synonyms": by_sku[q["target_sku"]].get("buyer_synonyms", []),
                          "query": q["query"], "cosine_before": round(float(before[queries.index(q)]), 4),
                          "cosine_after": round(float(after[queries.index(q)]), 4)}
                         for i, q in [(queries.index(q), q) for q in ex_q]]}

        # 3. embedding + indexing -------------------------------------------------------
        st = ret.index.stats()
        rng = np.random.default_rng(0)
        probe = rng.choice(len(items), 100, replace=False)
        _, ids = ret.index.search(ret.index.embeddings[probe], 1)
        idx_file = self.s.index_dir / "catalog.index"
        rep["stages"]["3_index"] = {
            "metrics": {**{k: st.get(k) for k in ("M", "efConstruction", "efSearch", "ntotal", "dim", "metric", "build_seconds",
                                                  "encode_seconds", "dtype", "gpu_index")},
                        "encoder": enc.model_path, "device": enc.device, "self_recall@1": float((ids[:, 0] == probe).mean()),
                        "index_file_mb": round(idx_file.stat().st_size / 2**20, 2) if idx_file.exists() else None,
                        "vram_mb": vram_info()["allocated_mb"]},
            "examples": [{"title": by_sku[q["target_sku"]]["title"], "embedding_head": [round(float(x), 4) for x in ret.index.embeddings[sku_pos[q["target_sku"]]][:6]],
                          "l2_norm": round(float(np.linalg.norm(ret.index.embeddings[sku_pos[q["target_sku"]]])), 4)} for q in ex_q]}

        # 4. query understanding --------------------------------------------------------
        parsed = []
        llm_enricher.check_llm_health()  # warm the cached probe so parse timings exclude it
        for t in self.PARSE_QUERIES:
            t0 = time.perf_counter()
            r = llm_enricher.parse_query(t, use_llm=True)
            parsed.append({"query": t, **r, "parse_ms": round((time.perf_counter() - t0) * 1000, 2)})
        rep["stages"]["4_parse"] = {
            "metrics": {"llm_online": llm_enricher.check_llm_health()["online"],
                        "sources": sorted({p["source"] for p in parsed}),
                        "mean_parse_ms": round(float(np.mean([p["parse_ms"] for p in parsed])), 2)},
            "examples": parsed}

        # 5. retrieval ------------------------------------------------------------------
        ret.search("warmup", "dense", 1)  # exclude CUDA warm-up from example timings
        r_ex = []
        for q in ex_q:
            row = {"query": q["query"], "target_title": q["target_title"], "modes": {}}
            for mode in ("lexical", "dense", "hybrid"):
                res = ret.search(q["query"], mode, 10)
                skus = [h["sku"] for h in res["hits"]]
                row["modes"][mode] = {"target_rank": skus.index(q["target_sku"]) + 1 if q["target_sku"] in skus else None,
                                      "top3": [(h["title"], h["score"]) for h in res["hits"][:3]], "latency": res["latency"]}
            r_ex.append(row)
        ev = self.evaluate(refresh=False)
        rep["stages"]["5_retrieval"] = {
            "metrics": {"latency_ms": {k: ev["latency_summary"][k]["p50"] for k in ev["latency_summary"]},
                        "p95_total_ms": ev["latency_summary"]["total_ms"]["p95"],
                        "ef_sweep": ev["ef_sweep"], "rrf_k": 60},
            "examples": r_ex}

        # 6. contrastive fine-tuning ----------------------------------------------------
        th = self.s.metrics_dir / "training_history.json"
        pp = self.s.enriched_dir / "training_pairs.jsonl"
        pairs = [json.loads(l) for l in pp.read_text(encoding="utf-8").splitlines() if l.strip()] if pp.exists() else []
        seen, p_ex = set(), []
        for p in pairs:
            if p["sku"] not in seen and len(p_ex) < 2:
                seen.add(p["sku"])
                p_ex.append(p)
        hist = json.loads(th.read_text(encoding="utf-8")) if th.exists() else {}
        psrc = {}
        for p in pairs:
            psrc[p["source"]] = psrc.get(p["source"], 0) + 1
        rep["stages"]["6_training"] = {
            "metrics": {"trained": bool(hist), "pairs": len(pairs), "pair_sources": psrc,
                        "baseline_val_mrr": hist.get("baseline_val_mrr"), "final_val_mrr": hist.get("final_val_mrr"),
                        "accepted": hist.get("accepted"), "seconds": hist.get("seconds"),
                        "optimizer_steps": len(hist.get("steps", [])), "epochs": hist.get("config", {}).get("epochs"),
                        "final_loss": hist["steps"][-1]["loss"] if hist.get("steps") else None,
                        "heldout_benchmark_skus": hist.get("config", {}).get("holdout_benchmark_skus")},
            "examples": p_ex}

        # 7. evaluation (overall) -------------------------------------------------------
        base_p = self.s.metrics_dir / "eval_metrics_baseline.json"
        base = json.loads(base_p.read_text(encoding="utf-8")) if base_p.exists() else None
        cur_enc = ev["meta"]["encoder"]["model_path"]
        overall = {"current": ev["models"], "current_encoder": cur_enc, "per_category": ev["per_category"]}
        if base:
            overall["baseline"] = base["models"]
            overall["baseline_encoder"] = base["meta"]["encoder"]["model_path"]
            d = {}
            for m in ev["models"]:
                d[m] = {k: round(ev["models"][m][k] - base["models"][m][k], 4) for k in ("Recall@1", "Recall@5", "Recall@10", "MRR@10", "NDCG@10")}
            overall["delta_vs_baseline"] = d
        rep["stages"]["7_evaluation"] = {"metrics": overall, "examples": []}
        path.write_text(json.dumps(rep, indent=2, default=float), encoding="utf-8")
        log_event("flow_report", stages=len(rep["stages"]))
        return rep

    # ---------------------------------------------------------------- misc
    def enrich_single(self, product: dict, use_llm: bool = True) -> dict:
        product = dict(product)
        product.setdefault("sku", "CUSTOM-0001")
        product.setdefault("category", "Camping Gear")
        before = dense_text({k: v for k, v in product.items() if k != "enriched_text"})
        out = llm_enricher.enrich_item(product, use_llm=use_llm)
        return {"before": before, "after": out["enriched_text"], "source": out["enrichment_source"],
                "use_cases": out["use_cases"], "terrain_contexts": out["terrain_contexts"],
                "buyer_synonyms": out["buyer_synonyms"]}

    def health(self) -> dict:
        idx = self.index.stats() if self.index else (
            {"ntotal": 0, "persisted": VectorIndex.exists()})
        return {"status": "ok", "gpu": gpu_info(), "faiss_index": idx,
                "bge_model_path": self.encoder.model_path if self.encoder else resolve_model_path(),
                "bge_loaded": self.encoder is not None, "llm": llm_enricher.check_llm_health()}

    def artifacts(self) -> dict:
        out = {}
        for name in ("models", "plots", "feature_visualizations", "metrics", "logs"):
            root = self.s.outputs / name
            out[name] = sorted(({"path": str(p.relative_to(self.s.outputs)).replace("\\", "/"),
                                 "size_bytes": p.stat().st_size} for p in root.rglob("*") if p.is_file()),
                               key=lambda d: d["path"]) if root.exists() else []
        return out

    def logs(self, name: str, n: int = 100) -> list[str]:
        allowed = {"pipeline_execution.log", "pipeline_events.jsonl", "training.log", "flask_api.log", "api_requests.jsonl"}
        if name not in allowed:
            raise ValueError(f"log must be one of {sorted(allowed)}")
        return tail(self.s.logs_dir / name, n)

    def run_all(self, use_llm: bool = True, train: bool = False, regenerate: bool = False) -> dict:
        t0 = time.time()
        summary = {}
        self.generate_data(force=regenerate)
        summary["enrich"] = {"records": len(self.enrich(use_llm=use_llm))}
        summary["index"] = self.build_index(use_llm=use_llm)
        res = self.evaluate(refresh=True)
        if train:
            shutil.copy(self.s.metrics_dir / "eval_metrics.json", self.s.metrics_dir / "eval_metrics_baseline.json")
            summary["training"] = {k: v for k, v in self.train(use_llm=use_llm).items() if k in ("baseline_val_mrr", "final_val_mrr", "seconds")}
            res = self.evaluate(refresh=True)
        summary["metrics"] = {m: {k: round(v[k], 3) for k in ("Recall@1", "Recall@10", "MRR@10", "NDCG@10")}
                              for m, v in res["models"].items()}
        summary["seconds"] = round(time.time() - t0, 1)
        log_event("pipeline_complete", **{"seconds": summary["seconds"]})
        return summary


_PIPELINE: SearchPipeline | None = None
_PLOCK = threading.Lock()


def get_pipeline() -> SearchPipeline:
    global _PIPELINE
    with _PLOCK:
        if _PIPELINE is None:
            _PIPELINE = SearchPipeline()
        return _PIPELINE
