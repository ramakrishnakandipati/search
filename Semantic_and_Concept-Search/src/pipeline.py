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
