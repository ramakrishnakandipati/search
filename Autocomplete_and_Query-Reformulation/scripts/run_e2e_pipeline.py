"""Single command: generate data -> validate -> train T5 -> build Trie/FAISS -> evaluate -> plots."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import load_config, out_path
from src.data.synthetic_generator import generate_all
from src.data.validator import validate_query_log, validate_splits
from src.evaluation.evaluator import run_full_evaluation
from src.evaluation.visualizer import make_all_plots
from src.flows import build_flows_report
from src.models.prefix_trie import PrefixTrie
from src.models.semantic_matcher import SemanticMatcher
from src.models.t5_rewriter import T5Rewriter
from src.services import load_services
from src.utils.gpu_utils import cuda_info
from src.utils.logger import get_logger

log = get_logger("pipeline")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-llm-teacher", action="store_true", help="enrich pairs using the local qwen3-vl server")
    ap.add_argument("--skip-train", action="store_true", help="reuse existing T5 checkpoint")
    ap.add_argument("--epochs", type=int)
    a = ap.parse_args()
    cfg = load_config()
    if a.epochs:
        cfg["t5"]["epochs"] = a.epochs
    timings, t_all = {}, time.time()

    def step(name):
        log.info(f"=== {name} ===")
        return time.time()

    log.info(f"hardware: {cuda_info()}")
    t = step("1/7 generate synthetic data")
    d = generate_all(cfg, a.use_llm_teacher)
    timings["data_generation_s"] = time.time() - t

    t = step("2/7 validation gates")
    validate_query_log(d["qlog"], 5000)
    vinfo = validate_splits(d["train"], d["val"], d["test"])
    log.info(f"validation passed: {vinfo}")
    out_path("metrics", "data_validation.json").write_text(json.dumps(vinfo, indent=2), encoding="utf-8")

    t = step("3/7 train T5-small (GPU)")
    if a.skip_train and (out_path("models", "t5_rewriter") / "config.json").exists():
        log.info("skipping training (reusing checkpoint)")
    else:
        T5Rewriter(cfg).train(d["train"], d["val"], cfg["seed"])
    timings["t5_training_s"] = time.time() - t

    t = step("4/7 build CTR trie")
    trie = PrefixTrie.from_config(cfg).build(d["qlog"])
    trie.save(out_path("models", "prefix_trie.pkl"))
    log.info(f"trie: {len(trie.records)} queries, {len(trie.suppressed)} suppressed by guardrail")
    timings["trie_build_s"] = time.time() - t

    t = step("5/7 build FAISS index (GPU encode)")
    finfo = SemanticMatcher(cfg).build(d["qlog"])
    timings["faiss_build_s"] = time.time() - t

    t = step("6/7 offline evaluation")
    svc = load_services(cfg)
    report = run_full_evaluation(svc, cfg, d["qlog"], d["test"], extra={
        "data_validation": vinfo, "faiss_index": finfo,
        "dataset_sizes": {"catalog": len(d["catalog"]), "query_log": len(d["qlog"]), "pairs_train": len(d["train"]), "pairs_val": len(d["val"]), "pairs_test": len(d["test"])},
        "trie": {"n_queries": len(trie.records), "n_suppressed": len(trie.suppressed)},
        "t5_training": {k: v for k, v in json.loads(out_path("metrics", "t5_training_history.json").read_text()).items() if k != "history"}})
    timings["evaluation_s"] = time.time() - t

    t = step("6b/7 end-to-end flow report (8 flows, examples, stage metrics)")
    build_flows_report(svc, cfg, d["test"], d["qlog"])
    timings["flows_s"] = time.time() - t

    t = step("7/7 plots")
    plots = make_all_plots()
    timings["plots_s"] = time.time() - t
    timings["total_s"] = time.time() - t_all
    out_path("metrics", "pipeline_timings.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    ac, rf = report["autocomplete"], report["reformulation"]
    log.info(f"DONE in {timings['total_s']:.0f}s | MRR@5={ac['prefix_mrr_at_5']:.3f} KSR={ac['keystroke_savings_rate']:.3f} "
             f"ZRR {rf['zrr_before']:.0%}->{rf['zrr_after']:.1%} p95 autocomplete={ac['latency_ms']['p95']:.3f}ms")
    for p in plots:
        log.info(f"plot: {p}")


if __name__ == "__main__":
    main()
