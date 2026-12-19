"""Single-command lifecycle: generate -> index -> train LTR -> ONNX export -> benchmark -> plots -> summary."""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rich.console import Console
from rich.table import Table
from rich import box
from src.config import Paths, get_settings
from src.data_generator import build_dataset
from src.evaluation.benchmark import LABEL, STRATS, run_benchmark, train_meta_ranker
from src.llm_client import LocalLLM
from src.pipeline import SearchEngine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-docs", type=int, default=1000); ap.add_argument("--num-queries", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--skip-onnx", action="store_true"); ap.add_argument("--skip-flows", action="store_true"); ap.add_argument("--outputs", default=None)
    a = ap.parse_args(); con = Console(width=160); t0 = time.time()
    paths, llm = Paths(a.outputs), LocalLLM()
    con.rule(f"[bold]Hybrid retrieval + CE re-rank | LLM online: {llm.is_online()}")
    con.print("[1/6] generating catalog + qrels"); df, qs = build_dataset(a.num_docs, a.num_queries, a.seed, paths, llm)
    con.print("[2/6] building BM25 + FAISS indexes"); eng = SearchEngine.build(df, paths, llm)
    con.print("[3/6] training Stage-3b LightGBM meta-ranker"); info = train_meta_ranker(eng, max(150, 2 * a.num_queries), a.seed, qs); con.print("      ", info["feature_gain"])
    con.print("[4/6] ONNX export + ablation + latency benchmarks"); res = run_benchmark(eng, qs, with_onnx=not a.skip_onnx)
    if not a.skip_flows:
        from src.flows import run_flows
        con.print("[5/6] running the 8 end-to-end flows"); fr = run_flows(eng, qs, paths)
        for fid, f in fr["flows"].items(): con.print(f"      flow {fid} {f['title']}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in list(f["overall"].items())[:4]))
    con.print("[6/6] artifacts written to", paths.root)
    ov, lat = res["ablation"]["overall"], res["ablation"]["latency"]["per_strategy_ms"]
    t = Table(box=box.ASCII, title=f"Results ({len(qs)} queries, {len(df)} docs, CE={eng.ce.name})")
    for c in ("Strategy", "Recall@20", "Recall@100", "MRR@10", "NDCG@10", "BizNDCG@10", "p50 ms", "p95 ms"): t.add_column(c, justify="right" if c != "Strategy" else "left")
    for s in STRATS:
        l = lat[s]
        t.add_row(LABEL[s], *[f"{ov[s][m]:.3f}" for m in ("recall@20", "recall@100", "mrr@10", "ndcg@10", "biz_ndcg@10")], f"{l['p50']:.1f}", f"{l['p95']:.1f}")
    con.print(t); con.print(f"bypass rate: {res['ablation']['bypass_rate']:.1%}")
    if res["onnx"]: con.print("ONNX:", res["onnx"]["providers"], "fp16" if res["onnx"]["export"]["fp16"] else "fp32", "max|dlogit|=%.4f" % res["onnx"]["max_abs_logit_diff"])
    con.print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
