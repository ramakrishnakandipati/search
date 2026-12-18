"""Regenerate the README 'Model comparison' and 'Stage metrics across flows' tables from outputs/metrics/*.json.

    python scripts/render_readme_models.py
Replaces text between <!-- MODELS:START --> / <!-- MODELS:END --> (README.md).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MET = ROOT / "outputs" / "metrics"
START, END = "<!-- MODELS:START -->", "<!-- MODELS:END -->"
MK = ["small_onnx", "small_pt", "base_pt", "heuristic"]
NM = {"small_onnx": "small · ONNX GPU", "small_pt": "small · PyTorch", "base_pt": "base · PyTorch", "heuristic": "dictionary heuristic"}
TAGS = ["BRAND", "CATEGORY", "COLOR", "MATERIAL", "NEGATION", "OCCASION", "PRICE_EXPR"]


def f(v, d=3):
    return "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


def row(*c):
    return "| " + " | ".join(str(x) for x in c) + " |"


def best(vals, hi=True):
    t = max(vals) if hi else min(vals)
    return [f"**{f(v)}**" if v == t else f(v) for v in vals]


def render() -> str:
    mc = json.loads((MET / "model_comparison.json").read_text(encoding="utf-8"))["models"]
    fr = json.loads((MET / "flows_report.json").read_text(encoding="utf-8"))
    H = {k: mc[k]["overall"]["headline"] for k in MK}
    L = [START, ""]
    # 1 inventory
    L += ["### Models at a glance", "", row("Model", "Role", "Params", "Training", "Serving status"), "|---|---|---|---|---|"]
    for k, role, st in (("small_onnx", "default student, ONNX Runtime graph", "default online backend"), ("small_pt", "same weights, PyTorch eager", "fallback backend"),
                        ("base_pt", "larger student (deberta-v3-base)", "comparison only; not exported to ONNX"), ("heuristic", "dictionary tagger (no ML)", "no-checkpoint fallback / test double")):
        t = mc[k].get("train") or {}
        tr = f"{t['epochs_run']} epochs, {t['train_seconds']:.0f} s" if t else "none"
        L.append(row(f"**{NM[k]}**", role, f"{mc[k]['params_m']:.1f} M" if mc[k]["params_m"] else "0", tr, st))
    L += [row("**Qwen3-VL-30B-A3B-Instruct (teacher)**", "silver labels + tail-query fallback", "30 B total (MoE, ~3 B active)", "n/a", "**integrated but not run** (no server reachable)"),
          row("**keyword search (baseline)**", "AND-match on titles", "-", "-", "reference for zero-result rate"), ""]
    # 2 quality
    L += ["### Quality: every model on the same 479 held-out queries", "", "Bold = best in column. End-to-end columns compare each model's full-pipeline output with the oracle (same pipeline fed gold tags).", "",
          row("Model", "Intent acc", "Span-F1 test", "Span-F1 OOD", "Hard-filter EM", "Exclude EM", "Residual EM", "Ranker acc", "Precision@8"), "|---|---|---|---|---|---|---|---|---|"]
    cols = [[H[k]["intent_accuracy"] for k in MK], [mc[k]["per_tag_f1_test"]["ALL"] for k in MK], [mc[k]["per_tag_f1_ood"]["ALL"] for k in MK],
            [H[k]["hard_filter_exact_match"] for k in MK], [H[k]["exclude_exact_match"] for k in MK], [H[k]["residual_exact_match"] for k in MK],
            [H[k]["ranker_accuracy"] for k in MK], [H[k]["precision_at_8_vs_oracle_constraints"] for k in MK]]
    cols = [best(c) for c in cols]
    for i, k in enumerate(MK):
        L.append(row(NM[k], *[c[i] for c in cols]))
    L += ["", "![Quality comparison](outputs/plots/model_comparison_quality.png)", ""]
    # 3 per tag
    for key, ttl in (("per_tag_f1_test", "in-template test"), ("per_tag_f1_ood", "out-of-template (OOD)")):
        L += [f"**Per-tag span-F1, {ttl}**", "", row("Tag", *[NM[k] for k in MK]), "|---|---|---|---|---|"]
        for t in TAGS + ["ALL"]:
            L.append(row(t, *best([mc[k][key][t] for k in MK])))
        L.append("")
    # 4 latency
    L += ["### Speed and cost", "", row("Model · backend", "Encoder P50 ms (batch 8)", "P95", "P99", "Pipeline P50 ms (1 query)", "Pipeline P99", "Batched QPS"), "|---|---|---|---|---|---|---|"]
    for k, bk, lab in (("small_onnx", "onnxruntime_gpu", "small · ONNX GPU"), ("small_pt", "eager_fp32", "small · eager fp32"), ("small_pt", "amp_bfloat16", "small · AMP bf16"),
                       ("base_pt", "eager_fp32", "base · eager fp32"), ("base_pt", "amp_bfloat16", "base · AMP bf16")):
        v = mc[k]["latency_batch8_ms"][bk]
        o = mc[k]["overall"]
        L.append(row(lab, f(v["p50_ms"], 2), f(v["p95_ms"], 2), f(v["p99_ms"], 2), f(o["latency_single_query_ms"]["p50"], 1), f(o["latency_single_query_ms"]["p99"], 1), f(o["throughput_qps_batched"], 0)))
    o = mc["heuristic"]["overall"]
    L += [row("heuristic (no encoder)", "-", "-", "-", f(o["latency_single_query_ms"]["p50"], 1), f(o["latency_single_query_ms"]["p99"], 1), f(o["throughput_qps_batched"], 0)), "",
          "![Latency comparison](outputs/plots/model_comparison_latency.png)", ""]
    # 5 flows x models
    L += ["### Comparison across flows", "", "Hard-filter exact match / precision@8 vs oracle, per flow and model (same populations and thresholds for every model).", "",
          row("Flow", *[f"{NM[k]} (EM / P@8)" for k in MK]), "|---|---|---|---|---|"]
    for fid in "ABCDE":
        L.append(row(f"**{fid}**", *[f"{f(mc[k]['flows'][fid]['metrics'].get('hard_filter_exact_match'))} / {f(mc[k]['flows'][fid]['metrics'].get('precision_at_8_vs_oracle_constraints'))}" for k in MK]))
    L.append("")
    # 6 stage matrix
    L += ["### Stage-level metrics across flows (default stack: small, ONNX GPU)", "", row("Stage", "Metric", *[f"Flow {x}" for x in "ABCDE"]), "|---|---|---|---|---|---|---|"]
    FL = {x["id"]: x for x in fr["flows"]}
    spec = [("1 Normalize", "tokens_corrected_rate"), ("1 Normalize", "mean_ms_per_query"), ("2 Student", "intent_accuracy"), ("2 Student", "entity_span_f1"), ("2 Student", "mean_confidence"),
            ("3 Fallback", "trigger_rate"), ("3 Fallback", "teacher_used_rate"), ("3 Fallback", "soft_downgrade_rate"), ("4 Ground/route", "entity_ground_coverage"),
            ("4 Ground/route", "hard_filter_exact_match"), ("4 Ground/route", "exclude_exact_match"), ("4 Ground/route", "residual_exact_match"), ("4 Ground/route", "ranker_accuracy"),
            ("5 Catalog", "zero_result_rate_routed"), ("5 Catalog", "precision_at_8_vs_oracle_constraints")]
    for st, k in spec:
        vals = []
        for x in "ABCDE":
            d = {kk: vv for s in FL[x]["stages"] for kk, vv in s["metrics"].items()}
            vals.append(f(d.get(k)))
        L.append(row(st, k.replace("_", " "), *vals))
    L += ["", END]
    return "\n".join(L)


if __name__ == "__main__":
    p = ROOT / "README.md"
    s = p.read_text(encoding="utf-8")
    a, b = s.index(START), s.index(END) + len(END)
    p.write_text(s[:a] + render() + s[b:], encoding="utf-8")
    print("README models section updated")
