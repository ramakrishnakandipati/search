"""Regenerate the README 'End-to-end flows' section from outputs/metrics/flows_report.json.

    python scripts/render_readme_flows.py
Replaces the text between <!-- FLOWS:START --> and <!-- FLOWS:END --> so README numbers always match the report.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.flows import FLOWS  # noqa: E402

START, END = "<!-- FLOWS:START -->", "<!-- FLOWS:END -->"
SHOTS = {"A": "06a_flow_A_high_confidence.png", "B": "06b_flow_B_teacher_fallback.png", "C": "06c_flow_C_soft_downgrade.png",
         "D": "06d_flow_D_general_intent.png", "E": "06e_flow_E_noisy_queries.png"}


def fm(v) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}" if isinstance(v, float) and abs(v) <= 1 else str(v)


def row(*c) -> str:
    return "| " + " | ".join(str(x) for x in c) + " |"


def js(d) -> str:
    return json.dumps(d, ensure_ascii=False) if d else "{}"


def render(rep: dict) -> str:
    o, h = rep["overall"], rep["overall"]["headline"]
    L = [START, "## End-to-end flows", "",
         f"Five flows cover the router from raw query to catalog results. Each reports **metrics at every stage** and **two worked examples**; "
         f"an overall scorecard ties them together. Computed by `src/flows.py` on the **{o['rows_evaluated']} held-out queries** (test + out-of-template), "
         "shown in Streamlit tab **6 End-to-End Flows**, exposed at `GET /api/v1/flows` + `POST /api/v1/flows/trace`, and saved to `outputs/metrics/flows_report.json`. "
         f"Numbers below are from that report ({rep['gpu']}, student `{o['backend']}`, generated {rep['generated_at']}).", "",
         "> **Flow B uses a simulated teacher.** No real `qwen3-vl-30b-a3b-instruct` server is reachable on this machine, so flow B swaps in a dictionary-based stand-in "
         "that shares the grounding dictionary with the pipeline. Its near-perfect numbers are therefore circular and measure the *mechanics* of the fallback path, "
         "not Qwen quality or latency (the stand-in is instant). Every other flow uses the real student and the real (offline) teacher behaviour.", "",
         "> Metrics compare against an **oracle** run of the same pipeline fed the gold BIO tags + gold vertical, so they isolate the student/fallback from the rule layers. "
         "Zero-result rates mostly reflect the 150-item mock catalog (the oracle's own zero-result rate is ~56%).", "",
         "### Overall scorecard", "", row("Metric", "Value"), "|---|---|"]
    for k, v in h.items():
        L.append(row(k.replace("_", " "), f"**{fm(v)}**"))
    L += [row("latency single query p50 / p95 / p99 (ms)", f"**{o['latency_single_query_ms']['p50']} / {o['latency_single_query_ms']['p95']} / {o['latency_single_query_ms']['p99']}**"),
          row("batched throughput", f"**{o['throughput_qps_batched']} qps**"), "",
          row("Flow", "Teacher", "Threshold", "Typo noise", "Population", "Share"), "|---|---|---|---|---|---|"]
    for f in rep["flows"]:
        L.append(row(f["name"], f["teacher"], f["threshold"], f["noise_p"], f["population"], f"{f['population_share']:.1%}"))
    L += ["", "![Overall metrics](outputs/screenshots/06_end_to_end_overall.png)", ""]
    for f in rep["flows"]:
        L += [f"### {f['name']}", "", f["description"], "", f"Threshold **{f['threshold']}**, teacher **{f['teacher']}**, "
              f"population **{f['population']}** queries ({f['population_share']:.1%} of the evaluation set).", "",
              "```mermaid", next(x for x in FLOWS if x["id"] == f["id"])["diagram"]["mermaid"], "```", "",
              "**Metrics at each stage**", "", row("Stage", "Metrics"), "|---|---|"]
        for s in f["stages"]:
            L.append(row(s["stage"], "; ".join(f"{k.replace('_', ' ')} **{fm(v)}**" for k, v in s["metrics"].items())))
        L += ["", "**Worked examples**", ""]
        for i, ex in enumerate(f["examples"], 1):
            r = ex["result"]
            L += [f"*Example {i}* - `{ex['query']}` (threshold {ex['threshold']}" + (", **simulated teacher**" if ex["teacher_simulated"] else "") + ")", "",
                  row("Stage", "ms", "Output"), "|---|---|---|"]
            for s in ex["stages"]:
                o_ = s["output"]
                if s["stage"].startswith("1"):
                    out = f"`{o_['normalized']}`" + (" (corrected)" if o_["changed"] else "")
                elif s["stage"].startswith("2"):
                    out = f"{o_['vertical']} @ {o_['confidence']:.4f}; tags: {o_['bio_tags']}"
                elif s["stage"].startswith("3"):
                    out = f"path `{o_['execution_path']}`; " + ("triggered: " + "; ".join(o_["reasons"]) if o_["reasons"] else "not triggered")
                elif s["stage"].startswith("4"):
                    out = (f"hard {js(o_['hard_filters'])}; exclude {js(o_['exclude_filters'])}; soft {js(o_['soft_boosts'])}; "
                           f"residual `{o_['residual_semantic_query']}`; ranker `{o_['routing_target']}`")
                else:
                    out = f"routed **{o_['matched_routed']}** vs naive keyword **{o_['matched_naive']}**" + (f"; top: {o_['top_results'][0]}" if o_["top_results"] else "")
                L.append(row(s["stage"], s["ms"], out.replace("|", "/")))
            L += [f"", f"End-to-end: **{ex['total_ms']} ms** (normalize + student + post-processing)", ""]
        L += [f"![{f['name']}](outputs/screenshots/{SHOTS[f['id']]})", ""]
    L += [END]
    return "\n".join(L)


def main() -> None:
    rep = json.loads((ROOT / "outputs" / "metrics" / "flows_report.json").read_text(encoding="utf-8"))
    p = ROOT / "README.md"
    s = p.read_text(encoding="utf-8")
    block = render(rep)
    if START in s and END in s:
        a, b = s.index(START), s.index(END) + len(END)
        s = s[:a] + block + s[b:]
    else:  # first run: insert before "## Honest limitations"
        s = s.replace("## Honest limitations", block + "\n\n## Honest limitations", 1)
    p.write_text(s, encoding="utf-8")
    print("README flows section updated:", len(block.splitlines()), "lines")


if __name__ == "__main__":
    main()
