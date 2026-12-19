"""Regenerates the 'End-to-end flows' README section from outputs/metrics/flows_report.json (between markers)."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.flows import CASCADE_STAGES, FLOWS

rep = json.loads((ROOT / "outputs/metrics/flows_report.json").read_text(encoding="utf-8"))
fl, ov = rep["flows"], rep["overall"]
P = lambda x: "–" if x is None else f"{x:.1%}"
L = lambda l: "–" if not l else f"{l['p50']:.2f} / {l['p95']:.2f}"
out = []
a, r = ov["autocomplete"], ov["reformulation"]
out += ["## End-to-end flows (Streamlit tab 6 · `python -m src.flows`)", "",
        "Eight flows cover the whole system; each has a stage diagram with stage-level metrics, flow-level metrics and two worked examples that the "
        "Streamlit tab executes live. All numbers below come from `outputs/metrics/flows_report.json`.", "",
        "### Overall metrics", "",
        "| ZRR (failed queries) | Prefix MRR@5 | Keystroke savings | Exact match | Token F1 | BLEU | Autocomplete p95 |", "|---|---|---|---|---|---|---|",
        f"| 100% → **{P(r['zrr_after'])}** | {a['prefix_mrr_at_5']:.3f} | {P(a['keystroke_savings_rate'])} | {P(r['exact_match_all'])} | {r['token_f1_all']:.3f} | {r['bleu_all']:.1f} | {a['latency_ms']['p95']:.3f} ms |",
        "", "### Flow comparison", "", "| Flow | Tier | Queries / trials | Success rate | Exact match | p50 latency (ms) | Note |", "|---|---|---|---|---|---|---|"]
for row in rep["summary_rows"]:
    f = fl[row["flow"]]["overall"]
    succ = f.get("Rescue rate", f.get("Typo-prefix recovery (fuzzy)", f.get("Keystroke savings")))
    note = (f"MRR@5 {f['Prefix MRR@5']:.3f}" if "Prefix MRR@5" in f else f"correctly unresolved {P(f['Correctly left unresolved'])}" if "Correctly left unresolved" in f
            else f"no-fuzzy baseline {P(f['Recovery without fuzzy'])}" if "Recovery without fuzzy" in f else f"token F1 {f['Token F1']:.3f}" if "Token F1" in f else f"{f['Throughput q/s']:.1f} q/s")
    out.append(f"| {row['flow']} · {row['name']} | {row['tier']} | {f.get('Queries', f.get('Trials', '–'))} | {P(succ)} | {P(f.get('Exact match'))} | "
               f"{f.get('p50 ms (end-to-end)', f.get('p50 ms', 0)):.3f} | {note} |")
shots = {"A": "streamlit_flow_A.png"}
for fd in FLOWS:
    f = fl[fd["id"]]
    out += ["", f"### Flow {fd['id']} — {fd['name']} ({fd['tier']})", "", fd["summary"], ""]
    if fd["kind"] == "autocomplete":
        out += ["| Stage | What it does | Metric | Value | Latency p50 / p95 (ms) |", "|---|---|---|---|---|"]
        for sid, label, desc in fd["stages"]:
            m = f["stage_metrics"].get(sid, {})
            v = m.get("value")
            vs = "–" if v is None else (P(v) if isinstance(v, float) and v <= 1 else f"{v:,}")
            out.append(f"| {label} | {desc} | {m.get('metric', '')} | {vs} | {L(m.get('latency_ms'))} |")
    else:
        out += ["| Stage | Reached | Won | Win rate | Avg candidates | Rejected: 0 hits | Rejected: drift < 0.70 | Latency p50 / p95 (ms) |", "|---|---|---|---|---|---|---|---|"]
        for st, label, _ in CASCADE_STAGES:
            m = f["stage_metrics"][st]
            out.append(f"| {label} | {m['reached']} | {m['won']} | {P(m['win_rate_of_reached'])} | {m['avg_candidates']:.1f} | {m['rejected_no_hits']} | "
                       f"{m['rejected_by_drift_guardrail']} | {L(m['latency_ms'])} |")
    sc = {k: v for k, v in f["overall"].items() if not isinstance(v, dict)}
    out += ["", "**Flow metrics:** " + " · ".join(f"{k} {P(v) if isinstance(v, float) and v <= 1 and 'ms' not in k and 'q/s' not in k else (f'{v:,.3f}' if isinstance(v, float) else v)}" for k, v in sc.items())]
    if "Stage attribution" in f["overall"]:
        out.append("**Won by:** " + ", ".join(f"{k} {v}" for k, v in f["overall"]["Stage attribution"].items()))
    out += ["", "**Worked examples**", ""]
    if fd["kind"] == "autocomplete":
        out += ["| Typed prefix | Exact-walk hits | Top suggestion(s) | Latency (ms) |", "|---|---|---|---|"]
        for e in f["examples"]:
            out.append(f"| `{e['input']}` | {e['exact_walk_hits']} | {', '.join(s['suggestion'] for s in e['suggestions'][:3])} | {e['latency_ms']:.3f} |")
    elif fd["kind"] == "batch":
        for i, e in enumerate(f["examples"], 1):
            out += [f"*Mini-batch {i}*", "", "| Query | Stage | Rewrite | Similarity | ms |", "|---|---|---|---|---|"]
            out += [f"| `{x['query']}` | {x['stage']} | {('`' + x['rewrite'] + '`') if x['rewrite'] else '— (unresolved)'} | {x['similarity'] if x['similarity'] else '–'} | {x['ms']:.1f} |" for x in e["rows"]]
            out.append("")
    else:
        out += ["| Input | Winner | Rewrite | Similarity | Hits | Stages run | ms |", "|---|---|---|---|---|---|---|"]
        for e in f["examples"]:
            x = e["result"]
            run = " → ".join(t["stage"] for t in x["trace"] if not t.get("skipped"))
            out.append(f"| `{e['input']}` | {x['winning_stage']} | {('`' + x['rewritten_query'] + '`') if x['rewritten_query'] else '— (guardrail: unresolved)'} | "
                       f"{x['semantic_similarity'] or '–'} | {x['rewritten_hit_count'] if x['rewritten_hit_count'] is not None else '–'} | {run} | {x['total_latency_ms']:.1f} |")
    out += ["", f"![Flow {fd['id']}](outputs/screenshots/streamlit_flow_{fd['id']}.png)"]
block = "\n".join(out) + "\n"
p = ROOT / "README.md"
s = p.read_text(encoding="utf-8")
M1, M2 = "<!-- FLOWS:START -->", "<!-- FLOWS:END -->"
if M1 in s:
    s = re.sub(re.escape(M1) + ".*?" + re.escape(M2), M1 + "\n" + block + M2, s, flags=re.S)
else:
    s = s.replace("## Benchmarks (actual output", M1 + "\n" + block + M2 + "\n\n## Benchmarks (actual output")
p.write_text(s, encoding="utf-8")
print("README updated,", len(out), "lines")
