"""End-to-end flows: stage-level metrics, worked examples and an overall scorecard.

Five flows cover the router from raw query to catalog results:
  A  High-confidence student path
  B  Low-confidence / long query -> teacher fallback        (teacher is SIMULATED unless a real Qwen server is online)
  C  Low-confidence, teacher offline -> soft downgrade
  D  General intent (no product category)
  E  Noisy / typo queries

Stage metrics are computed on the held-out test + out-of-template sets by comparing against an *oracle* run of the same
pipeline fed the gold BIO tags + gold vertical (so every number isolates the student/fallback, not the rule layers).

    python -m src.flows            # writes outputs/metrics/flows_report.json
"""
from __future__ import annotations

import copy
import json
import random
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
from seqeval.metrics import f1_score as span_f1

from src.config import load_config, out_dir, path
from src.data_gen.llm_distiller import LLMTeacher
from src.data_gen.synthetic_queries import Row, add_typos
from src.pipeline.backends import VERTICALS, HeuristicBackend, StudentOutput
from src.pipeline.qu_router import QURouter, tags_to_spans
from src.utils.gpu_monitor import gpu_stats

CFG = load_config()
STAGES = ["1 Normalize", "2 Student inference", "3 Fallback decision", "4 Ground · filters · residual · route", "5 Catalog retrieval"]
PCT = lambda v, q: float(np.percentile(v, q)) if len(v) else 0.0  # noqa: E731


def _r(x: float | None, n: int = 4) -> float | None:
    return None if x is None else round(float(x), n)


# ---------------------------------------------------------------------------------------------- simulated teacher
class SimulatedTeacher(LLMTeacher):
    """Stand-in for qwen3-vl-30b-a3b-instruct used ONLY to demonstrate flow B when no real server is available.

    It answers with the deterministic dictionary tagger, returns instantly and is flagged `simulated=True` everywhere
    it surfaces (flows report, Streamlit, README). It says nothing about real Qwen accuracy or latency.
    """
    simulated = True

    def __init__(self) -> None:
        super().__init__(base_url="http://simulated")
        self._hb = HeuristicBackend()

    def is_online(self, force: bool = False, ttl: float = 30.0) -> bool:  # noqa: ARG002
        return True

    @property
    def base_url(self) -> str | None:
        return "simulated://dictionary-tagger"

    def annotate(self, query: str) -> dict[str, Any] | None:
        words = query.split()
        o = self._hb.infer([words])[0]
        ents = [{"text": " ".join(words[s.start_word:s.end_word]), "label": s.label} for s in tags_to_spans(o.tags)]
        return {"query": query, "tokens": words, "tags": o.tags, "vertical": VERTICALS[int(np.argmax(o.probs))],
                "entities": ents, "source": "simulated_teacher"}


# ---------------------------------------------------------------------------------------------- flow definitions
def _diagram(nodes: list[tuple[str, str]], edges: list[tuple[str, str, str]]) -> dict[str, str]:
    """One node/edge list -> both Mermaid (README) and Graphviz DOT (Streamlit)."""
    m = ["flowchart LR"] + [f'  {i}["{lbl}"]' for i, lbl in nodes] + [
        f'  {a} -->|"{l}"| {b}' if l else f"  {a} --> {b}" for a, b, l in edges]
    d = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#eef3fb", color="#3b6fb6", fontname="Helvetica"];'] + [
        f'{i} [label="{lbl.replace("<br/>", chr(92) + "n")}"];' for i, lbl in nodes] + [
        f'{a} -> {b} [label="{l}", fontsize=10];' if l else f"{a} -> {b};" for a, b, l in edges] + ["}"]
    return {"mermaid": "\n".join(m), "dot": "\n".join(d)}


COMMON = [("Q", "Raw query"), ("N", "1 Normalize<br/>case, spell, offsets"), ("S", "2 Student<br/>DeBERTa-v3 + CRF")]
FLOWS: list[dict[str, Any]] = [
    {"id": "A", "name": "A · High-confidence student path", "threshold": 0.70, "teacher": "offline",
     "description": "Confident, short query: the student's tags are trusted and every filter stays HARD.",
     "examples": [{"query": "under $50 red dress for summer wedding"}, {"query": "wireless noise canceling headphones under 150 not sony"}],
     "diagram": _diagram(COMMON + [("D", "3 conf ≥ 0.70<br/>and ≤ 18 tokens"), ("G", "4 Ground + parse price/negation<br/>residual query + route"), ("C", "5 Catalog<br/>hard filters")],
                         [("Q", "N", ""), ("N", "S", ""), ("S", "D", ""), ("D", "G", "yes"), ("G", "C", "")])},
    {"id": "B", "name": "B · Low confidence / long query → teacher fallback", "threshold": 1.0, "teacher": "simulated",
     "description": "Confidence below threshold or > 18 tokens: the query goes to the teacher (JSON-schema Qwen). Here the teacher is SIMULATED.",
     "examples": [{"query": "waterproof trail running shoes size 10", "threshold": 1.0},
                  {"query": "i am looking for a really nice burgundy midi dress for my friend's summer wedding next month under $60 not sleeveless please thanks a lot",
                   "threshold": 0.70}],
     "diagram": _diagram(COMMON + [("D", "3 conf < thr<br/>or > 18 tokens"), ("T", "Teacher qwen3-vl-30b-a3b<br/>JSON-schema tags (simulated here)"), ("G", "4 Ground + filters<br/>residual + route"), ("C", "5 Catalog<br/>hard filters")],
                         [("Q", "N", ""), ("N", "S", ""), ("S", "D", ""), ("D", "T", "yes, LLM on + reachable"), ("T", "G", ""), ("G", "C", "")])},
    {"id": "C", "name": "C · Low confidence, teacher offline → soft downgrade", "threshold": 1.0, "teacher": "offline",
     "description": "Same trigger, but the teacher is unreachable: hard filters become soft LTR boosts and routing goes to the general ranker, so the page can't be empty.",
     "examples": [{"query": "crimson maxi dress below 80 bucks without sleeveless", "threshold": 1.0},
                  {"query": "cerave fragrance free moisturizer between $10 and $25", "threshold": 1.0}],
     "diagram": _diagram(COMMON + [("D", "3 conf < thr<br/>or > 18 tokens"), ("X", "Teacher offline"), ("W", "Soft downgrade<br/>filters → boosts<br/>route ltr_general_v1"), ("C", "5 Catalog<br/>soft-boost ranking")],
                         [("Q", "N", ""), ("N", "S", ""), ("S", "D", ""), ("D", "X", "yes"), ("X", "W", "unreachable"), ("W", "C", "")])},
    {"id": "D", "name": "D · General intent (no product category)", "threshold": 0.70, "teacher": "offline",
     "description": "Gifts, browsing and price/color-only queries have no category: routed to the general ranker, with any price/color kept as constraints.",
     "examples": [{"query": "gift for my mom"}, {"query": "gray things between $40 and $120"}],
     "diagram": _diagram(COMMON + [("V", "vertical = general_fallback"), ("G", "4 Ground price/color<br/>no category"), ("R", "route ltr_general_v1"), ("C", "5 Catalog")],
                         [("Q", "N", ""), ("N", "S", ""), ("S", "V", ""), ("V", "G", ""), ("G", "R", ""), ("R", "C", "")])},
    {"id": "E", "name": "E · Noisy / typo queries", "threshold": 0.70, "teacher": "offline",
     "description": "Misspelled queries: the normalizer repairs long vocabulary words, the DeBERTa tokenizer + CRF absorb the rest, grounding uses fuzzy/cosine matching.",
     "examples": [{"query": "burgandy sleevless dres between $30 and $60"}, {"query": "wireles noise cancelling headfones not sonny"}],
     "diagram": _diagram([("Q", "Typo query")] + COMMON[1:] + [("F", "Fuzzy grounding<br/>rapidfuzz + TF-IDF cosine"), ("G", "4 Filters + residual<br/>route"), ("C", "5 Catalog")],
                         [("Q", "N", ""), ("N", "S", "repaired tokens"), ("S", "F", ""), ("F", "G", ""), ("G", "C", "")])},
]


# ---------------------------------------------------------------------------------------------- tracing one query
def _variant(router: QURouter, teacher: str) -> QURouter:
    r = copy.copy(router)
    r.teacher = SimulatedTeacher() if teacher == "simulated" else router.teacher
    return r


def trace_query(router: QURouter, query: str, threshold: float | None = None, teacher: str = "offline") -> dict[str, Any]:
    """Run one query and return a stage-by-stage trace with per-stage timings and outputs."""
    r = _variant(router, teacher)
    thr = router.threshold if threshold is None else threshold
    t = time.perf_counter()
    n = r.norm.normalize(query)
    t_norm = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    out = r.backend.infer([n.tokens or ["?"]])[0]
    t_inf = (time.perf_counter() - t) * 1000

    box = {"ms": 0.0}
    base = r.teacher
    r.teacher = copy.copy(base)
    orig = base.annotate

    def timed(q: str):
        s = time.perf_counter()
        res = orig(q)
        box["ms"] += (time.perf_counter() - s) * 1000
        return res
    r.teacher.annotate = timed  # type: ignore[method-assign]
    t = time.perf_counter()
    res = r._postprocess(query, n, out, True, thr)
    t_post = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    r.catalog.filter(res["hard_filters"], res["exclude_filters"], res["soft_boosts"] or None)
    t_cat = (time.perf_counter() - t) * 1000
    naive, naive_n = r.catalog.naive(query)
    probs = out.probs
    top = np.argsort(-probs)[:3]
    sim = bool(getattr(base, "simulated", False))
    teacher_used = res["execution_path"] == "teacher_qwen3_fallback"
    stages = [
        {"stage": STAGES[0], "ms": _r(t_norm, 3), "output": {"original": query, "normalized": n.text, "changed": n.text != query.lower().strip(),
                                                                "tokens": len(n.tokens)}},
        {"stage": STAGES[1], "ms": _r(t_inf, 3), "output": {"backend": r.backend.name, "vertical": VERTICALS[int(top[0])], "confidence": _r(probs[top[0]]),
                                                            "top3": {VERTICALS[int(i)]: _r(probs[i]) for i in top},
                                                            "bio_tags": " ".join(f"{w}/{g}" for w, g in zip(n.tokens, out.tags) if g != "O")}},
        {"stage": STAGES[2], "ms": _r(box["ms"], 3), "output": {"threshold": thr, "triggered": bool(res["fallback_reasons"]) and not all("vertical set" in x or "downgraded" in x for x in res["fallback_reasons"]),
                                                                "reasons": res["fallback_reasons"], "teacher": "simulated" if sim else ("real" if teacher_used else "offline"),
                                                                "execution_path": res["execution_path"], "teacher_simulated": sim and teacher_used}},
        {"stage": STAGES[3], "ms": _r(max(t_post - box["ms"], 0.0), 3), "output": {
            "entities": [{k: e.get(k) for k in ("label", "text", "canonical")} for e in res["entities"]],
            "hard_filters": res["hard_filters"], "exclude_filters": res["exclude_filters"], "soft_boosts": res["soft_boosts"],
            "filter_mode": res["filter_mode"], "residual_semantic_query": res["residual_semantic_query"],
            "intent_vertical": res["intent_vertical"], "routing_target": res["routing_target"]}},
        {"stage": STAGES[4], "ms": _r(t_cat, 3), "output": {"matched_routed": res["matched_count"], "matched_naive": naive_n,
                                                            "top_results": [f"{i['title']} (${i['price']})" for i in res["matched_catalog_preview"][:3]]}},
    ]
    total = t_norm + t_inf + t_post + 0.0
    return {"query": query, "threshold": thr, "teacher_mode": teacher, "teacher_simulated": sim and teacher_used,
            "total_ms": _r(total, 3), "stages": stages, "result": {k: res[k] for k in ("intent_vertical", "confidence", "routing_target", "hard_filters",
                    "exclude_filters", "soft_boosts", "filter_mode", "residual_semantic_query", "execution_path", "matched_count")},
            "token_spans": res["token_spans"]}


# ---------------------------------------------------------------------------------------------- population metrics
def _load_rows(limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    for s in ("test", "ood_test"):
        rows += [json.loads(l) for l in open(path("data", f"{s}.jsonl"), encoding="utf-8") if l.strip()]
    return rows[:limit] if limit else rows


def _ranker(vertical: str) -> str:
    return CFG["router"]["rankers"][vertical]


def _oracle(router: QURouter, rows: list[dict[str, Any]]) -> list[dict[str, Any] | None]:
    """Run the pipeline on clean text with gold tags + gold vertical (no fallback)."""
    saved = router.max_tokens
    router.max_tokens = 10**6
    outs: list[dict[str, Any] | None] = []
    try:
        for r in rows:
            n = router.norm.normalize(" ".join(r["tokens"]))
            if len(n.tokens) != len(r["tags"]):
                outs.append(None)
                continue
            probs = np.zeros(len(VERTICALS)); probs[VERTICALS.index(r["vertical"])] = 1.0
            outs.append(router._postprocess(" ".join(r["tokens"]), n, StudentOutput(probs, list(r["tags"])), False, 0.0))
    finally:
        router.max_tokens = saved
    return outs


def _constraints(res: dict[str, Any]) -> dict[str, Any]:
    c = {**res["soft_boosts"], **res["hard_filters"]}
    return {k: v for k, v in c.items() if k in ("category", "color", "material", "brand", "price_min", "price_max")}


def _satisfies(item: dict[str, Any], hard: dict[str, Any], exclude: dict[str, list[str]]) -> bool:
    for k in ("category", "color", "material", "brand"):
        if k in hard and item[k] not in (hard[k] if isinstance(hard[k], list) else [hard[k]]):
            return False
    if "price_min" in hard and item["price"] < hard["price_min"]:
        return False
    if "price_max" in hard and item["price"] > hard["price_max"]:
        return False
    for k, ex in exclude.items():
        f = item.get(k if k != "attribute" else "attributes")
        if f is not None and any(e in (f if isinstance(f, list) else [f]) for e in ex):
            return False
    return True


def population_metrics(router: QURouter, rows: list[dict[str, Any]], oracle: list[dict[str, Any] | None], threshold: float,
                       teacher: str, noise: float = 0.0, select: str = "all", seed: int = 13) -> dict[str, Any]:
    """Stage metrics for one flow. `select` picks the flow's own sub-population from the rows after the run."""
    r = _variant(router, teacher)
    rng = random.Random(seed)
    queries, golds = [], []
    for row in rows:
        rw = Row(list(row["tokens"]), list(row["tags"]), row["vertical"])
        if noise:
            rw = add_typos(rng, rw, noise)
        queries.append(" ".join(rw.tokens))
        golds.append(row)
    n_all = len(rows)

    # stage 1
    t = time.perf_counter()
    norms = [r.norm.normalize(q) for q in queries]
    ms_norm = (time.perf_counter() - t) * 1000 / n_all
    # stage 2 (student only, batched)
    words = [n.tokens or ["?"] for n in norms]
    t = time.perf_counter()
    outs: list[StudentOutput] = []
    for i in range(0, n_all, 64):
        outs += r.backend.infer(words[i:i + 64])
    ms_inf = (time.perf_counter() - t) * 1000 / n_all
    # whole router
    t = time.perf_counter()
    results: list[dict[str, Any]] = []
    for i in range(0, n_all, 64):
        results += r.parse_batch(queries[i:i + 64], True, threshold)
    ms_total = (time.perf_counter() - t) * 1000 / n_all

    def keep(i: int) -> bool:
        res, o = results[i], oracle[i]
        if o is None or len(norms[i].tokens) != len(golds[i]["tags"]):
            return False
        if select == "confident":
            return not res["fallback_reasons"]
        if select == "teacher":
            return res["execution_path"] == "teacher_qwen3_fallback"
        if select == "downgraded":
            return res["filter_mode"] == "soft_boost" or (bool(res["fallback_reasons"]) and res["execution_path"] != "teacher_qwen3_fallback")
        if select == "general":
            return golds[i]["vertical"] == "general_fallback"
        return True

    idx = [i for i in range(n_all) if keep(i)]
    n = len(idx)
    if n == 0:
        return {"population": 0, "population_share": 0.0, "stages": [{"stage": s, "metrics": {}} for s in STAGES]}
    gold_tags = [golds[i]["tags"] for i in idx]
    stu_tags = [outs[i].tags[: len(golds[i]["tags"])] for i in idx]
    stu_probs = np.array([outs[i].probs for i in idx])
    res_i = [results[i] for i in idx]
    ora_i = [oracle[i] for i in idx]

    # stage metrics
    changed = [norms[i].text != queries[i].lower().strip() for i in idx]
    integrity = [all(norms[i].text[w.start:w.end] == w.text for w in norms[i].words) for i in idx]
    s1 = {"mean_ms_per_query": _r(ms_norm, 3), "tokens_corrected_rate": _r(np.mean(changed)), "offset_integrity": _r(np.mean(integrity))}
    acc = np.mean([VERTICALS[int(np.argmax(p))] == golds[i]["vertical"] for p, i in zip(stu_probs, idx)])
    conf = stu_probs.max(1)
    s2 = {"backend": r.backend.name, "mean_ms_per_query_batched": _r(ms_inf, 3), "intent_accuracy": _r(acc),
          "entity_span_f1": _r(span_f1(gold_tags, stu_tags)), "mean_confidence": _r(conf.mean()), f"share_below_{threshold:.2f}": _r(np.mean(conf < threshold))}
    reasons = [x["fallback_reasons"] for x in res_i]
    s3 = {"trigger_rate": _r(np.mean([bool(x) for x in reasons])),
          "by_confidence": _r(np.mean([any("confidence" in y for y in x) for x in reasons])),
          "by_length_gt_18": _r(np.mean([any("tokens" in y for y in x) for x in reasons])),
          "teacher_used_rate": _r(np.mean([x["execution_path"] == "teacher_qwen3_fallback" for x in res_i])),
          "soft_downgrade_rate": _r(np.mean([x["filter_mode"] == "soft_boost" for x in res_i])), "teacher": teacher + (" (not Qwen)" if teacher == "simulated" else "")}
    ents = [e for x in res_i for e in x["entities"] if e.get("source") != "regex_fallback"]
    non_occ = [e for e in ents if e["label"] != "OCCASION"] or [{"canonical": 1, "label": "x"}]
    prices = [e for e in ents if e["label"] == "PRICE_EXPR"]
    meth = [e.get("ground_method") for e in ents if e.get("ground_method")]
    hard_em = np.mean([x["hard_filters"] == o["hard_filters"] for x, o in zip(res_i, ora_i)])
    recall = []
    for x, o in zip(res_i, ora_i):
        oc, xc = _constraints(o), _constraints(x)
        if oc:
            recall.append(np.mean([k in xc and xc[k] == v for k, v in oc.items()]))
    s4 = {"entity_ground_coverage": _r(np.mean([e.get("canonical") is not None for e in non_occ])),
          "price_parse_rate": _r(np.mean([e.get("canonical") is not None for e in prices])) if prices else None,
          "fuzzy_or_cosine_share": _r(np.mean([m in ("fuzzy", "cosine") for m in meth])) if meth else 0.0,
          "hard_filter_exact_match": _r(hard_em), "constraint_recall_hard_or_soft": _r(np.mean(recall)) if recall else None,
          "exclude_exact_match": _r(np.mean([x["exclude_filters"] == o["exclude_filters"] for x, o in zip(res_i, ora_i)])),
          "residual_exact_match": _r(np.mean([x["residual_semantic_query"] == o["residual_semantic_query"] for x, o in zip(res_i, ora_i)])),
          "ranker_accuracy": _r(np.mean([x["routing_target"] == _ranker(golds[i]["vertical"]) for x, i in zip(res_i, idx)])),
          "routed_to_general_rate": _r(np.mean([x["routing_target"] == _ranker("general_fallback") for x in res_i])),
          "mean_ms_per_query_end_to_end": _r(ms_total, 3)}
    prec, naive_zero = [], []
    for x, o, i in zip(res_i, ora_i, idx):
        if x["matched_catalog_preview"]:
            prec.append(np.mean([_satisfies(it, o["hard_filters"], o["exclude_filters"]) for it in x["matched_catalog_preview"]]))
        naive_zero.append(router.catalog.naive(queries[i])[1] == 0)
    s5 = {"zero_result_rate_routed": _r(np.mean([x["matched_count"] == 0 for x in res_i])),
          "zero_result_rate_naive_keyword": _r(np.mean(naive_zero)),
          "zero_result_rate_oracle": _r(np.mean([o["matched_count"] == 0 for o in ora_i])),
          "mean_matches": _r(np.mean([x["matched_count"] for x in res_i]), 1),
          "precision_at_8_vs_oracle_constraints": _r(np.mean(prec)) if prec else None}
    return {"population": n, "population_share": _r(n / n_all), "stages": [
        {"stage": STAGES[0], "metrics": s1}, {"stage": STAGES[1], "metrics": s2}, {"stage": STAGES[2], "metrics": s3},
        {"stage": STAGES[3], "metrics": s4}, {"stage": STAGES[4], "metrics": s5}]}


SELECT = {"A": "confident", "B": "teacher", "C": "downgraded", "D": "general", "E": "all"}
NOISE = {"E": 0.5}


def overall(router: QURouter, rows: list[dict[str, Any]], oracle: list[dict[str, Any] | None], flows: list[dict[str, Any]]) -> dict[str, Any]:
    qs = [" ".join(r["tokens"]) for r in rows]
    lat = []
    for q in qs[:150]:
        t = time.perf_counter()
        router.parse(q, use_llm_fallback=False)
        lat.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    for i in range(0, len(qs), 64):
        router.parse_batch(qs[i:i + 64], False)
    qps = len(qs) / (time.perf_counter() - t)
    allm = population_metrics(router, rows, oracle, router.threshold, "offline")["stages"]
    flat = {k: v for s in allm for k, v in s["metrics"].items()}
    return {
        "rows_evaluated": len(rows), "backend": router.backend.name, "threshold": router.threshold,
        "headline": {"intent_accuracy": flat.get("intent_accuracy"), "entity_span_f1": flat.get("entity_span_f1"),
                     "hard_filter_exact_match": flat.get("hard_filter_exact_match"), "exclude_exact_match": flat.get("exclude_exact_match"),
                     "residual_exact_match": flat.get("residual_exact_match"), "ranker_accuracy": flat.get("ranker_accuracy"),
                     "zero_result_rate_routed": flat.get("zero_result_rate_routed"), "zero_result_rate_naive_keyword": flat.get("zero_result_rate_naive_keyword"),
                     "precision_at_8_vs_oracle_constraints": flat.get("precision_at_8_vs_oracle_constraints"),
                     "fallback_trigger_rate": flat.get("trigger_rate")},
        "latency_single_query_ms": {"p50": _r(PCT(lat, 50), 2), "p95": _r(PCT(lat, 95), 2), "p99": _r(PCT(lat, 99), 2), "mean": _r(np.mean(lat), 2)},
        "throughput_qps_batched": _r(qps, 1),
        "per_flow": [{"id": f["id"], "name": f["name"], "population": f["population"], "population_share": f["population_share"],
                      "teacher": f["teacher"], "threshold": f["threshold"], "noise_p": f["noise_p"]} for f in flows],
    }


def run_all_flows(router: QURouter | None = None, limit: int | None = None, save: bool = True) -> dict[str, Any]:
    router = router or QURouter()
    rows = _load_rows(limit)
    oracle = _oracle(router, rows)
    flows = []
    for fd in FLOWS:
        pm = population_metrics(router, rows, oracle, fd["threshold"], fd["teacher"], NOISE.get(fd["id"], 0.0), SELECT[fd["id"]])
        examples = [trace_query(router, e["query"], e.get("threshold", fd["threshold"]), fd["teacher"]) for e in fd["examples"]]
        flows.append({"id": fd["id"], "name": fd["name"], "description": fd["description"], "threshold": fd["threshold"],
                      "teacher": fd["teacher"] + (" (not Qwen)" if fd["teacher"] == "simulated" else ""), "noise_p": NOISE.get(fd["id"], 0.0),
                      "diagram": fd["diagram"], "population": pm["population"], "population_share": pm["population_share"],
                      "stages": pm["stages"], "examples": examples})
    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "gpu": gpu_stats().get("device_name", "cpu"),
              "data": "test + ood_test held-out sets (synthetic, template-labelled)", "teacher_note":
              "No real qwen3-vl-30b-a3b-instruct server was reachable; flow B uses a SIMULATED teacher (dictionary tagger). Its accuracy and latency say nothing about real Qwen.",
              "overall": overall(router, rows, oracle, flows), "flows": flows}
    if save:
        (out_dir("metrics") / "flows_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report


def load_report() -> dict[str, Any] | None:
    p = out_dir("metrics") / "flows_report.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


if __name__ == "__main__":
    rep = run_all_flows()
    print(json.dumps(rep["overall"], indent=2))
    for f in rep["flows"]:
        print(f["id"], f["name"], "population", f["population"], f"({f['population_share']:.1%})")
