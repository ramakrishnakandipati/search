"""End-to-end flow catalogue (8 flows, >=2 worked examples each) with per-stage and overall metrics.

`python -m src.flows` runs every flow on the real artifacts and writes outputs/metrics/flows_report.json,
which the Streamlit 'End-to-End Flows' tab and the README read.
"""
from __future__ import annotations

import json
import random
import time

import numpy as np
import pandas as pd

from src.config import out_path
from src.data.synthetic_generator import typo_word
from src.evaluation.evaluator import pct, token_f1

STAGES = ("trie", "t5", "faiss", "llm")
OFF_CATALOG = ["quantum flux capacitor", "organic dog treats", "baby stroller", "gluten free pasta", "diamond engagement ring",
               "electric guitar strings", "car tire pressure gauge", "prescription sunglasses lenses", "wedding invitation cards",
               "fish tank filter", "garden hose nozzle", "pregnancy test kit", "acoustic guitar", "lego star wars set",
               "protein powder vanilla", "vinyl record player", "leather office chair", "scented candles lavender", "kids puzzle 100 pieces",
               "toddler potty training seat", "nespresso capsules", "vitamin c serum", "snow tires", "hamster cage", "typewriter ribbon",
               "telescope tripod", "fishing rod reel", "baby formula", "electric scooter", "drone propellers", "violin rosin",
               "rice cooker inner pot", "pickleball paddle", "cat litter", "tennis racket strings", "ukulele", "chess board", "soldering iron",
               "ceiling fan remote", "oven mitts"]

CASCADE_STAGES = [
    ("trie", "1 · Trie + SymSpell", "Compound-aware spelling / word-split correction against the query-log vocabulary"),
    ("t5", "2 · T5-small (GPU)", "Fine-tuned seq2seq beam search (4 beams) → ranked rewrites with confidence"),
    ("faiss", "3 · FAISS nearest query", "BGE-small embedding → nearest proven high-yield query"),
    ("llm", "4 · Qwen3-VL / rules", "Deep relaxation (typo_fix, relaxed_queries, synonyms); rule fallback when the server is offline"),
]
VALIDATE = ("validate", "✓ Validate", "Every candidate needs catalog hits ≥ 1 AND cosine similarity to the original ≥ 0.70")

FLOWS = [
    dict(id="A", name="Typeahead — clean prefix", kind="autocomplete", tier="Tier 1",
         summary="User types a correct prefix; the radix trie returns the precomputed CTR/CVR/stock-ranked top-k.",
         stages=[("normalize", "1 · Normalize", "Lower-case, collapse whitespace"),
                 ("walk", "2 · Radix walk", "O(prefix length) descent to the matching node"),
                 ("topk", "3 · Read top-k", "Precomputed candidates ranked by w1·log(impr)+w2·CTR+w3·CVR+w4·stock"),
                 ("guard", "4 · Guardrail", "Zero-hit / out-of-stock queries were already suppressed at build time")],
         examples=["wireless head", "trail run"]),
    dict(id="B", name="Typeahead — typo prefix", kind="autocomplete", tier="Tier 1",
         summary="Prefix is misspelled; exact walk misses, SymSpell repairs tokens (last token via prefix dictionary) and the trie is re-walked.",
         stages=[("walk", "1 · Exact walk", "Fast path; misses on a typo"),
                 ("fuzzy", "2 · SymSpell repair", "Edit distance ≤ 2 (≤ 1 for short tokens) per token"),
                 ("rewalk", "3 · Re-walk", "Walk the corrected prefix and merge below exact hits"),
                 ("topk", "4 · Return top-k", "Marked fuzzy=true with the matched prefix")],
         examples=["wirles headp", "runnign sh"]),
    dict(id="C", name="Voice-to-text / phonetic errors", kind="cascade", corruption="phonetic", tier="Tier 2",
         summary="Homophones and split/merged words ('bow flex dumb bells') are fixed by compound correction at stage 1.",
         examples=["bow flex dumb bells", "noice canceling head phones"]),
    dict(id="D", name="Keyboard typos", kind="cascade", corruption="typo", tier="Tier 2",
         summary="Adjacent-key, swapped, dropped or doubled characters; mostly fixed by SymSpell, leftovers by T5 / FAISS.",
         examples=["runnign shos", "waterprof jaket mens"]),
    dict(id="E", name="Over-constrained queries", kind="cascade", corruption="overconstrained", tier="Tier 2",
         summary="Too many attributes (size, unusual colour, price) → zero hits. T5 learns to drop the unsatisfiable constraints.",
         examples=["mens size 11.5 waterproof neon yellow goretex trail running shoes under $40",
                   "size 8 hot pink lightweight yoga mat under $20"]),
    dict(id="F", name="Over-constrained + typos", kind="cascade", corruption="overconstrained+typo", tier="Tier 2",
         summary="Both problems at once — the hardest realistic case.",
         examples=["womens size 8.5 trial runing shoes hot pink under $30", "kids size 3 electrick blue hiking botts under $25"]),
    dict(id="G", name="Off-catalog query (must stay unresolved)", kind="cascade", corruption="off_catalog", tier="Tier 2",
         summary="Products the shop does not sell. The drift guardrail should refuse every rewrite instead of showing unrelated items.",
         examples=["quantum flux capacitor", "baby stroller"]),
    dict(id="H", name="Batch zero-result log analysis", kind="batch", tier="Tier 2",
         summary="Replay a CSV of failed searches through the cascade, report rescue rate, stage mix and throughput.",
         examples=[["runnign shos", "noice canceling head phones", "size 9 neon green waterproof hiking boots under $50", "quantum flux capacitor"],
                   ["bow flex dumb bells", "bluetoth speker", "womens size 7 hot pink yoga mat under $15", "baby stroller"]]),
]


def _trace_stats(results: list[dict], thr: float) -> dict:
    out = {}
    for st, label, desc in CASCADE_STAGES:
        reached = won = rej_drift = rej_hits = ncand = 0
        lat, cand_sims = [], []
        for r in results:
            for t in r["trace"]:
                if t["stage"] != st or t.get("skipped"):
                    continue
                reached += 1
                lat.append(t["latency_ms"])
                ncand += t["n_candidates"]
                for c in t["candidates"]:
                    if not c["accepted"]:
                        if c["hit_count"] >= 1:
                            rej_drift += 1
                        else:
                            rej_hits += 1
                    cand_sims.append(c["similarity"])
            won += r["winning_stage"] == st
        out[st] = {"label": label, "description": desc, "reached": reached, "won": won,
                   "win_rate_of_reached": won / reached if reached else None, "avg_candidates": ncand / reached if reached else 0,
                   "rejected_no_hits": rej_hits, "rejected_by_drift_guardrail": rej_drift,
                   "latency_ms": pct(lat) if lat else None}
    return out


def _run_cascade(svc, queries: list[str]) -> list[dict]:
    return [svc.engine.reformulate(q) for q in queries]


def _example(svc, flow: dict, ex) -> dict:
    eng = svc.engine
    if flow["kind"] == "autocomplete":
        res, ms = eng.autocomplete(ex, 5, True)
        exact, ms0 = (svc.trie.suggest(ex, 5, False), None)
        return {"input": ex, "suggestions": res, "exact_walk_hits": len(exact), "latency_ms": ms}
    if flow["kind"] == "batch":
        rs = [eng.reformulate(q) for q in ex]
        return {"input": ex, "rows": [{"query": q, "stage": r["winning_stage"], "rewrite": r["rewritten_query"],
                                       "similarity": r["semantic_similarity"], "ms": r["total_latency_ms"]} for q, r in zip(ex, rs)]}
    r = eng.reformulate(ex)
    return {"input": ex, "result": r}


def build_flows_report(svc, cfg: dict, test: pd.DataFrame | None = None, qlog: pd.DataFrame | None = None) -> dict:
    eng, trie = svc.engine, svc.trie
    test = test if test is not None else pd.read_csv(out_path("data", "pairs_test.csv"))
    qlog = qlog if qlog is not None else pd.read_csv(out_path("data", "query_log.csv"))
    rng = random.Random(cfg["seed"])
    thr = cfg["semantic"]["drift_threshold"]
    eng.reformulate(test.source.iloc[0])  # warm-up
    flows = {}

    # ---- Flow A / B: typeahead sub-stage metrics
    pool = qlog[(qlog.catalog_hit_count > 0) & (qlog.in_stock_ratio >= 0.1) & (qlog["query"].str.len() >= 8)]
    qs = pool.sample(600, weights=pool.impressions, replace=True, random_state=cfg["seed"])["query"].tolist()
    walk, topk_cov, tot = [], 0, 0
    for q in qs:
        p = q[: max(int(len(q) * 0.6), 4)]
        t0 = time.perf_counter(); r = trie.suggest(p, 8, False); walk.append((time.perf_counter() - t0) * 1000)
        topk_cov += bool(r); tot += 1
    t0 = time.perf_counter()
    for q in qs[:200]:
        trie.suggest(q[:6], 8, False)
    norm_ms = (time.perf_counter() - t0) / 200 * 1000
    flows["A"] = {"stage_metrics": {
        "normalize": {"metric": "included in walk", "latency_ms": None},
        "walk": {"metric": "prefix coverage (≥1 suggestion)", "value": topk_cov / tot, "latency_ms": pct(walk)},
        "topk": {"metric": "top-k precomputed → O(1) read", "value": None, "latency_ms": None},
        "guard": {"metric": "queries suppressed at build", "value": len(trie.suppressed), "of": len(trie.records), "latency_ms": None}}}

    rep = json.loads(out_path("metrics", "evaluation_report.json").read_text(encoding="utf-8"))
    ac = rep["autocomplete"]
    flows["A"]["overall"] = {"Prefix MRR@5": ac["prefix_mrr_at_5"], "NDCG@5": ac["ndcg_at_5"], "Keystroke savings": ac["keystroke_savings_rate"],
                             "p50 ms": ac["latency_ms"]["p50"], "p95 ms": ac["latency_ms"]["p95"], "p99 ms": ac["latency_ms"]["p99"]}
    ex_ms, fz_ms, rec_f, rec_n, miss, n = [], [], 0, 0, 0, 0
    for q in qs:
        L = max(int(len(q) * 0.6), 6)
        pref = q[:L]
        ws = pref.split(" ")
        cand = [i for i, w in enumerate(ws) if len(w) >= 4]
        if not cand:
            continue
        i = rng.choice(cand); bad = ws.copy(); bad[i] = typo_word(ws[i], rng); bad = " ".join(bad)
        if bad == pref:
            continue
        clean = {s["suggestion"] for s in trie.suggest(pref, 5, False)}
        if not clean:
            continue
        n += 1
        t0 = time.perf_counter(); ex_r = trie.suggest(bad, 5, False); ex_ms.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter(); fz_r = trie.suggest(bad, 5, True); fz_ms.append((time.perf_counter() - t0) * 1000)
        miss += not ex_r
        rec_n += bool(clean & {s["suggestion"] for s in ex_r}); rec_f += bool(clean & {s["suggestion"] for s in fz_r})
    flows["B"] = {"stage_metrics": {
        "walk": {"metric": "exact walk returns nothing", "value": miss / n, "latency_ms": pct(ex_ms)},
        "fuzzy": {"metric": "SymSpell + re-walk overhead (ms, full fuzzy path)", "value": None, "latency_ms": pct(fz_ms)},
        "rewalk": {"metric": "typo-prefix recovery (fuzzy)", "value": rec_f / n, "latency_ms": None},
        "topk": {"metric": "recovery without fuzzy (baseline)", "value": rec_n / n, "latency_ms": None}},
        "overall": {"Typo-prefix recovery (fuzzy)": rec_f / n, "Recovery without fuzzy": rec_n / n, "Exact-walk miss rate": miss / n,
                    "Trials": n, "p95 fuzzy path ms": float(np.percentile(fz_ms, 95))}}

    # ---- Flows C-G: cascade runs
    all_rows = {}
    for f in FLOWS:
        if f["kind"] != "cascade":
            continue
        if f["corruption"] == "off_catalog":
            df = pd.DataFrame({"source": OFF_CATALOG, "target": [None] * len(OFF_CATALOG)})
        else:
            df = test[test.corruption == f["corruption"]]
        t0 = time.perf_counter()
        rs = _run_cascade(svc, df.source.tolist())
        dt = time.perf_counter() - t0
        resc = [r["winning_stage"] in STAGES for r in rs]
        stats = _trace_stats(rs, thr)
        ov = {"Queries": len(rs), "Rescue rate": float(np.mean(resc)), "p50 ms (end-to-end)": float(np.median([r["total_latency_ms"] for r in rs])),
              "p95 ms (end-to-end)": float(np.percentile([r["total_latency_ms"] for r in rs], 95)), "Throughput q/s": len(rs) / dt}
        if f["corruption"] == "off_catalog":
            ov["Correctly left unresolved"] = 1 - ov["Rescue rate"]
        else:
            tg = df.target.tolist()
            ov["Exact match"] = float(np.mean([r["rewritten_query"] == t for r, t in zip(rs, tg)]))
            ov["Token F1"] = float(np.mean([token_f1(r["rewritten_query"], t) if r["rewritten_query"] else 0 for r, t in zip(rs, tg)]))
            ov["Mean similarity"] = float(np.nanmean([r["semantic_similarity"] or np.nan for r in rs]))
        ov["Stage attribution"] = {s: sum(r["winning_stage"] == s for r in rs) for s in STAGES + ("unresolved",)}
        flows[f["id"]] = {"stage_metrics": stats, "overall": ov}
        all_rows[f["id"]] = rs

    # ---- Flow H: batch
    batch = test.sample(300, random_state=cfg["seed"])
    svc.matcher._cache.clear()  # cold embedding cache so batch latency is comparable with the other flows
    t0 = time.perf_counter()
    rs = _run_cascade(svc, batch.source.tolist())
    dt = time.perf_counter() - t0
    flows["H"] = {"stage_metrics": _trace_stats(rs, thr),
                  "overall": {"Queries": len(rs), "Rescue rate": float(np.mean([r["winning_stage"] in STAGES for r in rs])),
                              "Throughput q/s": len(rs) / dt, "p50 ms (end-to-end)": float(np.median([r["total_latency_ms"] for r in rs])),
                              "Exact match": float(np.mean([r["rewritten_query"] == t for r, t in zip(rs, batch.target)])),
                              "Stage attribution": {s: sum(r["winning_stage"] == s for r in rs) for s in STAGES + ("unresolved",)}}}

    # ---- examples
    for f in FLOWS:
        flows[f["id"]]["examples"] = [_example(svc, f, ex) for ex in f["examples"]]
        flows[f["id"]].update({k: f[k] for k in ("name", "kind", "tier", "summary")})

    summary = [{"flow": f["id"], "name": f["name"], "tier": f["tier"], **{k: v for k, v in flows[f["id"]]["overall"].items() if k != "Stage attribution"}}
               for f in FLOWS]
    report = {"flows": flows, "overall": {"autocomplete": ac, "reformulation": {k: v for k, v in rep["reformulation"].items() if k != "by_corruption"},
                                          "by_corruption": rep["reformulation"]["by_corruption"], "sla": rep["sla"]}, "summary_rows": summary}
    out_path("metrics", "flows_report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


if __name__ == "__main__":
    from src.services import load_services
    from src.config import load_config
    cfg = load_config()
    r = build_flows_report(load_services(cfg), cfg)
    for row in r["summary_rows"]:
        print(row)
