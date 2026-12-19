"""Model / variant comparison across flows -> outputs/metrics/model_comparison.json (feeds the presentation)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, T5ForConditionalGeneration

from src.config import load_config, out_path
from src.evaluation.evaluator import eval_autocomplete, pct, token_f1
from src.models.prefix_trie import PrefixTrie
from src.services import load_services

OFF_CATALOG = ["quantum flux capacitor", "organic dog treats", "baby stroller", "gluten free pasta", "diamond engagement ring",
               "electric guitar strings", "car tire pressure gauge", "prescription sunglasses lenses", "wedding invitation cards",
               "fish tank filter", "garden hose nozzle", "pregnancy test kit", "acoustic guitar", "lego star wars set",
               "protein powder vanilla", "vinyl record player", "leather office chair", "scented candles lavender", "kids puzzle 100 pieces",
               "toddler potty training seat", "nespresso capsules", "vitamin c serum", "snow tires", "hamster cage", "typewriter ribbon",
               "telescope tripod", "fishing rod reel", "baby formula", "electric scooter", "drone propellers", "violin rosin",
               "rice cooker inner pot", "pickleball paddle", "cat litter", "tennis racket strings", "ukulele", "chess board", "soldering iron",
               "ceiling fan remote", "oven mitts"]
STAGES = ("trie", "t5", "faiss", "llm")


def dead_end_rate(trie, qlog, n=1500, seed=0):
    pool = qlog[(qlog.catalog_hit_count > 0) & (qlog["query"].str.len() >= 8)]
    qs = pool.sample(n, weights=pool.impressions, replace=True, random_state=seed)["query"]
    tot = dead = 0
    for q in qs:
        for L in (3, 4, 5, 6):
            for s in trie.suggest(q[:L], 5, True):
                tot += 1
                dead += s["catalog_hit_count"] == 0 or s["in_stock_ratio"] < 0.1
    return dead / max(tot, 1)


def autocomplete_variants(cfg, qlog):
    t = cfg["trie"]
    base_w = t["weights"]
    V = {"Impressions only": ({"w1": 1, "w2": 0, "w3": 0, "w4": 0}, "drop", 0.01),
         "+ CTR": ({"w1": 1, "w2": base_w["w2"], "w3": 0, "w4": 0}, "drop", 0.01),
         "+ CTR + CVR": ({"w1": 1, "w2": base_w["w2"], "w3": base_w["w3"], "w4": 0}, "drop", 0.01),
         "Composite w1-w4 (production)": (base_w, "drop", 0.01),
         "Composite, guardrail OFF": (base_w, "downrank", 1.0)}
    out = {}
    for name, (w, mode, fac) in V.items():
        tr = PrefixTrie(w, t["top_k"], t["min_in_stock"], mode, fac, t["max_edit_distance"]).build(qlog)
        r = eval_autocomplete(tr, qlog, 1200, cfg["seed"])
        out[name] = {"mrr5": r["prefix_mrr_at_5"], "ndcg5": r["ndcg_at_5"], "ksr": r["keystroke_savings_rate"],
                     "typo_recovery": r["typo_prefix_recovery_rate_fuzzy"], "typo_recovery_no_fuzzy": r["typo_prefix_recovery_rate_no_fuzzy"],
                     "dead_end_rate": dead_end_rate(tr, qlog), "p95_ms": r["latency_ms"]["p95"]}
        print("AC", name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
    return out


def standalone_matrix(svc, test):
    eng = svc.engine
    rows = []
    for s, t, kind in zip(test.source, test.target, test.corruption):
        for st in STAGES:
            r = eng.reformulate(s, st, force_llm=True)
            ok = r["winning_stage"] == st
            rows.append(dict(stage=st, kind=kind, ok=ok, em=ok and r["rewritten_query"] == t,
                             f1=token_f1(r["rewritten_query"], t) if ok else 0.0, sim=r["semantic_similarity"], ms=r["total_latency_ms"]))
    df = pd.DataFrame(rows)
    out = {"overall": {}, "by_kind": {}}
    for st, g in df.groupby("stage"):
        out["overall"][st] = {"rescue": g.ok.mean(), "em": g.em.mean(), "f1_rescued": g[g.ok].f1.mean(), "sim_mean": g[g.ok].sim.mean(),
                              "p50_ms": g.ms.median(), "p95_ms": g.ms.quantile(.95)}
    for (st, k), g in df.groupby(["stage", "kind"]):
        out["by_kind"].setdefault(k, {})[st] = {"rescue": g.ok.mean(), "em": g.em.mean(), "n": len(g)}
    return out


def t5_zero_shot(svc, test, n=250):
    df = test.sample(n, random_state=7)
    dev = svc.t5.device
    tok = AutoTokenizer.from_pretrained("t5-small")
    mdl = T5ForConditionalGeneration.from_pretrained("t5-small").to(dev).eval()
    ok = em = 0
    for s, t in zip(df.source, df.target):
        enc = tok("reformulate: " + s, return_tensors="pt").to(dev)
        with torch.no_grad():
            o = mdl.generate(**enc, num_beams=4, num_return_sequences=4, max_new_tokens=32)
        cands = [(x, 1.0) for x in tok.batch_decode(o, skip_special_tokens=True)]
        val = svc.engine._validate(s, cands, 1)
        w = next((v for v in val if v["accepted"]), None)
        ok += bool(w); em += bool(w and w["candidate"] == t)
    ft = [svc.engine.reformulate(s, "t5")["winning_stage"] == "t5" for s in df.source]
    fe = [svc.engine.reformulate(s, "t5")["rewritten_query"] == t for s, t in zip(df.source, df.target)]
    return {"n": n, "zero_shot": {"rescue": ok / n, "em": em / n}, "fine_tuned": {"rescue": float(np.mean(ft)), "em": float(np.mean(fe))},
            "no_rewrite_baseline": {"rescue": 0.0, "em": 0.0}}


def threshold_sweep(svc, test, n=300):
    eng = svc.engine
    df = test.sample(n, random_state=11)
    orig = eng.threshold
    out = {}
    for thr in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9):
        eng.threshold = thr
        rs = [eng.reformulate(s) for s in df.source]
        resc = [r["winning_stage"] in STAGES for r in rs]
        em = [r["rewritten_query"] == t for r, t in zip(rs, df.target)]
        off = [eng.reformulate(q)["winning_stage"] in STAGES for q in OFF_CATALOG]
        out[str(thr)] = {"rescue": float(np.mean(resc)), "em": float(np.mean(em)), "false_rescue_off_catalog": float(np.mean(off)),
                         "off_catalog_unresolved": 1 - float(np.mean(off))}
        print("THR", thr, {k: round(v, 3) for k, v in out[str(thr)].items()}, flush=True)
    eng.threshold = orig
    return out


def flow_extras(svc, test, qlog):
    eng = svc.engine
    clean = qlog[qlog.catalog_hit_count > 0]["query"].sample(300, random_state=3).tolist()
    typo = svc.trie  # latency for fuzzy fallback vs clean walk
    cl, fz = [], []
    for q in clean:
        p = q[:6]
        t0 = time.perf_counter(); typo.suggest(p, 8, False); cl.append((time.perf_counter() - t0) * 1000)
        bad = p[:2] + p[3] + p[2] + p[4:]
        t0 = time.perf_counter(); typo.suggest(bad, 8, True); fz.append((time.perf_counter() - t0) * 1000)
    batch = test.head(300)
    t0 = time.perf_counter()
    rs = [eng.reformulate(s) for s in batch.source]
    dt = time.perf_counter() - t0
    def nodes(n):
        return 1 + sum(nodes(c) for c in n.children.values())
    import sys as _s; _s.setrecursionlimit(10000)
    return {"clean_prefix_ms": pct(cl), "typo_prefix_fuzzy_ms": pct(fz), "batch_qps": len(batch) / dt, "batch_n": len(batch),
            "batch_rescue": float(np.mean([r["winning_stage"] in STAGES for r in rs])), "trie_nodes": nodes(svc.trie.root),
            "trie_queries": len(svc.trie.records)}


def main():
    cfg = load_config()
    svc = load_services(cfg)
    qlog = pd.read_csv(out_path("data", "query_log.csv"))
    test = pd.read_csv(out_path("data", "pairs_test.csv"))
    res = {"autocomplete_variants": autocomplete_variants(cfg, qlog)}
    res["standalone"] = standalone_matrix(svc, test); print("standalone done", flush=True)
    res["t5_vs_zero_shot"] = t5_zero_shot(svc, test)
    res["threshold_sweep"] = threshold_sweep(svc, test)
    res["flow_extras"] = flow_extras(svc, test, qlog)
    out_path("metrics", "model_comparison.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
