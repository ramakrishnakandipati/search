"""Offline evaluation of Tier 1 autocomplete and Tier 2 reformulation; writes outputs/metrics/*."""
from __future__ import annotations

import json
import math
import random
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from src.config import out_path
from src.data.synthetic_generator import typo_word
from src.utils.gpu_utils import cuda_info
from src.utils.logger import get_logger

log = get_logger("eval")


def pct(a, ps=(50, 95, 99)):
    a = np.asarray(a, dtype=float)
    return {f"p{p}": float(np.percentile(a, p)) if len(a) else None for p in ps} | {"mean": float(a.mean()) if len(a) else None, "n": int(len(a))}


def token_f1(pred: str, ref: str) -> float:
    p, r = pred.split(), ref.split()
    common = sum((Counter(p) & Counter(r)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def corpus_bleu(hyps: list[str], refs: list[str], max_n: int = 4) -> float:
    """Corpus BLEU-4 (single reference, add-1 smoothing for n>1, brevity penalty), 0-100."""
    match, total, hl, rl = [0] * max_n, [0] * max_n, 0, 0
    for h, r in zip(hyps, refs):
        h, r = h.split(), r.split()
        hl += len(h); rl += len(r)
        for n in range(1, max_n + 1):
            hg = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
            rg = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
            match[n - 1] += sum((hg & rg).values()); total[n - 1] += max(len(h) - n + 1, 0)
    if hl == 0:
        return 0.0
    logs = []
    for n in range(max_n):
        m, t = (match[n], total[n]) if n == 0 else (match[n] + 1, total[n] + 1)
        logs.append(math.log(m / t) if m > 0 and t > 0 else -1e9)
    bp = 1.0 if hl > rl else math.exp(1 - rl / hl)
    return 100 * bp * math.exp(sum(logs) / max_n)


# ------------------------------ autocomplete ------------------------------
def eval_autocomplete(trie, qlog: pd.DataFrame, n_q: int, seed: int) -> dict:
    rng = random.Random(seed)
    pool = qlog[(qlog.catalog_hit_count > 0) & (qlog.in_stock_ratio >= trie.min_in_stock) & (qlog["query"].str.len() >= 8)]
    qs = pool.sample(n_q, weights=pool.impressions, replace=True, random_state=seed)["query"].tolist()
    rr, nd, ksr, lat, lat_nofuzzy = [], [], [], [], []
    for q in qs:
        found_at = None
        for L in range(1, len(q)):
            t0 = time.perf_counter()
            sug = trie.suggest(q[:L], 5, True)
            lat.append((time.perf_counter() - t0) * 1000)
            if L < 2:
                continue
            names = [s["suggestion"] for s in sug]
            rank = names.index(q) + 1 if q in names else None
            rr.append(1 / rank if rank else 0.0)
            nd.append(1 / math.log2(rank + 1) if rank else 0.0)
            if rank and found_at is None:
                found_at = L
        saved = (len(q) - (found_at + 1)) / len(q) if found_at is not None else 0.0
        ksr.append(max(saved, 0.0))
    # typo-prefix recovery: 60% prefix with one typo; recovered if any top-5 suggestion appears in the clean-prefix top-5
    rec_f = rec_n = tot = 0
    for q in qs[: min(len(qs), 1000)]:
        L = max(int(len(q) * 0.6), 6)
        pref = q[:L]
        ws = pref.split(" ")
        cand = [i for i, w in enumerate(ws) if len(w) >= 4 and (i < len(ws) - 1 or len(w) >= 5)]
        if not cand:
            continue
        i = rng.choice(cand)
        bad = ws.copy(); bad[i] = typo_word(ws[i], rng)
        badp = " ".join(bad)
        if badp == pref:
            continue
        clean = {s["suggestion"] for s in trie.suggest(pref, 5, False)}
        if not clean:
            continue
        tot += 1
        rec_f += bool(clean & {s["suggestion"] for s in trie.suggest(badp, 5, True)})
        rec_n += bool(clean & {s["suggestion"] for s in trie.suggest(badp, 5, False)})
    return {"n_queries": len(qs), "n_prefix_lookups": len(lat), "prefix_mrr_at_5": float(np.mean(rr)), "ndcg_at_5": float(np.mean(nd)),
            "keystroke_savings_rate": float(np.mean(ksr)), "typo_prefix_recovery_rate_fuzzy": rec_f / max(tot, 1),
            "typo_prefix_recovery_rate_no_fuzzy": rec_n / max(tot, 1), "typo_prefix_trials": tot, "latency_ms": pct(lat)}


# ------------------------------ reformulation ------------------------------
def eval_reformulation(engine, test_pairs: pd.DataFrame, max_q: int, seed: int) -> tuple[dict, pd.DataFrame, dict]:
    df = test_pairs.sample(min(max_q, len(test_pairs)), random_state=seed).reset_index(drop=True)
    rows, stage_lat = [], defaultdict(list)
    cand_acc, cand_rej, llm_sources = [], [], Counter()
    engine.reformulate(df.source[0])  # warm-up (CUDA kernels / caches)
    for s, t, kind in zip(df.source, df.target, df.corruption):
        r = engine.reformulate(s)
        for tr in r["trace"]:
            if tr.get("skipped"):
                continue
            stage_lat[tr["stage"]].append(tr["latency_ms"])
            if tr["stage"] == "t5" and "gpu_ms" in tr:
                stage_lat["t5_gpu_only"].append(tr["gpu_ms"])
            if tr["stage"] == "llm":
                llm_sources[tr.get("llm_source", "?")] += 1
            for c in tr["candidates"]:
                (cand_acc if c["accepted"] else cand_rej).append(c["similarity"])
        rows.append(dict(source=s, target=t, corruption=kind, stage=r["winning_stage"], rewrite=r["rewritten_query"],
                         similarity=r["semantic_similarity"], confidence=r["confidence"], hits=r["rewritten_hit_count"],
                         exact=r["rewritten_query"] == t, f1=token_f1(r["rewritten_query"], t) if r["rewritten_query"] else 0.0,
                         total_ms=r["total_latency_ms"]))
    res = pd.DataFrame(rows)
    n = len(res)
    rescued = res[res.stage.isin(["trie", "t5", "faiss", "llm"])]
    order = ["trie", "t5", "faiss", "llm"]
    remaining, zrr_curve = n, {"baseline": 1.0}
    for st in order:
        remaining -= int((res.stage == st).sum())
        zrr_curve[f"after_{st}"] = remaining / n
    final_pred = res.rewrite.where(res.stage.isin(order), res.source)
    by_kind = {}
    for k, g in res.groupby("corruption"):
        rs = g[g.stage.isin(order)]
        by_kind[k] = {"n": int(len(g)), "rescue_rate": len(rs) / len(g), "exact_match_all": float(g.exact.mean()),
                      "stage_attribution": {s: int((g.stage == s).sum()) for s in order + ["unresolved"]}}
    out = {"n_queries": n, "zrr_before": 1.0, "zrr_after": zrr_curve["after_llm"], "zrr_reduction_pct": 100 * (1 - zrr_curve["after_llm"]),
           "zrr_curve": zrr_curve,
           "stage_attribution_pct": {s: 100 * float((res.stage == s).mean()) for s in order + ["unresolved"]},
           "stage_attribution_count": {s: int((res.stage == s).sum()) for s in order + ["unresolved"]},
           "exact_match_all": float(res.exact.mean()), "exact_match_rescued": float(rescued.exact.mean()) if len(rescued) else 0.0,
           "token_f1_all": float(np.mean([token_f1(p, t) for p, t in zip(final_pred, res.target)])),
           "bleu_all": corpus_bleu(final_pred.tolist(), res.target.tolist()),
           "bleu_baseline_no_rewrite": corpus_bleu(res.source.tolist(), res.target.tolist()),
           "semantic_drift": {**pct(rescued.similarity.dropna()), "min": float(rescued.similarity.min()) if len(rescued) else None,
                              "guardrail_threshold": engine.threshold, "n_candidates_accepted": len(cand_acc), "n_candidates_rejected_by_guardrail_or_hits": len(cand_rej)},
           "by_corruption": by_kind, "llm_stage_sources": dict(llm_sources)}
    lat = {k: pct(v) for k, v in stage_lat.items()}
    return out, res, {"stage_latency": lat, "cand_acc": cand_acc, "cand_rej": cand_rej}


def eval_standalone_stages(engine, test_pairs: pd.DataFrame, n: int, seed: int) -> dict:
    """Each stage run in isolation on the same sample (shows what each tier can do on its own)."""
    df = test_pairs.sample(min(n, len(test_pairs)), random_state=seed + 1)
    out = {}
    for mode in ("trie", "t5", "faiss", "llm"):
        ok = em = 0
        lat, f1s = [], []
        for s, t in zip(df.source, df.target):
            r = engine.reformulate(s, mode, force_llm=True)
            lat.append(r["total_latency_ms"])
            if r["winning_stage"] == mode:
                ok += 1
                em += r["rewritten_query"] == t
                f1s.append(token_f1(r["rewritten_query"], t))
        out[mode] = {"n": len(df), "rescue_rate": ok / len(df), "exact_match_rate": em / len(df),
                     "token_f1_rescued": float(np.mean(f1s)) if f1s else 0.0, "latency_ms": pct(lat)}
    return out


def false_trigger_check(engine, qlog: pd.DataFrame, n: int = 300, seed: int = 0) -> dict:
    qs = qlog[qlog.catalog_hit_count > 0]["query"].sample(n, random_state=seed)
    changed = sum(1 for q in qs if engine.reformulate(q)["winning_stage"] != "none")
    return {"n": n, "unneeded_rewrites": changed}


def run_full_evaluation(svc, cfg: dict, qlog: pd.DataFrame, test_pairs: pd.DataFrame, extra: dict | None = None) -> dict:
    e = cfg["eval"]
    log.info("evaluating autocomplete ...")
    ac = eval_autocomplete(svc.trie, qlog, e["n_autocomplete_queries"], cfg["seed"])
    log.info("evaluating reformulation cascade ...")
    rf, res_df, aux = eval_reformulation(svc.engine, test_pairs, e["max_reform_queries"], cfg["seed"])
    ft = false_trigger_check(svc.engine, qlog)
    standalone = eval_standalone_stages(svc.engine, test_pairs, 250, cfg["seed"])
    sla = {"autocomplete_p95_ms": cfg["sla"]["autocomplete_p95_ms"], "trie_lookup_p99_ms": cfg["sla"]["trie_lookup_p99_ms"],
           "autocomplete_p95_met": ac["latency_ms"]["p95"] <= cfg["sla"]["autocomplete_p95_ms"],
           "trie_lookup_p99_met": ac["latency_ms"]["p99"] <= cfg["sla"]["trie_lookup_p99_ms"]}
    svc.llm.flush()
    report = {"autocomplete": ac, "reformulation": rf, "false_trigger_check": ft, "standalone_stages": standalone, "stage_latency_ms": aux["stage_latency"], "sla": sla,
              "llm_health": svc.llm.health(), "hardware": cuda_info(), "notes": [
                  "Ground truth comes from a synthetic corruption model; absolute numbers reflect that generator.",
                  "When the local Qwen3-VL server is offline the 'llm' stage runs the deterministic rule fallback (see reformulation.llm_stage_sources)."],
              **(extra or {})}
    out_path("metrics", "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    res_df.to_csv(out_path("metrics", "reformulation_eval_rows.csv"), index=False)
    rows = [dict(tier="autocomplete (trie lookup)", **{k: ac["latency_ms"][k] for k in ("n", "mean", "p50", "p95", "p99")})]
    rows += [dict(tier=k, **{kk: v[kk] for kk in ("n", "mean", "p50", "p95", "p99")}) for k, v in aux["stage_latency"].items()]
    pd.DataFrame(rows).round(3).to_csv(out_path("metrics", "latency_benchmarks.csv"), index=False)
    np.save(out_path("metrics", "_cand_sims_acc.npy"), np.array(aux["cand_acc"]))
    np.save(out_path("metrics", "_cand_sims_rej.npy"), np.array(aux["cand_rej"]))
    return report
