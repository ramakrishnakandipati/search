"""Tier-1 typeahead + Tier-2 zero-result reformulation cascade.

Stages: trie (SymSpell compound correction) -> t5 (GPU beam rewrite) -> faiss (semantic nearest high-yield query)
-> llm (qwen3-vl deep relaxation, rule fallback when offline).  Every candidate must have catalog hits >= min_hits
and cosine similarity to the original >= drift threshold.
"""
from __future__ import annotations

import time

from src.data.catalog import tokenize
from src.utils.logger import get_logger

log = get_logger("cascade")
STAGES = ("trie", "t5", "faiss", "llm")


class CascadeEngine:
    def __init__(self, cfg, catalog_index, trie, t5, matcher, llm):
        self.cfg, self.idx, self.trie, self.t5, self.matcher, self.llm = cfg, catalog_index, trie, t5, matcher, llm
        self.min_hits = cfg["cascade"]["min_hits"]
        self.threshold = cfg["semantic"]["drift_threshold"]
        self.llm_min_tokens = cfg["llm"]["trigger_min_tokens"]

    def warmup(self) -> None:
        """Run one dummy pass so CUDA kernels / encoders are initialised before the first real request."""
        try:
            self.reformulate("runnign shos size 9 under $5", "t5")
            self.reformulate("warmup query", "faiss")
            self.llm.health()
        except Exception as e:  # pragma: no cover
            log.warning(f"warmup failed: {e}")

    # ---- Tier 1 ----
    def autocomplete(self, prefix: str, k: int = 8, fuzzy: bool = True):
        t0 = time.perf_counter()
        res = self.trie.suggest(prefix, k, fuzzy)
        return res, (time.perf_counter() - t0) * 1000

    # ---- candidate generators: return (candidates[(text, score)], extra) ----
    def _gen_trie(self, q):
        fixed = self.trie.correct_query(q)
        return ([(fixed, 1.0)] if fixed and fixed != q.lower().strip() else []), {}

    def _gen_t5(self, q):
        if self.t5 is None:
            return [], {"error": "t5 not loaded"}
        cands, gpu_ms = self.t5.rewrite(q)
        return cands, {"gpu_ms": round(gpu_ms, 2)}

    def _gen_faiss(self, q):
        nn = self.matcher.nearest(q)
        return [(n["query"], n["similarity"]) for n in nn], {}

    def _gen_llm(self, q):
        r = self.llm.rewrite(q)
        cands = [r["typo_fix"]] + r["relaxed_queries"] + r["synonyms"]
        return [(c, 0.9 if r["source"] != "rules" else 0.6) for c in cands if c], {"llm_source": r["source"], "llm_raw": {k: r[k] for k in ("typo_fix", "relaxed_queries", "synonyms")}}

    def _validate(self, q: str, cands, mh: int):
        uniq, seen = [], {q.lower().strip()}
        for text, sc in cands:
            t = " ".join(text.lower().split())
            if t and t not in seen:
                seen.add(t); uniq.append((t, sc))
        sims = self.matcher.similarities(q, [t for t, _ in uniq]) if uniq else []
        out = []
        for (t, sc), sim in zip(uniq, sims):
            hits = self.idx.count_hits(t)
            out.append({"candidate": t, "score": round(float(sc), 4), "hit_count": hits, "similarity": round(sim, 4),
                        "accepted": bool(hits >= mh and sim >= self.threshold)})
        return out

    def is_complex(self, q: str) -> bool:
        toks, price = tokenize(q)
        return len(toks) >= self.llm_min_tokens or price is not None or "size" in toks

    def reformulate(self, query: str, mode: str = "cascade", force_llm: bool = False, min_hits: int | None = None) -> dict:
        """mode: cascade | trie | t5 | faiss | llm.  Returns winning stage, rewrite and per-stage trace."""
        t_all = time.perf_counter()
        mh = min_hits if min_hits is not None else self.min_hits
        q = " ".join(query.lower().split())
        hits0 = self.idx.count_hits(q)
        res = {"original_query": query, "original_hit_count": hits0, "zero_result_triggered": hits0 < mh, "winning_stage": None,
               "rewritten_query": None, "confidence": None, "semantic_similarity": None, "rewritten_hit_count": None,
               "trace": [], "total_latency_ms": 0.0}
        if hits0 >= mh and mode == "cascade":
            res["winning_stage"] = "none"
            res["rewritten_query"] = q
            res["rewritten_hit_count"] = hits0
            res["total_latency_ms"] = round((time.perf_counter() - t_all) * 1000, 3)
            return res
        stages = list(STAGES) if mode == "cascade" else [mode]
        gens = {"trie": self._gen_trie, "t5": self._gen_t5, "faiss": self._gen_faiss, "llm": self._gen_llm}
        for st in stages:
            if mode == "cascade" and st == "llm" and not (force_llm or self.is_complex(q)):
                res["trace"].append({"stage": st, "skipped": True, "reason": "query not complex; set force_llm to override"})
                continue
            t0 = time.perf_counter()
            cands, extra = gens[st](q)
            gen_ms = (time.perf_counter() - t0) * 1000
            val = self._validate(q, cands, mh)
            win = next((v for v in val if v["accepted"]), None)
            entry = {"stage": st, "latency_ms": round((time.perf_counter() - t0) * 1000, 3), "generate_ms": round(gen_ms, 3),
                     "n_candidates": len(val), "candidates": val, "accepted": win["candidate"] if win else None, **extra}
            res["trace"].append(entry)
            if win and res["winning_stage"] is None:
                res.update(winning_stage=st, rewritten_query=win["candidate"], semantic_similarity=win["similarity"],
                           rewritten_hit_count=win["hit_count"], confidence=win["score"])
                if mode == "cascade":
                    break
        if res["winning_stage"] is None:
            res["winning_stage"] = "unresolved"
        res["total_latency_ms"] = round((time.perf_counter() - t_all) * 1000, 3)
        return res
