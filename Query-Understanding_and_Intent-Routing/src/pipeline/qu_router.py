"""End-to-end orchestrator: Normalize -> Infer (student) -> Ground -> Route / LLM fallback / soft downgrade."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.config import load_config, path
from src.data_gen.llm_distiller import LLMTeacher, bio_from_entities
from src.pipeline.backends import VERTICALS, Backend, StudentOutput, select_backend
from src.pipeline.normalizer import Normalizer, NormalizedQuery, STOPWORDS, negation_target, parse_price
from src.pipeline.taxonomy_grounder import TaxonomyGrounder
from src.utils.logger import get_logger, log_event

log = get_logger("router")
CFG = load_config()

RESIDUAL_STOP = STOPWORDS | {"recommend", "anyone", "know", "help", "pick", "can", "you", "am", "shopping", "searching", "thanks",
                             "if", "possible", "asap", "really", "nice", "friend", "recommended", "affordable", "mens", "women's",
                             "women", "womens", "men", "shipping", "free", "sale", "delivery", "fast", "ships", "today",
                             "decent", "what", "things", "stuff", "lot", "much", "very", "recommending", "would", "like", "buy", "get", "got", "bit", "kind"}
HARD_KEYS = ("category", "color", "material", "brand")


@dataclass
class Span:
    label: str
    start_word: int
    end_word: int      # exclusive


def tags_to_spans(tags: list[str]) -> list[Span]:
    spans: list[Span] = []
    cur: Span | None = None
    for i, t in enumerate(tags):
        if t.startswith("B-") or (t.startswith("I-") and (cur is None or cur.label != t[2:])):
            if cur:
                spans.append(cur)
            cur = Span(t[2:], i, i + 1)
        elif t.startswith("I-") and cur:
            cur.end_word = i + 1
        else:
            if cur:
                spans.append(cur)
                cur = None
    if cur:
        spans.append(cur)
    return spans


class CatalogIndex:
    """Mini catalog search used for the live preview and the noisy-vs-routed comparison."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = json.loads(open(path("data", "sample_catalog.json"), encoding="utf-8").read())

    def filter(self, hard: dict[str, Any], exclude: dict[str, list[str]], soft: dict[str, Any] | None = None, limit: int = 8
               ) -> tuple[list[dict[str, Any]], int]:
        def vals(v: Any) -> list[Any]:
            return v if isinstance(v, list) else [v]

        out = []
        for it in self.items:
            ok = True
            for k in HARD_KEYS:
                if k in hard and it[k] not in vals(hard[k]):
                    ok = False
            if "price_min" in hard and it["price"] < hard["price_min"]:
                ok = False
            if "price_max" in hard and it["price"] > hard["price_max"]:
                ok = False
            for k, ex in exclude.items():
                field = it.get(k if k != "attribute" else "attributes")
                if field is None:
                    continue
                if any(e in (field if isinstance(field, list) else [field]) for e in ex):
                    ok = False
            if ok:
                out.append(it)
        if soft:  # soft boosts: rank by number of matched boosts, then rating
            def boost(it: dict[str, Any]) -> int:
                n = 0
                for k, v in soft.items():
                    if k in ("price_max",) and it["price"] <= v:
                        n += 1
                    elif k == "price_min" and it["price"] >= v:
                        n += 1
                    elif k == "occasion" and any(o in it["occasions"] for o in vals(v)):
                        n += 1
                    elif k == "attribute":
                        n += sum(a in it["attributes"] for a in vals(v))
                    elif k in HARD_KEYS and it.get(k) in vals(v):
                        n += 1
                return n
            out.sort(key=lambda it: (-boost(it), -it["rating"]))
        else:
            out.sort(key=lambda it: -it["rating"])
        return out[:limit], len(out)

    def naive(self, query: str, limit: int = 8) -> tuple[list[dict[str, Any]], int]:
        """Unfiltered keyword search: AND over query terms against the title (what a noisy lexical search does)."""
        terms = [t for t in re.findall(r"[a-z0-9$.]+", query.lower())]
        hits = [it for it in self.items if all(t in it["title"].lower() or t in " ".join(it["occasions"]).lower() for t in terms)]
        return hits[:limit], len(hits)


class QURouter:
    def __init__(self, backend: Backend | None = None, teacher: LLMTeacher | None = None, threshold: float | None = None) -> None:
        self.backend = backend or select_backend()
        self.teacher = teacher or LLMTeacher()
        self.norm = Normalizer()
        self.grounder = TaxonomyGrounder()
        self.catalog = CatalogIndex()
        rc = CFG["router"]
        self.threshold = threshold if threshold is not None else rc["confidence_threshold"]
        self.max_tokens = rc["max_tokens_before_llm"]
        self.rankers: dict[str, str] = rc["rankers"]
        self.backend.infer([["warm", "up"]])  # first-call CUDA/ORT initialisation

    # ------------------------------------------------------------------ public
    def parse(self, query: str, use_llm_fallback: bool = True, threshold: float | None = None) -> dict[str, Any]:
        return self.parse_batch([query], use_llm_fallback, threshold)[0]

    def parse_batch(self, queries: list[str], use_llm_fallback: bool = True, threshold: float | None = None) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        thr = self.threshold if threshold is None else threshold
        norms = [self.norm.normalize(q) for q in queries]
        outs = self.backend.infer([n.tokens or ["?"] for n in norms])
        infer_ms = (time.perf_counter() - t0) * 1000 / max(len(queries), 1)
        results = []
        for q, n, o in zip(queries, norms, outs):
            t1 = time.perf_counter()
            r = self._postprocess(q, n, o, use_llm_fallback, thr)
            r["inference_time_ms"] = round(infer_ms + (time.perf_counter() - t1) * 1000, 2) if r["execution_path"] != "teacher_qwen3_fallback" \
                else round((time.perf_counter() - t1) * 1000 + infer_ms, 2)
            results.append(r)
        return results

    # ------------------------------------------------------------------ internals
    def _postprocess(self, query: str, n: NormalizedQuery, out: StudentOutput, use_llm: bool, thr: float) -> dict[str, Any]:
        words = n.tokens
        tags = out.tags[: len(words)]
        probs = out.probs
        vertical = VERTICALS[int(np.argmax(probs))]
        conf = float(np.max(probs))
        path_name = self.backend.execution_path
        reasons: list[str] = []
        if conf < thr:
            reasons.append(f"confidence {conf:.4f} < {thr:.4f}")
        if len(words) > self.max_tokens:
            reasons.append(f"{len(words)} tokens > {self.max_tokens}")
        llm_used = False
        llm_attempted = False
        if reasons and use_llm and self.teacher.enabled:
            llm_attempted = True
            ann = self.teacher.annotate(" ".join(words))
            if ann:
                tags = bio_from_entities(words, ann["entities"])
                vertical, llm_used, path_name = ann["vertical"], True, "teacher_qwen3_fallback"
        downgrade = bool(reasons) and not llm_used

        spans = tags_to_spans(tags)
        hard: dict[str, Any] = {}
        exclude: dict[str, list[str]] = {}
        soft: dict[str, Any] = {}
        entities: list[dict[str, Any]] = []
        removed: set[int] = set()
        category_words: tuple[int, int] | None = None
        occasion_words: list[int] = []

        def add(d: dict[str, Any], k: str, v: str) -> None:
            cur = d.get(k)
            if cur is None:
                d[k] = v
            elif isinstance(cur, list):
                if v not in cur:
                    cur.append(v)
            elif cur != v:
                d[k] = [cur, v]

        price_found = False
        for sp in spans:
            text = " ".join(words[sp.start_word:sp.end_word])
            ent: dict[str, Any] = {"label": sp.label, "text": text, "start_word": sp.start_word, "end_word": sp.end_word,
                                   "start": n.words[sp.start_word].start, "end": n.words[sp.end_word - 1].end, "canonical": None}
            idx = set(range(sp.start_word, sp.end_word))
            if sp.label == "PRICE_EXPR":
                pm = parse_price(text)
                if pm:
                    hard.update(pm.constraint); price_found = True
                    ent["canonical"] = pm.constraint
                    removed |= idx
            elif sp.label in ("COLOR", "MATERIAL", "BRAND", "CATEGORY", "OCCASION"):
                m = self.grounder.ground(text, sp.label.lower())
                if m:
                    ent["canonical"] = m.canonical
                    ent["ground_score"] = round(m.score, 3)
                    ent["ground_method"] = m.method
                    if sp.label == "OCCASION":
                        add(soft, "occasion", m.canonical); occasion_words += sorted(idx)
                    else:
                        add(hard, sp.label.lower(), m.canonical)
                        if sp.label == "CATEGORY":
                            category_words = (sp.start_word, sp.end_word)
                            if m.vertical and m.vertical != vertical and (conf < thr or vertical == "general_fallback"):
                                vertical = m.vertical
                                reasons.append(f"vertical set from grounded category {m.canonical}")
                        else:
                            removed |= idx
                elif sp.label == "OCCASION":
                    occasion_words += sorted(idx)
            elif sp.label == "NEGATION":
                target = negation_target(text)
                m = self.grounder.ground_any(target) if target else None
                if m:
                    exclude.setdefault(m.etype, [])
                    if m.canonical not in exclude[m.etype]:
                        exclude[m.etype].append(m.canonical)
                    ent["canonical"] = {m.etype: m.canonical}
                    removed |= idx
                elif target:
                    exclude.setdefault("term", []).append(target)
                    ent["canonical"] = {"term": target}
                    removed |= idx
            entities.append(ent)

        # untagged attribute words ("waterproof", "noise canceling") become soft ranking boosts, never hard filters
        covered = {i for sp in spans for i in range(sp.start_word, sp.end_word)}
        i = 0
        while i < len(words):
            hit = None
            for k in (2, 1):
                seg = " ".join(words[i:i + k])
                if len(words[i:i + k]) == k and not (set(range(i, i + k)) & covered):
                    m = self.grounder.ground(seg, "attribute")
                    if m and m.method in ("exact", "fuzzy"):
                        hit = (k, m.canonical)
                        break
            if hit:
                if hit[1] not in soft.get("attribute", []):
                    soft.setdefault("attribute", []).append(hit[1])
                i += hit[0]
            else:
                i += 1

        if not price_found:  # deterministic full-query fallback for price expressions
            pm = parse_price(n.text)
            if pm:
                hard.update(pm.constraint)
                pos = 0
                for i, w in enumerate(n.words):
                    if w.start < pm.end and w.end > pm.start:
                        removed.add(i)
                entities.append({"label": "PRICE_EXPR", "text": n.text[pm.start:pm.end], "canonical": pm.constraint, "start": pm.start,
                                 "end": pm.end, "source": "regex_fallback"})

        # ---- soft downgrade: low confidence and no teacher -> hard filters become LTR boosts (avoids zero-result pages)
        filter_mode = "hard"
        if downgrade and hard:
            soft = {**soft, **hard}
            hard = {}
            filter_mode = "soft_boost"
            reasons.append("hard filters downgraded to soft LTR boosts")
        route_vertical = "general_fallback" if (downgrade and conf < thr) else vertical
        target = self.rankers.get(route_vertical, self.rankers["general_fallback"])

        residual = self._residual(words, removed, category_words, occasion_words)
        preview, total = self.catalog.filter(hard, exclude, soft or None)
        log_event(log, "parse", query=query, vertical=route_vertical, conf=round(conf, 3), path=path_name, mode=filter_mode)
        return {
            "query": query,
            "normalized_query": n.text,
            "intent_vertical": vertical,
            "confidence": round(conf, 4),
            "routing_target": target,
            "token_spans": [{"word": w.text, "tag": t, "start": w.start, "end": w.end} for w, t in zip(n.words, tags)],
            "entities": entities,
            "hard_filters": hard,
            "exclude_filters": exclude,
            "soft_boosts": soft,
            "filter_mode": filter_mode,
            "residual_semantic_query": residual,
            "matched_catalog_preview": preview,
            "matched_count": total,
            "execution_path": path_name,
            "student_backend": self.backend.name,
            "fallback_reasons": reasons,
            "llm_attempted": llm_attempted,
            "inference_time_ms": 0.0,
        }

    @staticmethod
    def _residual(words: list[str], removed: set[int], cat: tuple[int, int] | None, occ: list[int]) -> str:
        keep = [i for i in range(len(words)) if i not in removed and words[i].lower() not in RESIDUAL_STOP]
        if cat and occ and min(occ) > cat[0]:  # "dress for summer wedding" -> "summer wedding dress"
            cat_idx = [i for i in keep if cat[0] <= i < cat[1]]
            keep = [i for i in keep if i not in cat_idx] + cat_idx
        return " ".join(words[i] for i in keep)

    # ------------------------------------------------------------------ misc
    def health(self) -> dict[str, Any]:
        return {"backend": self.backend.name, "teacher_online": self.teacher.is_online(), "teacher_url": self.teacher.base_url,
                "threshold": self.threshold}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate batch statistics: intent mix, attribute coverage, fallback rate, zero-result reduction."""
    n = max(len(results), 1)
    dist: dict[str, int] = {}
    cover: dict[str, int] = {}
    for r in results:
        dist[r["intent_vertical"]] = dist.get(r["intent_vertical"], 0) + 1
        for k in set(r["hard_filters"]) | set(r["soft_boosts"]):
            cover[k] = cover.get(k, 0) + 1
        if r["exclude_filters"]:
            cover["exclude"] = cover.get("exclude", 0) + 1
    teacher = sum(r["execution_path"] == "teacher_qwen3_fallback" for r in results)
    soft = sum(r["filter_mode"] == "soft_boost" for r in results)
    zero_routed = sum(r["matched_count"] == 0 for r in results)
    lat = [r["inference_time_ms"] for r in results]
    return {
        "n": len(results),
        "intent_distribution": dist,
        "attribute_coverage": {k: round(v / n, 4) for k, v in sorted(cover.items())},
        "teacher_fallback_rate": round(teacher / n, 4),
        "soft_downgrade_rate": round(soft / n, 4),
        "low_confidence_rate": round(sum(bool(r["fallback_reasons"]) for r in results) / n, 4),
        "zero_result_rate_routed": round(zero_routed / n, 4),
        "mean_latency_ms": round(float(np.mean(lat)), 2) if lat else 0.0,
        "p99_latency_ms": round(float(np.percentile(lat, 99)), 2) if lat else 0.0,
    }
