"""LLM-as-a-Judge: grade top-K results 0-3 with rationales (Qwen3 local; heuristic fallback)."""
from __future__ import annotations
import json, time
from ..config import Paths
from ..indexing.bm25_index import tokenize
from ..llm_client import LocalLLM

SYSTEM = ("You are a strict e-commerce relevance judge. Grade each product for the query: 0=irrelevant, 1=related but wrong key attribute, "
          "2=mostly relevant, 3=perfect. Reply JSON: {\"grades\": [{\"doc_id\": int, \"grade\": int, \"rationale\": str}]}")


def _heuristic(query, r):
    q = set(tokenize(query)); d = set(tokenize(r["title"]))
    sku_hit = r["sku"].lower() in query.lower()
    ov = len(q & d) / max(1, len(q))
    g = 3 if sku_hit or ov >= .75 else 2 if ov >= .5 else 1 if ov >= .25 else 0
    return {"doc_id": r["doc_id"], "grade": g, "rationale": f"heuristic (offline): {ov:.0%} query-token overlap" + (", exact SKU" if sku_hit else "")}


def judge(query: str, results: list[dict], llm: LocalLLM | None = None, paths: Paths | None = None, log: bool = True) -> dict:
    llm = llm or LocalLLM()
    payload = [{"doc_id": r["doc_id"], "title": r["title"], "price": r.get("price")} for r in results]
    out = llm.chat_json(SYSTEM, json.dumps({"query": query, "products": payload}), temperature=0.0, max_tokens=1500)
    grades, source = None, "mock_heuristic"
    if isinstance(out, dict) and isinstance(out.get("grades"), list):
        ok = {g["doc_id"]: g for g in out["grades"] if isinstance(g, dict) and "doc_id" in g and "grade" in g}
        if ok:
            grades = [{"doc_id": r["doc_id"], "grade": max(0, min(3, int(ok[r["doc_id"]]["grade"]))), "rationale": str(ok[r["doc_id"]].get("rationale", ""))}
                      if r["doc_id"] in ok else _heuristic(query, r) for r in results]
            source = llm.model
    if grades is None: grades = [_heuristic(query, r) for r in results]
    res = {"query": query, "source": source, "grades": grades, "mean_grade": sum(g["grade"] for g in grades) / max(1, len(grades))}
    if log:
        p = (paths or Paths()).data / "llm_judge_log.jsonl"
        with open(p, "a", encoding="utf-8") as f: f.write(json.dumps({"ts": time.time(), **res}) + "\n")
    return res
