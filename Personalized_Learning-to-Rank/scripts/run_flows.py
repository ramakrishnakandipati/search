"""Run the end-to-end flow scenarios and save outputs/metrics/flows.json. Usage: python scripts/run_flows.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.engine import Engine  # noqa: E402
from src.flows import save_flows  # noqa: E402
from src.utils.config import load_config, path  # noqa: E402

if __name__ == "__main__":
    cfg = load_config()
    d = save_flows(Engine(cfg), path(cfg, "metrics", "flows.json"))
    for f in d["flows"]:
        for e in f["examples"]:
            print(f"[{f['id']}] q={e['query']!r} user={e['user']['user_id']} ({e['user']['segment']}) "
                  f"ndcg@10 true: pop={e['stage3']['ndcg_by_model']['popularity']['ndcg@10_true']:.2f} "
                  f"dcn={e['stage3']['ndcg_by_model']['dcn_v2']['ndcg@10_true']:.2f}  total {e['total_latency_ms']:.0f}ms")
