"""Collect every number the deck uses into presentation/data/deck_metrics.json (reproducible)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config.settings import get_settings  # noqa: E402
from src import data_generator as dg  # noqa: E402
from src.embeddings import BGEEncoder  # noqa: E402
from src.evaluator import metrics_from_ranks  # noqa: E402
from src.hybrid_retriever import dense_text  # noqa: E402
from src.pipeline import get_pipeline  # noqa: E402

S = get_settings()
M = S.metrics_dir
out = {
    "eval": json.loads((M / "eval_metrics.json").read_text()),
    "eval_baseline": json.loads((M / "eval_metrics_baseline.json").read_text()),
    "flow": json.loads((M / "flow_report.json").read_text()),
    "training": json.loads((M / "training_history.json").read_text()),
}
for k in ("eval", "eval_baseline"):
    out[k].pop("per_query", None)

items = dg.load_catalog(enriched=True)
queries = dg.load_eval_queries()
skus = [i["sku"] for i in items]
raw_docs = [dense_text({k: v for k, v in i.items() if k != "enriched_text"}) for i in items]
enr_docs = [dense_text(i) for i in items]

ft_ok = (S.finetuned_dir / "model.safetensors").exists()
encoders = {"base": S.embed_model_name}
if ft_ok:
    encoders["finetuned"] = str(S.finetuned_dir)
grid = {}
for name, path in encoders.items():
    enc = BGEEncoder(path)
    q = enc.encode_queries([x["query"] for x in queries])
    for dname, docs in (("raw", raw_docs), ("enriched", enr_docs)):
        d = enc.encode_documents(docs)
        sims = q @ d.T
        ranks = []
        for i, x in enumerate(queries):
            order = np.argsort(-sims[i])[:10]
            ranked = [skus[j] for j in order]
            ranks.append(ranked.index(x["target_sku"]) + 1 if x["target_sku"] in ranked else None)
        m = metrics_from_ranks(ranks)
        grid[f"{name}/{dname}"] = {k: round(v, 4) for k, v in m.items()}
    del enc
out["encoder_doc_grid_exact_search"] = grid

# per-mode latency (60 queries, warm), current serving encoder
ret = get_pipeline().ensure_ready()
ret.search("warmup", "dense", 5)
lat = {}
for mode in ("lexical", "dense", "hybrid"):
    tot = [ret.search(x["query"], mode, 10)["latency"]["total_ms"] for x in queries]
    lat[mode] = {"mean": float(np.mean(tot)), "p50": float(np.percentile(tot, 50)), "p95": float(np.percentile(tot, 95))}
out["latency_by_mode_ms"] = lat
out["serving_encoder"] = ret.encoder.model_path

(ROOT / "presentation" / "data" / "deck_metrics.json").write_text(json.dumps(out, indent=2, default=float))
print(json.dumps({"grid": grid, "latency": lat}, indent=1))
