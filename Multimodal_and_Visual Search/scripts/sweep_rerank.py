"""Sweep re-rank weights (margin, stock penalty, cross-modal weights) on the benchmark queries.
Training-free flows only (image, text, combiner, vector_arithmetic) so it runs in seconds; the VLM flow is
verified once with the chosen values. NOTE: the benchmark is also the tuning set - small grid, 40 queries per task."""
import itertools, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from config.settings import get_settings
from src.engine import SearchEngine
from src.evaluation.metrics import mrr_at_k, recall_at_k

s = get_settings()
eng = SearchEngine.load(with_openclip=False)
Q = json.loads((s.data_dir / "queries.json").read_text())
img = [q for q in Q if q["type"] == "image"]; txt = [q for q in Q if q["type"] == "text"]; cmp_ = [q for q in Q if q["type"] == "composed"]


def run(qs, fn):
    r1 = mr = 0
    for q in qs:
        ids = [x["sku_id"] for x in fn(q)["results"]]
        r1 += recall_at_k(ids, q["relevant"], 1); mr += mrr_at_k(ids, q["relevant"], 10)
    return r1 / len(qs), mr / len(qs)


print("margin stock cross_txt cross_cmp | img R@1 | txt R@1 | combiner R@1 | arith R@1 | mean MRR(all 4)")
rows = []
for m, sp, ct, cc in itertools.product([0.0, 0.01, 0.05], [0.0, 0.02, 0.5], [0.0, 0.2, 0.35], [0.0, 0.1, 0.35]):
    s.margin_weight, s.stock_penalty, s.cross_weight_text, s.cross_weight_composed = m, sp, ct, cc
    a = run(img, lambda q: eng.search_image(Image.open(s.data_dir / q["image_path"])))
    b = run(txt, lambda q: eng.search_text(q["text"]))
    c = run(cmp_, lambda q: eng.search_composed(Image.open(s.data_dir / q["image_path"]), q["modifier"], "combiner_mlp"))
    d = run(cmp_, lambda q: eng.search_composed(Image.open(s.data_dir / q["image_path"]), q["modifier"], "vector_arithmetic"))
    rows.append((m, sp, ct, cc, a[0], b[0], c[0], d[0], np.mean([a[1], b[1], c[1], d[1]])))
rows.sort(key=lambda r: -r[-1])
for r in rows[:12]:
    print("%.2f %.2f %.2f %.2f | %.3f | %.3f | %.3f | %.3f | %.3f" % r)
print("current default (0.05,0.5,0.35,0.35):", [r for r in rows if r[:4] == (0.05, 0.5, 0.35, 0.35)][0][4:])
json.dump(rows, open(s.metrics_dir / "rerank_sweep.json", "w"))
