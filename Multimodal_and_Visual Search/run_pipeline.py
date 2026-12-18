"""End-to-end pipeline: data -> embeddings -> indices -> CombinerNet -> evaluation -> plots (all into outputs/)."""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from PIL import Image
from config.settings import get_settings
from src.utils.logger import get_logger

log = get_logger("pipeline")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate data & retrain")
    ap.add_argument("--skip-openclip", action="store_true")
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    s = get_settings()
    t0 = time.time()
    log.info("device=%s amp=%s gpu=%s", s.device, s.amp_dtype, torch.cuda.get_device_name(0) if s.device == "cuda" else "-")

    # 1. data
    from src.data.synthetic_catalog import generate
    df = generate(force=a.force)
    queries = json.loads((s.data_dir / "queries.json").read_text())

    # 2. embeddings + indices
    from src.index.vector_store import VectorStore
    from src.models.siglip_encoder import SigLIPEncoder
    paths = [s.data_dir / p for p in df.image_path]
    sig = SigLIPEncoder()
    Z = sig.encode_images(paths, cache_key="catalog")
    store = VectorStore("siglip", Z.shape[1]); store.build(Z, df); store.save()
    store_oc = oc = None
    if not a.skip_openclip:
        from src.models.openclip_encoder import OpenCLIPEncoder
        oc = OpenCLIPEncoder()
        Zo = oc.encode_images(paths, cache_key="catalog")
        store_oc = VectorStore("openclip", Zo.shape[1]); store_oc.build(Zo, df); store_oc.save()

    # 3. combiner training (held-out groups excluded -> no leakage into composed eval)
    from src.data.dataset import build_triplet_specs
    from src.data.synthetic_catalog import split_groups
    from src.models.combiner_net import load_combiner, train_combiner
    if a.force or load_combiner() is None:
        held, _ = split_groups(df, s.seed)
        pool = np.array([i for i, r in enumerate(df.itertuples()) if (r.category, r.silhouette, r.material) not in held])
        remap = {int(g): j for j, g in enumerate(pool)}
        specs = build_triplet_specs(df, s.seed)
        mods = sorted({m for _, m, _ in specs})
        Tm = dict(zip(mods, sig.encode_texts(mods)))
        ref = torch.tensor(np.stack([Z[r] for r, _, _ in specs]))
        txt = torch.tensor(np.stack([Tm[m] for _, m, _ in specs]))
        y = torch.tensor([remap[t] for _, _, t in specs])
        log.info("training CombinerNet on %d triplets (pool=%d, held-out SKUs=%d)", len(y), len(pool), len(df) - len(pool))
        train_combiner(ref, txt, y, torch.tensor(Z[pool]), epochs=a.epochs, seed=s.seed)

    # 4. evaluation
    from src.engine import SearchEngine
    from src.evaluation.runner import run_eval, save_eval
    eng = SearchEngine(sig, store, oc, store_oc, load_combiner())
    st = eng.reasoner.probe()
    log.info("VLM status: %s", st)
    res = run_eval(eng, queries)
    save_eval(res, {"vlm_status": st, "catalog_size": len(df), "device": s.device,
                    "gpu": torch.cuda.get_device_name(0) if s.device == "cuda" else None,
                    "faiss_backend": store.backend, "note": "Synthetic catalog - numbers describe synthetic data only."})

    # 5. plots
    from src.evaluation import visualizer as V
    stage = {}
    cq = [q for q in queries if q["type"] == "composed"][:8]
    for mode in ("vlm_guided", "combiner_mlp", "vector_arithmetic"):
        acc = []
        for q in cq:
            r = eng.search_composed(Image.open(s.data_dir / q["image_path"]), q["modifier"], mode=mode)
            acc.append(r["latency_ms"])
        stage[mode] = {k: float(np.mean([d.get(k, 0) for d in acc])) for k in {k for d in acc for k in d} if k != "total"}
    V.plot_recall(res); V.plot_latency(res, stage); V.plot_training()
    q0 = cq[0]; r0 = eng.search_composed(Image.open(s.data_dir / q0["image_path"]), q0["modifier"], mode="vlm_guided")
    V.plot_latent(Z, df, {"query image": r0["_vectors"]["image"], "fused query": r0["_vectors"]["fused"]})
    log.info("pipeline done in %.1fs", time.time() - t0)


if __name__ == "__main__":
    main()
