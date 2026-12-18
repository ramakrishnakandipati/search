"""GPU contrastive fine-tuning of BGE-large with MultipleNegativesRankingLoss (InfoNCE)."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from config.settings import get_settings
from src.data_generator import generate, load_catalog, load_eval_queries, load_val_queries
from src.embeddings import pick_dtype, setup_cuda
from src.hybrid_retriever import dense_text
from src.llm_enricher import enrich_catalog_batch, generate_training_pairs
from src.logging_utils import get_logger, log_event, vram_mb
from src.visualizer import plot_training

log = get_logger("trainer", "training.log")


def make_batches(pairs: list[dict], batch_size: int, rng: random.Random) -> list[list[dict]]:
    """Shuffle and pack batches so no SKU appears twice (avoids false in-batch negatives)."""
    pool = pairs[:]
    rng.shuffle(pool)
    batches = []
    while pool:
        batch, seen, rest = [], set(), []
        for p in pool:
            if p["sku"] not in seen and len(batch) < batch_size:
                batch.append(p)
                seen.add(p["sku"])
            else:
                rest.append(p)
        batches.append(batch)
        pool = rest
    return [b for b in batches if len(b) > 1]


@torch.no_grad()
def val_mrr(model, prefix: str, doc_texts: list[str], skus: list[str], val: list[dict], dtype, device) -> float:
    model.eval()
    with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
        D = model.encode(doc_texts, batch_size=64, normalize_embeddings=True, convert_to_tensor=True, show_progress_bar=False)
        Q = model.encode([prefix + v["query"] for v in val], batch_size=64, normalize_embeddings=True,
                         convert_to_tensor=True, show_progress_bar=False)
    sims = (Q.float() @ D.float().T).cpu().numpy()
    rr = []
    for i, v in enumerate(val):
        order = np.argsort(-sims[i])[:10]
        ranked = [skus[j] for j in order]
        rr.append(1 / (ranked.index(v["target_sku"]) + 1) if v["target_sku"] in ranked else 0.0)
    return float(np.mean(rr))


def train(epochs: int = 3, batch_size: int = 32, grad_accum: int = 2, lr: float = 1e-5, pairs_per_item: int = 6,
          max_steps: int | None = None, use_llm: bool = True, holdout_benchmark_skus: bool = True,
          base_model: str | None = None) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.losses import MultipleNegativesRankingLoss
    from transformers import get_linear_schedule_with_warmup

    s = get_settings()
    rng = random.Random(s.seed)
    torch.manual_seed(s.seed)
    setup_cuda()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = pick_dtype()
    amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp and dtype == torch.float16)

    if not (s.raw_dir / "catalog.jsonl").exists():
        generate()
    if not (s.enriched_dir / "catalog_enriched.jsonl").exists():
        enrich_catalog_batch(load_catalog(), use_llm=use_llm)
    items = load_catalog(enriched=True)
    docs = {it["sku"]: dense_text(it) for it in items}
    val = load_val_queries()
    banned = set()
    if holdout_benchmark_skus:  # train never sees benchmark/validation target SKUs
        banned = {q["target_sku"] for q in load_eval_queries()} | {q["target_sku"] for q in val}
    train_items = [it for it in items if it["sku"] not in banned]
    pairs = generate_training_pairs(train_items, pairs_per_item, use_llm=use_llm)
    pairs_path = s.enriched_dir / "training_pairs.jsonl"
    pairs_path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs), encoding="utf-8")

    model = SentenceTransformer(base_model or s.embed_model_name, device=device)
    model.max_seq_length = 192
    loss_fn = MultipleNegativesRankingLoss(model)
    prefix = s.query_prefix
    doc_texts, skus = [docs[it["sku"]] for it in items], [it["sku"] for it in items]

    steps_per_epoch = max(len(make_batches(pairs, batch_size, rng)) // grad_accum, 1)
    total_steps = steps_per_epoch * epochs if not max_steps else min(max_steps, steps_per_epoch * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total_steps), total_steps)

    history = {"config": dict(epochs=epochs, batch_size=batch_size, grad_accum=grad_accum, lr=lr,
                              pairs=len(pairs), train_skus=len(train_items), dtype=str(dtype), device=device,
                              holdout_benchmark_skus=holdout_benchmark_skus), "steps": [], "epochs": []}
    history["baseline_val_mrr"] = val_mrr(model, prefix, doc_texts, skus, val, dtype, device)
    log.info("Baseline val MRR@10 = %.4f | pairs=%d | total_steps=%d | dtype=%s", history["baseline_val_mrr"],
             len(pairs), total_steps, dtype)

    step, done, t0 = 0, False, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        batches = make_batches(pairs, batch_size, rng)
        ep_losses = []
        for bi, batch in enumerate(batches):
            qf = model.tokenize([prefix + p["query"] for p in batch])
            df = model.tokenize([docs[p["sku"]] for p in batch])
            feats = [{k: v.to(device) for k, v in f.items() if hasattr(v, "to")} for f in (qf, df)]
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                loss = loss_fn(feats, None)
            scaler.scale(loss / grad_accum).backward()
            ep_losses.append(loss.item())
            if (bi + 1) % grad_accum == 0 or bi == len(batches) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                rec = {"step": step, "epoch": ep, "loss": float(np.mean(ep_losses[-grad_accum:])),
                       "lr": sched.get_last_lr()[0], "vram_mb": vram_mb()["allocated_mb"]}
                history["steps"].append(rec)
                if step % 5 == 0 or step == 1:
                    log.info("ep %d step %d/%d loss %.4f lr %.2e vram %.0fMB", ep, step, total_steps, rec["loss"],
                             rec["lr"], rec["vram_mb"])
                if max_steps and step >= max_steps:
                    done = True
                    break
        vm = val_mrr(model, prefix, doc_texts, skus, val, dtype, device)
        history["epochs"].append({"epoch": ep, "train_loss": float(np.mean(ep_losses)), "val_mrr": vm})
        log.info("Epoch %d done: train_loss=%.4f val_MRR@10=%.4f (baseline %.4f)", ep, np.mean(ep_losses), vm,
                 history["baseline_val_mrr"])
        if done:
            break

    model.eval()
    history["seconds"] = round(time.time() - t0, 1)
    history["final_val_mrr"] = history["epochs"][-1]["val_mrr"]
    # Only promote the checkpoint if it beats the baseline on held-out validation queries.
    history["accepted"] = history["final_val_mrr"] >= history["baseline_val_mrr"]
    if history["accepted"]:
        out_dir = s.finetuned_dir
    else:
        out_dir = s.models_dir / "bge-large-finetuned-rejected"
        log.warning("Fine-tuned val MRR %.4f < baseline %.4f: saved to %s and NOT used for serving",
                    history["final_val_mrr"], history["baseline_val_mrr"], out_dir)
    model.save(str(out_dir))
    history["saved_to"] = str(out_dir)
    (s.metrics_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_training(history)
    log.info("Saved fine-tuned model to %s", out_dir)
    log_event("training", steps=step, baseline_val_mrr=history["baseline_val_mrr"], final_val_mrr=history["final_val_mrr"], accepted=history["accepted"],
              seconds=history["seconds"])
    del model, opt, loss_fn
    if device == "cuda":
        torch.cuda.empty_cache()
    return history


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Fine-tune BGE-large with MultipleNegativesRankingLoss")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--pairs-per-item", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--no-holdout", action="store_true", help="also train on benchmark target SKUs (not recommended)")
    a = ap.parse_args()
    h = train(a.epochs, a.batch_size, a.grad_accum, a.lr, a.pairs_per_item, a.max_steps, not a.no_llm, not a.no_holdout)
    print(json.dumps({k: h[k] for k in ("baseline_val_mrr", "final_val_mrr", "seconds")}, indent=2))
