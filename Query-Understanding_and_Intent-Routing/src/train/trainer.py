"""GPU training loop: AdamW + cosine schedule, bf16/fp16 AMP, early stopping, span-F1/macro-F1, calibration."""
from __future__ import annotations

import argparse
import json
import random
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from seqeval.metrics import classification_report, f1_score as span_f1
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.config import load_config, out_dir, path
from src.models.multitask_deberta import MultiTaskDeberta
from src.train.dataset import QueryDataset, load_tokenizer, make_collate
from src.utils.gpu_monitor import amp_dtype, get_device, gpu_stats, use_grad_scaler
from src.utils.logger import get_logger

log = get_logger("trainer")
SUF = ""  # output-name suffix when training an extra model with --tag (keeps the main checkpoint intact)


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def predict(model: MultiTaskDeberta, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    logits_all, intents, pred_tags, gold_tags = [], [], [], []
    for batch in loader:
        b = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype(), enabled=device.type == "cuda"):
            logits, em = model(b["input_ids"], b["attention_mask"], b["word_index"])
        paths = model.crf.decode(em, b["word_mask"])
        lens = b["word_mask"].sum(1).tolist()
        for p, g, n in zip(paths, b["tag_ids"].cpu().tolist(), lens):
            pred_tags.append([model.tags[i] for i in p])
            gold_tags.append([model.tags[i] for i in g[:n]])
        logits_all.append(logits.float().cpu())
        intents.append(b["intent"].cpu())
    return {"logits": torch.cat(logits_all), "intent": torch.cat(intents), "pred_tags": pred_tags, "gold_tags": gold_tags}


def score(out: dict[str, Any], temperature: float = 1.0) -> dict[str, Any]:
    pred = out["logits"].argmax(1).numpy()
    gold = out["intent"].numpy()
    res = {
        "intent_acc": float(accuracy_score(gold, pred)),
        "intent_macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
        "span_f1": float(span_f1(out["gold_tags"], out["pred_tags"])),
    }
    res["joint"] = (res["intent_macro_f1"] + res["span_f1"]) / 2
    return res


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Single-scalar temperature scaling via LBFGS on validation NLL."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss
    opt.step(closure)
    return float(log_t.exp().clamp(1.0, 20.0))  # never sharpen: T<1 would make confidence useless as a fallback signal


def ece(logits: torch.Tensor, labels: torch.Tensor, temperature: float, bins: int = 10) -> float:
    p = torch.softmax(logits / temperature, 1)
    conf, pred = p.max(1)
    acc = (pred == labels).float()
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += float(m.float().mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return total


def plot_curves(hist: list[dict[str, float]]) -> None:
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    ax[0].plot(ep, [h["train_loss"] for h in hist], marker="o", label="train joint loss")
    ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, [h["val_intent_macro_f1"] for h in hist], marker="o", label="intent macro-F1")
    ax[1].plot(ep, [h["val_span_f1"] for h in hist], marker="s", label="entity span-F1")
    ax[1].set_title("Validation F1"); ax[1].set_xlabel("epoch"); ax[1].legend()
    ax[2].plot(ep, [h["lr"] for h in hist], marker="o"); ax[2].set_title("LR (heads)"); ax[2].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(out_dir("plots") / f"training_curves{SUF}.png", dpi=140); plt.close(fig)


def plot_confusion(out: dict[str, Any], verticals: list[str], name: str) -> None:
    cm = confusion_matrix(out["intent"].numpy(), out["logits"].argmax(1).numpy(), labels=list(range(len(verticals))))
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(verticals)), verticals, rotation=40, ha="right"); ax.set_yticks(range(len(verticals)), verticals)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Intent confusion matrix ({name})")
    fig.colorbar(im, ax=ax, fraction=0.046); fig.tight_layout()
    fig.savefig(out_dir("plots") / f"confusion_matrix_{name}{SUF}.png", dpi=140); plt.close(fig)


def plot_tag_f1(report: dict[str, Any], name: str) -> None:
    ents = [k for k in report if k not in ("micro avg", "macro avg", "weighted avg")]
    f1 = [report[k]["f1-score"] for k in ents]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bars = ax.bar(ents, f1, color="#3b6fb6")
    ax.set_ylim(0, 1.05); ax.set_ylabel("span F1"); ax.set_title(f"Entity span-F1 per tag ({name})")
    for b, v in zip(bars, f1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout(); fig.savefig(out_dir("plots") / f"entity_f1_{name}{SUF}.png", dpi=140); plt.close(fig)


def main() -> None:
    cfg = load_config()
    tc, mc = cfg["train"], cfg["model"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=tc["epochs"])
    ap.add_argument("--batch-size", type=int, default=tc["batch_size"])
    ap.add_argument("--backbone", default=mc["backbone"])
    ap.add_argument("--tag", default="", help="train an extra model into outputs/checkpoints_<tag>")
    args = ap.parse_args()
    global SUF
    SUF = f"_{args.tag}" if args.tag else ""

    seed_all(tc["seed"])
    device = get_device()
    log.info("device=%s amp=%s gpu=%s", device, amp_dtype(), gpu_stats().get("device_name"))
    tok = load_tokenizer(args.backbone)
    mk = lambda split: QueryDataset(path("data", f"{split}.jsonl"), tok, mc["verticals"], mc["tags"], mc["max_length"])
    collate = make_collate(tok.pad_token_id)
    pin = device.type == "cuda"
    train_dl = DataLoader(mk("train"), batch_size=args.batch_size, shuffle=True, collate_fn=collate, pin_memory=pin, num_workers=tc["num_workers"])
    mkdl = lambda s: DataLoader(mk(s), batch_size=64, collate_fn=collate, pin_memory=pin)
    val_dl, test_dl, ood_dl = mkdl("val"), mkdl("test"), mkdl("ood_test")

    model = MultiTaskDeberta(args.backbone, mc["verticals"], mc["tags"], mc["dropout"], mc["crf_lambda"]).to(device)
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    heads = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": tc["lr_encoder"]}, {"params": heads, "lr": tc["lr_heads"]}], weight_decay=tc["weight_decay"])
    steps = args.epochs * len(train_dl)
    sched = get_cosine_schedule_with_warmup(opt, int(tc["warmup_ratio"] * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler())

    ckpt = out_dir(f"checkpoints{SUF}")
    best, bad, hist = -1.0, 0, []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in train_dl:
            b = to_device(batch, device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype(), enabled=pin):
                loss, parts = model.loss(b)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss) * len(b["intent"]); n += len(b["intent"])
        val = score(predict(model, val_dl, device))
        row = {"epoch": epoch, "train_loss": tot / n, "val_intent_macro_f1": val["intent_macro_f1"], "val_span_f1": val["span_f1"],
               "val_joint": val["joint"], "lr": opt.param_groups[1]["lr"], "elapsed_s": round(time.time() - t0, 1)}
        hist.append(row)
        log.info("epoch %d loss=%.4f val macroF1=%.4f spanF1=%.4f vram=%sMB", epoch, row["train_loss"], val["intent_macro_f1"],
                 val["span_f1"], gpu_stats().get("vram_used_mb"))
        if val["joint"] > best + 1e-4:
            best, bad = val["joint"], 0
            model.save(ckpt); tok.save_pretrained(str(ckpt))
        else:
            bad += 1
            if bad >= tc["patience"]:
                log.info("early stopping at epoch %d", epoch)
                break

    model = MultiTaskDeberta.load(ckpt, device)
    val_out = predict(model, val_dl, device)
    T = fit_temperature(val_out["logits"], val_out["intent"])
    ece_before, ece_after = ece(val_out["logits"], val_out["intent"], 1.0), ece(val_out["logits"], val_out["intent"], T)
    model.temperature.fill_(T)
    model.save(ckpt)
    log.info("temperature=%.3f ECE %.4f -> %.4f", T, ece_before, ece_after)

    results: dict[str, Any] = {"backbone": args.backbone, "device": str(device), "amp_dtype": str(amp_dtype()),
                               "train_seconds": round(time.time() - t0, 1), "epochs_run": len(hist), "temperature": T,
                               "ece_before": ece_before, "ece_after": ece_after, "history": hist}
    for name, dl in (("val", val_dl), ("test", test_dl), ("ood_test", ood_dl)):
        o = predict(model, dl, device)
        results[name] = score(o)
        rep = classification_report(o["gold_tags"], o["pred_tags"], output_dict=True, zero_division=0)
        results[name]["per_tag_f1"] = {k: round(v["f1-score"], 4) for k, v in rep.items() if k not in ("micro avg", "macro avg", "weighted avg")}
        plot_confusion(o, mc["verticals"], name)
        plot_tag_f1(rep, name)
        conf = torch.softmax(o["logits"] / T, 1).max(1).values
        results[name]["mean_confidence"] = float(conf.mean())
        results[name]["frac_below_0.70"] = float((conf < 0.70).float().mean())
    plot_curves(hist)
    (out_dir("metrics") / f"train_metrics{SUF}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: results[k] for k in ("val", "test", "ood_test")}, indent=2))


if __name__ == "__main__":
    main()
