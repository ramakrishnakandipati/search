"""Residual Combiner MLP for Composed Image Retrieval + CUDA InfoNCE training loop."""
from __future__ import annotations
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from config.settings import get_settings
from src.utils.logger import get_logger

log = get_logger("combiner")


class CombinerNet(nn.Module):
    """out = norm( img + gate * delta(img, txt) + W_t txt ) – residual so identity modifiers keep the image."""
    def __init__(self, dim: int, hidden: int = 1536, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.img_proj = nn.Sequential(nn.Linear(dim, hidden), nn.GELU())
        self.txt_proj = nn.Sequential(nn.Linear(dim, hidden), nn.GELU())
        self.fuse = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, dim))
        self.gate = nn.Sequential(nn.Linear(hidden * 2, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, dim), nn.Sigmoid())
        self.txt_res = nn.Linear(dim, dim, bias=False)
        self.log_temp = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def forward(self, img: torch.Tensor, txt: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.img_proj(img), self.txt_proj(txt)], dim=-1)
        out = img + self.gate(h) * self.fuse(h) + self.txt_res(txt)
        return F.normalize(out, dim=-1)

    @torch.no_grad()
    def compose(self, img: np.ndarray, txt: np.ndarray) -> np.ndarray:
        self.eval()
        dev = next(self.parameters()).device
        a = torch.as_tensor(img, dtype=torch.float32, device=dev).reshape(1, -1)
        b = torch.as_tensor(txt, dtype=torch.float32, device=dev).reshape(1, -1)
        return self(a, b)[0].cpu().numpy()


def train_combiner(ref, txt, y, cat_emb, val_frac=0.1, epochs=80, bs=256, lr=1e-3, seed=42):
    """ref/txt: (N,d) float tensors; y: (N,) target row in cat_emb; cat_emb: (M,d) normalized catalog embeddings.
    InfoNCE over the whole (train-catalog) target pool: positives = target image, negatives = all other catalog images."""
    from src.data.dataset import CIRTripletDataset
    s = get_settings()
    dev = s.device
    torch.manual_seed(seed)
    n = len(y)
    perm = torch.randperm(n)
    nv = max(1, int(n * val_frac))
    vi, ti = perm[:nv], perm[nv:]
    ds_t = CIRTripletDataset(ref[ti], txt[ti], y[ti])
    ds_v = CIRTripletDataset(ref[vi], txt[vi], y[vi])
    dl = DataLoader(ds_t, batch_size=bs, shuffle=True, num_workers=0)
    dlv = DataLoader(ds_v, batch_size=512, num_workers=0)
    cat = F.normalize(cat_emb.to(dev), dim=-1)
    net = CombinerNet(ref.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dl))
    use_amp = dev == "cuda"
    hist = {"train_loss": [], "val_loss": [], "val_top1": []}
    best, best_state, t0, bad = 1e9, None, time.time(), 0

    def loss_fn(a, b, t):
        with torch.autocast(device_type=dev, dtype=s.amp_dtype, enabled=use_amp):
            q = net(a.to(dev), b.to(dev))
        logits = q.float() @ cat.T * net.log_temp.exp().clamp(max=100)
        return F.cross_entropy(logits, t.to(dev)), (logits.argmax(1) == t.to(dev)).float().mean().item()

    for ep in range(epochs):
        net.train(); tl = 0.0
        for a, b, t in dl:
            loss, _ = loss_fn(a, b, t)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tl += loss.item() * len(t)
        net.eval(); vl = va = 0.0
        with torch.no_grad():
            for a, b, t in dlv:
                l, acc = loss_fn(a, b, t); vl += l.item() * len(t); va += acc * len(t)
        tl, vl, va = tl / len(ds_t), vl / len(ds_v), va / len(ds_v)
        hist["train_loss"].append(tl); hist["val_loss"].append(vl); hist["val_top1"].append(va)
        if vl < best:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if ep % 10 == 0 or ep == epochs - 1:
            log.info("ep %03d train %.4f val %.4f val_top1 %.3f", ep, tl, vl, va)
        if bad >= 20:
            log.info("early stop at epoch %d", ep); break
    net.load_state_dict(best_state)
    ckpt = s.models_dir / "cir_combiner_best.pt"
    torch.save({"state_dict": best_state, "dim": ref.shape[1]}, ckpt)
    meta = dict(best_val_loss=best, epochs_run=len(hist["train_loss"]), n_train=len(ds_t), n_val=len(ds_v),
                dim=int(ref.shape[1]), train_seconds=round(time.time() - t0, 1), device=dev, amp_dtype=str(s.amp_dtype),
                history=hist)
    (s.models_dir / "model_metadata.json").write_text(json.dumps(meta, indent=1))
    return net, meta


def load_combiner(dim: int | None = None) -> CombinerNet | None:
    s = get_settings()
    p = s.models_dir / "cir_combiner_best.pt"
    if not p.exists():
        return None
    ck = torch.load(p, map_location=s.device)
    net = CombinerNet(ck["dim"]).to(s.device)
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net
