"""Stage 3c: Deep & Cross Network v2 in PyTorch (CUDA, AMP) with point-wise and list-wise objectives.

Inputs per candidate: scaled tabular cross-features, learned embeddings of the query / session /
item text vectors, user id and category, and (optionally) ``display_position`` for position-bias
mitigation: the position embedding is *fed during training* and *clamped to position 1 at inference*.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..evaluation.metrics import NEG, group_bounds, ndcg_at_k
from ..utils.gpu_utils import amp_autocast, get_device, make_grad_scaler
from ..utils.logger import get_logger

log = get_logger("dcn")
MAX_POS = 101


# ------------------------------------------------------------------------------------------------
# Data container
# ------------------------------------------------------------------------------------------------
@dataclass
class DCNBatchData:
    """Padded, device-resident tensors for a set of queries."""
    x: torch.Tensor          # [Q, L, F] scaled tabular features
    item: torch.Tensor       # [Q, L] long item idx
    cat: torch.Tensor        # [Q, L] long category id
    pos: torch.Tensor        # [Q, L] long display position (1-indexed, 0 for pad)
    mask: torch.Tensor       # [Q, L] bool
    label: torch.Tensor      # [Q, L] float graded label
    user: torch.Tensor       # [Q] long
    q_emb: torch.Tensor      # [Q, D]
    s_emb: torch.Tensor      # [Q, D] session mean embedding (zeros if empty)
    bounds: np.ndarray       # flat row group boundaries

    @property
    def n_queries(self) -> int:
        return self.x.shape[0]

    def subset(self, idx: torch.Tensor) -> "DCNBatchData":
        return DCNBatchData(self.x[idx], self.item[idx], self.cat[idx], self.pos[idx], self.mask[idx],
                            self.label[idx], self.user[idx], self.q_emb[idx], self.s_emb[idx], self.bounds)


def build_dcn_data(Xs: np.ndarray, rows: dict[str, np.ndarray], item_cat: np.ndarray, q_emb: np.ndarray,
                   s_emb: np.ndarray, device: torch.device, label: np.ndarray | None = None) -> DCNBatchData:
    """Pad flat row-aligned arrays (grouped by ``q_row``) into per-query tensors on ``device``."""
    q_row = rows["q_row"]
    b = group_bounds(q_row)
    sizes = np.diff(b)
    Q, L, Fd = len(sizes), int(sizes.max()), Xs.shape[1]
    x = np.zeros((Q, L, Fd), np.float32)
    item = np.zeros((Q, L), np.int64); pos = np.zeros((Q, L), np.int64)
    lab = np.zeros((Q, L), np.float32); mask = np.zeros((Q, L), bool)
    lflat = rows["label"] if label is None else label
    pflat = rows["position"] if "position" in rows else np.ones(len(q_row), np.int64)
    for q in range(Q):
        s, e = b[q], b[q + 1]
        n = e - s
        x[q, :n], item[q, :n], pos[q, :n] = Xs[s:e], rows["item_idx"][s:e], np.minimum(pflat[s:e], MAX_POS - 1)
        lab[q, :n], mask[q, :n] = lflat[s:e], True
    qrows = q_row[b[:-1]]
    t = lambda a, dt=None: torch.from_numpy(a).to(device, dt)  # noqa: E731
    return DCNBatchData(t(x), t(item), t(item_cat[item]), t(pos), t(mask), t(lab),
                        t(rows["user_id"][b[:-1]].astype(np.int64)), t(q_emb[qrows]), t(s_emb[qrows]), b)


# ------------------------------------------------------------------------------------------------
# Losses
# ------------------------------------------------------------------------------------------------
def _gains(y: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, y) - 1.0


def bce_loss(s, y, m):
    """Point-wise: BCEWithLogits on click (label>=1) targets."""
    t = (y >= 1).float()
    l = F.binary_cross_entropy_with_logits(s, t, reduction="none")
    return (l * m).sum() / m.sum()


def listnet_loss(s, y, m):
    """List-wise ListNet (top-one) cross entropy between gain distribution and score softmax."""
    g = _gains(y) * m
    tot = g.sum(1, keepdim=True)
    ok = tot.squeeze(1) > 0
    p = g / tot.clamp(min=1e-9)
    logq = F.log_softmax(s.masked_fill(~m, -1e4), dim=1)
    l = -(p * logq).sum(1)
    return l[ok].mean() if ok.any() else s.sum() * 0.0


def _ideal_dcg(g, m, k=None):
    sorted_g = torch.sort(g, dim=1, descending=True).values
    d = 1.0 / torch.log2(torch.arange(2, g.shape[1] + 2, device=g.device, dtype=g.dtype))
    return (sorted_g * d).sum(1)


def approx_ndcg_loss(s, y, m, alpha: float = 10.0):
    """List-wise ApproxNDCG: smooth rank surrogate via sigmoid pairwise comparisons."""
    s = s.masked_fill(~m, -1e4)
    diff = s.unsqueeze(1) - s.unsqueeze(2)                  # [B,i,j] = s_j - s_i
    approx_rank = 1.0 + (torch.sigmoid(alpha * diff) * m.unsqueeze(1)).sum(2) - 0.5
    disc = 1.0 / torch.log2(1.0 + approx_rank)
    g = _gains(y) * m
    dcg = (g * disc).sum(1)
    idcg = _ideal_dcg(g, m)
    ok = idcg > 0
    return (1.0 - dcg[ok] / idcg[ok]).mean() if ok.any() else s.sum() * 0.0


def lambda_loss(s, y, m):
    """List-wise LambdaLoss/LambdaRank-weighted pairwise logistic loss (|delta NDCG| weights)."""
    s = s.masked_fill(~m, -1e4)
    g = _gains(y) * m
    with torch.no_grad():
        rank = torch.argsort(torch.argsort(-s, dim=1), dim=1).float() + 1.0
        disc = 1.0 / torch.log2(1.0 + rank)
        idcg = _ideal_dcg(g, m).clamp(min=1e-9)
        dg = (g.unsqueeze(2) - g.unsqueeze(1)).abs()
        dd = (disc.unsqueeze(2) - disc.unsqueeze(1)).abs()
        w = dg * dd / idcg[:, None, None]
        pair = (y.unsqueeze(2) > y.unsqueeze(1)) & m.unsqueeze(2) & m.unsqueeze(1)
    sd = s.unsqueeze(2) - s.unsqueeze(1)
    l = F.softplus(-sd) * w * pair
    n_pairs = pair.sum().clamp(min=1)
    return l.sum() / n_pairs * 50.0


LOSSES = {"bce": bce_loss, "listnet": listnet_loss, "approxndcg": approx_ndcg_loss, "lambdaloss": lambda_loss}


# ------------------------------------------------------------------------------------------------
# Network
# ------------------------------------------------------------------------------------------------
class CrossLayer(nn.Module):
    """DCN-v2 full-rank cross layer: x_{l+1} = x0 * (W x_l + b) + x_l."""

    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, d)

    def forward(self, x0, x):
        return x0 * self.lin(x) + x


class DCNv2(nn.Module):
    """DCN-v2 ranker with dense text-embedding towers and optional position embedding."""

    def __init__(self, n_feat: int, n_users: int, n_cats: int, text_dim: int, emb_dim: int = 32,
                 cross_layers: int = 3, deep_dims=(256, 128, 64), dropout: float = 0.1, use_position: bool = True):
        super().__init__()
        self.use_position = use_position
        self.q_proj = nn.Sequential(nn.Linear(text_dim, emb_dim), nn.ReLU())
        self.s_proj = nn.Sequential(nn.Linear(text_dim, emb_dim), nn.ReLU())
        self.i_proj = nn.Sequential(nn.Linear(text_dim, emb_dim), nn.ReLU())
        self.user_emb = nn.Embedding(n_users, 16)
        self.cat_emb = nn.Embedding(n_cats, 8)
        self.pos_emb = nn.Embedding(MAX_POS, 8) if use_position else None
        d = n_feat + 3 * emb_dim + 16 + 8 + (8 if use_position else 0) + emb_dim  # + q*i product tower
        self.d = d
        self.cross = nn.ModuleList([CrossLayer(d) for _ in range(cross_layers)])
        layers, prev = [], d
        for h in deep_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.deep = nn.Sequential(*layers)
        self.out = nn.Linear(d + prev, 1)

    def forward(self, x, q_emb, s_emb, i_emb, user, cat, pos):
        B, L, _ = x.shape
        qv = self.q_proj(q_emb).unsqueeze(1).expand(B, L, -1)
        sv = self.s_proj(s_emb).unsqueeze(1).expand(B, L, -1)
        iv = self.i_proj(i_emb)
        parts = [x, qv, sv, iv, qv * iv, self.user_emb(user).unsqueeze(1).expand(B, L, -1), self.cat_emb(cat)]
        if self.use_position:
            parts.append(self.pos_emb(pos))
        x0 = torch.cat(parts, -1)
        xc = x0
        for layer in self.cross:
            xc = layer(x0, xc)
        return self.out(torch.cat([xc, self.deep(x0)], -1)).squeeze(-1)


# ------------------------------------------------------------------------------------------------
# Trainer / predictor
# ------------------------------------------------------------------------------------------------
class DCNv2Ranker:
    """Train / serve wrapper for :class:`DCNv2`."""

    def __init__(self, cfg: dict[str, Any], n_feat: int, n_users: int, n_cats: int, item_emb: np.ndarray,
                 loss: str | None = None, use_position: bool | None = None):
        self.cfg = cfg
        self.p = cfg["models"]["dcn"]
        self.device = get_device(cfg["gpu"]["use_cuda"])
        self.loss_name = loss or self.p["loss"]
        self.use_position = cfg["position_bias"]["use_position_feature"] if use_position is None else use_position
        self.inference_position = cfg["position_bias"]["inference_position"]
        self.amp = bool(self.p["amp"]) and self.device.type == "cuda"
        self.item_emb = torch.from_numpy(item_emb).to(self.device, torch.float16 if self.amp else torch.float32)
        self.meta = dict(n_feat=n_feat, n_users=n_users, n_cats=n_cats, text_dim=item_emb.shape[1])
        self.net = self._make_net().to(self.device)
        self.history: list[dict[str, float]] = []

    def _make_net(self) -> DCNv2:
        return DCNv2(self.meta["n_feat"], self.meta["n_users"], self.meta["n_cats"], self.meta["text_dim"],
                     self.p["emb_dim"], self.p["cross_layers"], tuple(self.p["deep_dims"]), self.p["dropout"], self.use_position)

    def _forward(self, d: DCNBatchData, position_mode: str = "clamp") -> torch.Tensor:
        pos = d.pos
        if self.use_position and position_mode == "clamp":
            pos = torch.full_like(pos, int(self.inference_position))   # position-bias mitigation at inference
        i_emb = self.item_emb[d.item]
        with amp_autocast(self.amp):
            s = self.net(d.x, d.q_emb.to(i_emb.dtype), d.s_emb.to(i_emb.dtype), i_emb, d.user, d.cat, pos)
        return s.float()

    def _val(self, val: DCNBatchData, lossf) -> tuple[float, float]:
        self.net.eval()
        tot, scores = 0.0, []
        with torch.no_grad():
            for s in range(0, val.n_queries, 256):
                sub = val.subset(torch.arange(s, min(s + 256, val.n_queries), device=self.device))
                sc = self._forward(sub, "clamp")
                tot += lossf(sc, sub.label, sub.mask).item() * sub.n_queries
                scores.append(sc.masked_fill(~sub.mask, NEG).cpu().numpy())
        sc = np.concatenate(scores)
        nd = ndcg_at_k(sc, val.label.cpu().numpy().astype(float), val.mask.cpu().numpy(), 10)
        return tot / val.n_queries, float(np.nanmean(nd))

    def fit(self, train: DCNBatchData, val: DCNBatchData) -> "DCNv2Ranker":
        """Mini-batch training over queries with AMP; keeps the best-val-NDCG@10 weights."""
        lossf = LOSSES[self.loss_name]
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"])
        epochs, bq = self.p["epochs"], self.p["batch_queries"]
        steps = epochs * ((train.n_queries + bq - 1) // bq)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.p["lr"], total_steps=steps, pct_start=0.15)
        scaler = make_grad_scaler(self.amp)
        best, best_state = -1.0, None
        self.history = []
        for ep in range(1, epochs + 1):
            self.net.train()
            t0 = time.time()
            perm = torch.randperm(train.n_queries, device=self.device)
            run, nb = 0.0, 0
            for s in range(0, train.n_queries, bq):
                sub = train.subset(perm[s:s + bq])
                opt.zero_grad(set_to_none=True)
                sc = self._forward(sub, "actual")           # real display positions while training
                loss = lossf(sc, sub.label, sub.mask)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                scaler.step(opt); scaler.update(); sched.step()
                run += loss.item(); nb += 1
            vl, vn = self._val(val, lossf)
            rec = {"epoch": ep, "train_loss": run / nb, "val_loss": vl, "val_ndcg@10": vn, "sec": time.time() - t0}
            self.history.append(rec)
            log.info(f"DCN[{self.loss_name}{'+pos' if self.use_position else ''}] ep{ep:02d} "
                     f"train={rec['train_loss']:.4f} val={vl:.4f} val_ndcg@10={vn:.4f} ({rec['sec']:.1f}s)")
            if vn > best:
                best, best_state = vn, {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        log.info(f"DCN best val ndcg@10={best:.4f} amp={self.amp}")
        return self

    @torch.no_grad()
    def predict(self, d: DCNBatchData, position_mode: str = "clamp") -> np.ndarray:
        """Return flat scores aligned with the original row order."""
        self.net.eval()
        out = []
        for s in range(0, d.n_queries, 256):
            sub = d.subset(torch.arange(s, min(s + 256, d.n_queries), device=self.device))
            out.append(self._forward(sub, position_mode).cpu().numpy())
        padded = np.concatenate(out)
        mask = d.mask.cpu().numpy()
        flat = np.empty(int(mask.sum()), np.float32)
        for q in range(d.n_queries):
            flat[d.bounds[q]:d.bounds[q + 1]] = padded[q, mask[q]]
        return flat

    def save(self, path: Path) -> None:
        torch.save({"state": self.net.state_dict(), "meta": self.meta, "loss": self.loss_name,
                    "use_position": self.use_position, "history": self.history, "cfg": self.p}, path)

    @classmethod
    def load(cls, path: Path, cfg: dict[str, Any], item_emb: np.ndarray) -> "DCNv2Ranker":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(cfg, ck["meta"]["n_feat"], ck["meta"]["n_users"], ck["meta"]["n_cats"], item_emb,
                loss=ck["loss"], use_position=ck["use_position"])
        m.net.load_state_dict(ck["state"])
        m.history = ck.get("history", [])
        return m
