"""GPU fine-tuning and beam-search inference for the t5-small query rewriter."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, T5ForConditionalGeneration, get_linear_schedule_with_warmup

from src.config import out_path
from src.utils.gpu_utils import Timer, amp_context, amp_dtype, get_device
from src.utils.logger import get_logger

log = get_logger("t5")
PREFIX = "reformulate: "


class T5Rewriter:
    def __init__(self, cfg: dict, model_dir: Path | None = None):
        self.cfg = cfg["t5"]
        self.device = get_device()
        self.dtype = amp_dtype(self.cfg.get("dtype", "bfloat16"))
        self.model_dir = Path(model_dir) if model_dir else out_path("models", "t5_rewriter")
        self.tok = None
        self.model = None

    # ---------------- training ----------------
    def _encode(self, df: pd.DataFrame):
        ml = self.cfg["max_len"]
        x = self.tok([PREFIX + s for s in df.source], max_length=ml, truncation=True, padding=False)["input_ids"]
        y = self.tok(list(df.target), max_length=ml, truncation=True, padding=False)["input_ids"]
        return list(zip(x, y))

    def _collate(self, batch):
        pad = self.tok.pad_token_id
        mx = max(len(b[0]) for b in batch); my = max(len(b[1]) for b in batch)
        ids = torch.tensor([b[0] + [pad] * (mx - len(b[0])) for b in batch])
        lab = torch.tensor([b[1] + [-100] * (my - len(b[1])) for b in batch])
        return ids, (ids != pad).long(), lab

    def _eval_epoch(self, loader):
        self.model.eval()
        tot_loss = tot_tok = correct = 0
        with torch.no_grad():
            for ids, mask, lab in loader:
                ids, mask, lab = ids.to(self.device), mask.to(self.device), lab.to(self.device)
                with amp_context(self.device, self.dtype):
                    out = self.model(input_ids=ids, attention_mask=mask, labels=lab)
                valid = lab != -100
                n = int(valid.sum())
                tot_loss += out.loss.item() * n
                correct += int(((out.logits.argmax(-1) == lab) & valid).sum())
                tot_tok += n
        return tot_loss / tot_tok, correct / tot_tok

    def train(self, train_df: pd.DataFrame, val_df: pd.DataFrame, seed: int = 42) -> dict:
        c = self.cfg
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(c["model_name"])
        self.model = T5ForConditionalGeneration.from_pretrained(c["model_name"]).to(self.device)
        tr_loader = DataLoader(self._encode(train_df), batch_size=c["batch_size"], shuffle=True, collate_fn=self._collate)
        va_loader = DataLoader(self._encode(val_df), batch_size=c["batch_size"] * 2, shuffle=False, collate_fn=self._collate)
        opt = torch.optim.AdamW(self.model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        total = len(tr_loader) * c["epochs"]
        sched = get_linear_schedule_with_warmup(opt, int(total * c["warmup_ratio"]), total)
        use_scaler = self.dtype == torch.float16 and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)  # no-op for bf16
        hist, best = [], math.inf
        t_start = time.time()
        for ep in range(1, c["epochs"] + 1):
            self.model.train()
            run_loss = run_tok = run_correct = 0
            for ids, mask, lab in tr_loader:
                ids, mask, lab = ids.to(self.device), mask.to(self.device), lab.to(self.device)
                with amp_context(self.device, self.dtype):
                    out = self.model(input_ids=ids, attention_mask=mask, labels=lab)
                scaler.scale(out.loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
                valid = lab != -100
                n = int(valid.sum())
                run_loss += out.loss.item() * n
                run_correct += int(((out.logits.argmax(-1) == lab) & valid).sum())
                run_tok += n
            vl, vacc = self._eval_epoch(va_loader)
            rec = dict(epoch=ep, train_loss=run_loss / run_tok, train_token_acc=run_correct / run_tok, val_loss=vl, val_token_acc=vacc)
            hist.append(rec)
            saved = vl < best
            if saved:
                best = vl
                self.model_dir.mkdir(parents=True, exist_ok=True)
                self.model.save_pretrained(self.model_dir)
                self.tok.save_pretrained(self.model_dir)
            log.info(f"epoch {ep}/{c['epochs']} train_loss={rec['train_loss']:.4f} val_loss={vl:.4f} val_acc={vacc:.4f}{' *saved' if saved else ''}")
        summary = dict(history=hist, best_val_loss=best, train_seconds=round(time.time() - t_start, 1),
                       peak_vram_mb=round(torch.cuda.max_memory_allocated() / 1e6, 1) if self.device.type == "cuda" else 0,
                       dtype=str(self.dtype), n_train=len(train_df), n_val=len(val_df))
        out_path("metrics", "t5_training_history.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        self.load()
        return summary

    # ---------------- inference ----------------
    def load(self) -> "T5Rewriter":
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = T5ForConditionalGeneration.from_pretrained(self.model_dir).to(self.device).eval()
        return self

    @torch.no_grad()
    def rewrite_batch(self, queries: list[str], n: int | None = None, beams: int | None = None) -> tuple[list[list[tuple[str, float]]], float]:
        """Returns (per-query list of (rewrite, confidence)), total GPU latency ms. confidence = exp(length-normalised log-prob)."""
        beams = beams or self.cfg["num_beams"]
        n = min(n or beams, beams)
        enc = self.tok([PREFIX + q for q in queries], return_tensors="pt", padding=True, truncation=True, max_length=self.cfg["max_len"]).to(self.device)
        with Timer(self.device) as t, amp_context(self.device, self.dtype):
            out = self.model.generate(**enc, num_beams=beams, num_return_sequences=n, max_new_tokens=self.cfg["max_len"],
                                      output_scores=True, return_dict_in_generate=True, early_stopping=True)
        texts = self.tok.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().exp().tolist()
        res = []
        for i in range(len(queries)):
            seen, cands = set(), []
            for tx, sc in zip(texts[i * n:(i + 1) * n], scores[i * n:(i + 1) * n]):
                tx = " ".join(tx.split())
                if tx and tx not in seen:
                    seen.add(tx); cands.append((tx, round(sc, 4)))
            res.append(cands)
        return res, t.ms

    def rewrite(self, query: str, n: int | None = None) -> tuple[list[tuple[str, float]], float]:
        r, ms = self.rewrite_batch([query], n)
        return r[0], ms
