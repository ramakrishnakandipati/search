"""Joint DeBERTa-v3 multi-task model: vertical/intent head + token NER head with a vectorized CRF."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

NEG = -1e4


def illegal_transition_mask(tags: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """BIO constraints: (transition [T,T] from->to, start [T], end [T]); 1 = forbidden."""
    n = len(tags)
    trans = torch.zeros(n, n)
    start = torch.zeros(n)
    for j, tj in enumerate(tags):
        if tj.startswith("I-"):
            start[j] = 1
            for i, ti in enumerate(tags):
                if ti == "O" or ti[2:] != tj[2:]:
                    trans[i, j] = 1
    return trans, start, torch.zeros(n)


class CRF(nn.Module):
    """Linear-chain CRF with BIO-constrained transitions. Inputs are word-level emissions [B, W, T]."""

    def __init__(self, tags: list[str]) -> None:
        super().__init__()
        n = len(tags)
        self.n = n
        self.transitions = nn.Parameter(torch.zeros(n, n))
        self.start = nn.Parameter(torch.zeros(n))
        self.end = nn.Parameter(torch.zeros(n))
        t, s, e = illegal_transition_mask(tags)
        self.register_buffer("bad_trans", t * NEG)
        self.register_buffer("bad_start", s * NEG)
        self.register_buffer("bad_end", e * NEG)

    def _params(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.transitions + self.bad_trans, self.start + self.bad_start, self.end + self.bad_end

    def nll(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Mean negative log-likelihood over the batch."""
        emissions = emissions.float()
        trans, start, end = self._params()
        mask_f = mask.float()
        B, W, T = emissions.shape
        lengths = mask.long().sum(1)
        # gold score
        score = start[tags[:, 0]] + emissions[:, 0].gather(1, tags[:, :1]).squeeze(1)
        for t in range(1, W):
            step = trans[tags[:, t - 1], tags[:, t]] + emissions[:, t].gather(1, tags[:, t:t + 1]).squeeze(1)
            score = score + step * mask_f[:, t]
        last = tags.gather(1, (lengths - 1).clamp(min=0).unsqueeze(1)).squeeze(1)
        score = score + end[last]
        # partition
        alpha = start.unsqueeze(0) + emissions[:, 0]
        for t in range(1, W):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0) + emissions[:, t].unsqueeze(1), dim=1)
            alpha = torch.where(mask[:, t].unsqueeze(1), nxt, alpha)
        logz = torch.logsumexp(alpha + end.unsqueeze(0), dim=1)
        return (logz - score).mean()

    @torch.no_grad()
    def decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> list[list[int]]:
        emissions = emissions.float()
        trans, start, end = self._params()
        B, W, T = emissions.shape
        score = start.unsqueeze(0) + emissions[:, 0]
        history: list[torch.Tensor] = []
        for t in range(1, W):
            cand = score.unsqueeze(2) + trans.unsqueeze(0)          # [B, from, to]
            best, idx = cand.max(dim=1)
            nxt = best + emissions[:, t]
            m = mask[:, t].unsqueeze(1)
            score = torch.where(m, nxt, score)
            history.append(torch.where(m, idx, torch.arange(T, device=idx.device).expand(B, T)))
        score = score + end.unsqueeze(0)
        best_last = score.argmax(1)
        lengths = mask.long().sum(1).tolist()
        paths: list[list[int]] = []
        hist = torch.stack(history, 1) if history else None            # [B, W-1, T]
        for b in range(B):
            cur = int(best_last[b])
            seq = [cur]
            for t in range(W - 2, -1, -1):
                cur = int(hist[b, t, cur])
                seq.append(cur)
            seq.reverse()
            paths.append(seq[: lengths[b]])
        return paths


class MultiTaskDeberta(nn.Module):
    """Backbone -> attention pooling -> vertical head; first-subword gather -> emissions -> CRF."""

    def __init__(self, backbone: str, verticals: list[str], tags: list[str], dropout: float = 0.1,
                 crf_lambda: float = 0.5, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone_name, self.verticals, self.tags = backbone, verticals, tags
        self.crf_lambda, self.dropout_p = crf_lambda, dropout
        if pretrained:
            self.encoder = AutoModel.from_pretrained(backbone, dtype=torch.float32)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(backbone))
        h = self.encoder.config.hidden_size
        self.attn_pool = nn.Linear(h, 1)
        self.drop = nn.Dropout(dropout)
        self.intent_head = nn.Linear(h, len(verticals))
        self.emission_head = nn.Linear(h, len(tags))
        self.crf = CRF(tags)
        self.register_buffer("temperature", torch.ones(1))

    # ---------------------------------------------------------------- forward
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, word_index: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (intent_logits [B,V], emissions [B,W,T]). This is exactly the ONNX graph."""
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        scores = self.attn_pool(hidden).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
        w = torch.softmax(scores.float(), dim=-1).to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * w).sum(1)
        intent_logits = self.intent_head(self.drop(pooled))
        idx = word_index.unsqueeze(-1).expand(-1, -1, hidden.size(-1))
        word_h = hidden.gather(1, idx)
        emissions = self.emission_head(self.drop(word_h))
        return intent_logits, emissions

    def loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        logits, emissions = self(batch["input_ids"], batch["attention_mask"], batch["word_index"])
        ce = F.cross_entropy(logits.float(), batch["intent"])
        nll = self.crf.nll(emissions, batch["tag_ids"], batch["word_mask"])
        total = ce + self.crf_lambda * nll
        return total, {"ce": float(ce), "crf_nll": float(nll)}

    # ---------------------------------------------------------------- inference helpers
    def calibrated_probs(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(logits.float() / self.temperature.clamp(min=1e-3), dim=-1)

    def meta(self) -> dict[str, Any]:
        return {"backbone": self.backbone_name, "verticals": self.verticals, "tags": self.tags,
                "dropout": self.dropout_p, "crf_lambda": self.crf_lambda, "temperature": float(self.temperature.item())}

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "model.pt")
        (directory / "meta.json").write_text(json.dumps(self.meta(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, device: str | torch.device = "cpu") -> "MultiTaskDeberta":
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        m = cls(meta["backbone"], meta["verticals"], meta["tags"], meta["dropout"], meta["crf_lambda"], pretrained=False)
        m.load_state_dict(torch.load(directory / "model.pt", map_location="cpu"))
        m.temperature.fill_(meta["temperature"])
        return m.to(device).eval()


class ExportWrapper(nn.Module):
    """ONNX-facing module: (input_ids, attention_mask, word_index) -> (intent_logits, emissions)."""

    def __init__(self, model: MultiTaskDeberta) -> None:
        super().__init__()
        self.m = model

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, word_index: torch.Tensor):
        return self.m(input_ids, attention_mask, word_index)
