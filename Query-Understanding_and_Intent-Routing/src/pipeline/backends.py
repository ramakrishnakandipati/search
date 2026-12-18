"""Student inference backends. All return calibrated vertical probabilities + word-level BIO tags.

    PyTorchBackend   - checkpoint on CUDA (bf16/fp16 autocast) or CPU
    OnnxBackend      - ONNX Runtime (TensorRT -> CUDA -> CPU providers), CRF decoded on host
    HeuristicBackend - dictionary/regex tagger used when no trained checkpoint exists (and in unit tests)
"""
from __future__ import annotations

import os

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch

from src.config import load_config, out_dir
from src.models.multitask_deberta import CRF, MultiTaskDeberta
from src.pipeline.normalizer import is_negation_cue, parse_price
from src.pipeline.taxonomy_grounder import TaxonomyGrounder
from src.train.dataset import encode_words, load_tokenizer, make_collate
from src.utils.gpu_monitor import amp_dtype, get_device
from src.utils.logger import get_logger

log = get_logger("backend")
CFG = load_config()
VERTICALS: list[str] = CFG["model"]["verticals"]
TAGS: list[str] = CFG["model"]["tags"]


@dataclass
class StudentOutput:
    probs: np.ndarray        # [V] calibrated
    tags: list[str]          # one per input word


class Backend(Protocol):
    name: str          # onnx_gpu | onnx_cpu | pytorch_cuda | pytorch_cpu | heuristic
    execution_path: str

    def infer(self, batch_words: list[list[str]]) -> list[StudentOutput]: ...


def _collate(tok, batch_words: list[list[str]], max_len: int) -> dict[str, torch.Tensor]:
    items = []
    for w in batch_words:
        e = encode_words(tok, w, max_len)
        items.append({**e, "tag_ids": [0] * len(e["word_index"]), "intent": 0})
    return make_collate(tok.pad_token_id)(items)


def _pad_tags(tags: list[str], n_words: int) -> list[str]:
    return tags + ["O"] * (n_words - len(tags))  # words truncated by max_length are left untagged


class PyTorchBackend:
    def __init__(self, ckpt: Path | None = None, device: torch.device | None = None) -> None:
        self.ckpt = ckpt or out_dir("checkpoints")
        self.device = device or get_device()
        self.model = MultiTaskDeberta.load(self.ckpt, self.device)
        self.tok = load_tokenizer(self.ckpt)
        self.max_len = CFG["model"]["max_length"]
        self.name = "pytorch_cuda" if self.device.type == "cuda" else "pytorch_cpu"
        self.execution_path = f"student_{self.name}"

    @torch.no_grad()
    def infer(self, batch_words: list[list[str]]) -> list[StudentOutput]:
        b = {k: v.to(self.device) for k, v in _collate(self.tok, batch_words, self.max_len).items()}
        with torch.autocast(device_type=self.device.type, dtype=amp_dtype(), enabled=self.device.type == "cuda"):
            logits, em = self.model(b["input_ids"], b["attention_mask"], b["word_index"])
        paths = self.model.crf.decode(em, b["word_mask"])
        probs = self.model.calibrated_probs(logits).cpu().numpy()
        return [StudentOutput(probs[i], _pad_tags([TAGS[j] for j in p], len(batch_words[i]))) for i, p in enumerate(paths)]


class OnnxBackend:
    def __init__(self, onnx_path: Path | None = None, ckpt: Path | None = None) -> None:
        import onnxruntime as ort
        self.onnx_path = onnx_path or (out_dir("onnx") / "model.onnx")
        ckpt = ckpt or out_dir("checkpoints")
        avail = ort.get_available_providers()
        providers = [p for p in (("TensorrtExecutionProvider",) if os.getenv("QU_ENABLE_TRT") == "1" else ()) + ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=so, providers=providers)
        self.provider = self.session.get_providers()[0]
        gpu = self.provider in ("TensorrtExecutionProvider", "CUDAExecutionProvider")
        self.name = "onnx_gpu" if gpu else "onnx_cpu"
        self.execution_path = f"student_{self.name}"
        sd = torch.load(ckpt / "model.pt", map_location="cpu")
        self.crf = CRF(TAGS)
        self.crf.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("crf.")})
        self.temperature = float(sd["temperature"].item())
        self.tok = load_tokenizer(ckpt)
        self.max_len = CFG["model"]["max_length"]

    def run_raw(self, batch: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
        feed = {"input_ids": batch["input_ids"].numpy().astype(np.int64),
                "attention_mask": batch["attention_mask"].numpy().astype(np.int64),
                "word_index": batch["word_index"].numpy().astype(np.int64)}
        logits, em = self.session.run(["intent_logits", "emissions"], feed)
        return logits, em

    def infer(self, batch_words: list[list[str]]) -> list[StudentOutput]:
        batch = _collate(self.tok, batch_words, self.max_len)
        logits, em = self.run_raw(batch)
        paths = self.crf.decode(torch.from_numpy(em).float(), batch["word_mask"])
        z = logits.astype(np.float64) / max(self.temperature, 1e-3)
        z -= z.max(1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        return [StudentOutput(probs[i], _pad_tags([TAGS[j] for j in p], len(batch_words[i]))) for i, p in enumerate(paths)]


class HeuristicBackend:
    """Dictionary/regex tagger. Deterministic, no GPU; confidence reflects how much evidence was found."""
    name = "heuristic"
    execution_path = "student_heuristic"

    def __init__(self, grounder: TaxonomyGrounder | None = None) -> None:
        self.g = grounder or TaxonomyGrounder()

    def _tag(self, words: list[str]) -> list[str]:
        tags = ["O"] * len(words)
        text = " ".join(words)
        pm = parse_price(text)
        if pm:
            pos = 0
            for i, w in enumerate(words):
                s, e = pos, pos + len(w)
                if s < pm.end and e > pm.start:
                    tags[i] = "B-PRICE_EXPR" if all(t != "B-PRICE_EXPR" for t in tags) else "I-PRICE_EXPR"
                pos = e + 1
        order = [("category", "CATEGORY"), ("brand", "BRAND"), ("color", "COLOR"), ("material", "MATERIAL"), ("occasion", "OCCASION")]
        i = 0
        while i < len(words):
            if tags[i] != "O":
                i += 1
                continue
            if is_negation_cue(words[i]) and i + 1 < len(words):
                for n in (2, 1):
                    seg = " ".join(words[i + 1:i + 1 + n])
                    if len(words[i + 1:i + 1 + n]) == n and self.g.ground_any(seg) and all(t == "O" for t in tags[i:i + 1 + n]):
                        tags[i] = "B-NEGATION"
                        for k in range(1, n + 1):
                            tags[i + k] = "I-NEGATION"
                        i += 1 + n
                        break
                else:
                    i += 1
                continue
            hit = None
            for n in (3, 2, 1):
                seg = " ".join(words[i:i + n])
                if len(words[i:i + n]) < n:
                    continue
                for etype, label in order:
                    idx = self.g.index[etype]
                    from src.pipeline.taxonomy_grounder import _norm
                    if _norm(seg) in idx and all(t == "O" for t in tags[i:i + n]):
                        hit = (n, label)
                        break
                if hit:
                    break
            if hit:
                n, label = hit
                tags[i] = f"B-{label}"
                for k in range(1, n):
                    tags[i + k] = f"I-{label}"
                i += n
            else:
                i += 1
        return tags

    def infer(self, batch_words: list[list[str]]) -> list[StudentOutput]:
        outs = []
        for words in batch_words:
            tags = self._tag(words)
            votes = np.full(len(VERTICALS), 0.02)
            for i, t in enumerate(tags):
                if t.endswith("CATEGORY") and t.startswith("B-"):
                    j = i + 1
                    while j < len(words) and tags[j] == "I-CATEGORY":
                        j += 1
                    m = self.g.ground(" ".join(words[i:j]), "category")
                    if m and m.vertical:
                        votes[VERTICALS.index(m.vertical)] += 1.0
                elif t == "B-BRAND":
                    m = self.g.ground(words[i], "brand")
                    if m and m.vertical:
                        votes[VERTICALS.index(m.vertical)] += 0.4
            if votes.max() < 0.3:
                votes[VERTICALS.index("general_fallback")] = 1.0
            probs = votes / votes.sum()
            outs.append(StudentOutput(probs, tags))
        return outs


def select_backend(preference: str | None = None) -> Backend:
    pref = (preference or CFG["backend"]).lower()
    ck = out_dir("checkpoints") / "model.pt"
    ox = out_dir("onnx") / "model.onnx"
    if pref in ("auto", "onnx") and ox.exists() and ck.exists():
        try:
            return OnnxBackend()
        except Exception as e:  # pragma: no cover - environment dependent
            log.warning("ONNX backend unavailable (%s)", e)
    if pref in ("auto", "onnx", "pytorch") and ck.exists():
        try:
            return PyTorchBackend()
        except Exception as e:  # pragma: no cover
            log.warning("PyTorch backend unavailable (%s)", e)
    log.warning("no trained checkpoint found -> heuristic backend")
    return HeuristicBackend()
