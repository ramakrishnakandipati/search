"""FP16 Cross-Encoder (PyTorch CUDA) + ONNX export / ONNX Runtime runner."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch
from ..config import get_device, get_settings
from ..logger import get_logger

log = get_logger()


def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def _load_with_fallback(name: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg = get_settings().models
    for n in [name] + [m for m in cfg.get("cross_encoder_fallbacks", []) if m != name]:
        try:
            tok = AutoTokenizer.from_pretrained(n)
            mdl = AutoModelForSequenceClassification.from_pretrained(n)
            if n != name: log.warning("Cross-encoder %s unavailable; fell back to %s", name, n)
            return n, tok, mdl
        except Exception as e:
            log.warning("could not load cross-encoder %s: %s", n, str(e)[:200])
    raise RuntimeError("no cross-encoder could be loaded")


class CrossEncoder:
    def __init__(self, name: str | None = None, batch_size: int = 64):
        cfg = get_settings().models
        dm = get_device()
        self.name, self.tok, mdl = _load_with_fallback(name or cfg["cross_encoder"])
        self.max_length, self.batch_size, self.dm = cfg.get("max_length", 256), batch_size, dm
        self.model = mdl.to(dm.device, dtype=dm.dtype).eval()

    def _tokenize(self, q, docs):
        return self.tok([q] * len(docs), docs, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        """Raw logits for (query, doc) pairs; length-sorted batching; returns array aligned to `docs`."""
        if not docs: return np.zeros(0, dtype=np.float32)
        order = np.argsort([len(d) for d in docs]); out = np.zeros(len(docs), dtype=np.float32)
        with torch.inference_mode():
            for i in range(0, len(docs), self.batch_size):
                ix = order[i:i + self.batch_size]
                enc = self._tokenize(query, [docs[j] for j in ix]).to(self.dm.device)
                out[ix] = self.model(**enc).logits.float().view(-1).cpu().numpy()
        return out

    def score_prob(self, query, docs):
        l = self.score(query, docs); return l, sigmoid(l).astype(np.float32)

    # ---------------- ONNX -----------------
    def export_to_onnx(self, path: Path, fp16: bool | None = None) -> dict:
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        fp16 = self.dm.cuda if fp16 is None else fp16
        enc = self._tokenize("sample query", ["sample document text for export", "another longer document for dynamic axes"])
        names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in enc]
        class W(torch.nn.Module):
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, *a): return s.m(**dict(zip(names, a))).logits
        import shutil, tempfile, onnx, onnxruntime as ort
        for use16 in ([True, False] if fp16 else [False]):
            tmp = Path(tempfile.mkdtemp(prefix="onnx_export_", dir=path.parent))  # big models spill into many external-data files
            try:
                m = W(self.model.to(self.dm.device, dtype=torch.float16 if use16 else torch.float32)).eval()
                args = tuple(enc[k].to(self.dm.device) for k in names)
                axes = {k: {0: "batch", 1: "seq"} for k in names}; axes["logits"] = {0: "batch"}
                with torch.inference_mode():
                    torch.onnx.export(m, args, str(tmp / "m.onnx"), input_names=names, output_names=["logits"],
                                      dynamic_axes=axes, opset_version=17, dynamo=False)
                ort.InferenceSession(str(tmp / "m.onnx"), providers=["CPUExecutionProvider"])  # fp16 graphs can be type-inconsistent
                graph = onnx.load(str(tmp / "m.onnx"))  # pulls external tensors in
                for f in (path, path.with_name(path.name + ".data")): f.unlink(missing_ok=True)
                onnx.save_model(graph, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location=path.name + ".data", size_threshold=1024)
                self.model.to(self.dm.device, dtype=self.dm.dtype)
                return {"path": str(path), "fp16": use16, "inputs": names}
            except Exception as e:
                log.warning("ONNX export (fp16=%s) failed: %s", use16, str(e)[:300])
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        self.model.to(self.dm.device, dtype=self.dm.dtype)
        raise RuntimeError("ONNX export failed")


class OnnxCrossEncoderRunner:
    def __init__(self, onnx_path: Path, tokenizer_name: str, batch_size: int = 64):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        avail = ort.get_available_providers()
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in avail]
        self.sess = ort.InferenceSession(str(onnx_path), providers=prov)
        self.providers = self.sess.get_providers()
        self.tok = AutoTokenizer.from_pretrained(tokenizer_name)
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.max_length, self.batch_size = get_settings().models.get("max_length", 256), batch_size

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        if not docs: return np.zeros(0, dtype=np.float32)
        order = np.argsort([len(d) for d in docs]); out = np.zeros(len(docs), dtype=np.float32)
        for i in range(0, len(docs), self.batch_size):
            ix = order[i:i + self.batch_size]
            enc = self.tok([query] * len(ix), [docs[j] for j in ix], padding=True, truncation=True, max_length=self.max_length, return_tensors="np")
            out[ix] = self.sess.run(["logits"], {k: enc[k].astype(np.int64) for k in self.inputs})[0].astype(np.float32).reshape(-1)
        return out

    def score_prob(self, query, docs):
        l = self.score(query, docs); return l, sigmoid(l).astype(np.float32)
