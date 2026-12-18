"""SigLIP (sigmoid-loss) image/text encoder on CUDA bf16/fp16 + zero-shot attribute probe."""
from __future__ import annotations
import numpy as np
import torch
from transformers import AutoModel, AutoProcessor
from config.settings import get_settings
from src.models.base_encoder import BaseEncoder, l2norm, log


def _feat(o):
    return o if isinstance(o, torch.Tensor) else o.pooler_output  # transformers>=5 returns ModelOutput


class SigLIPEncoder(BaseEncoder):
    name = "siglip"

    def __init__(self, model_id: str | None = None):
        super().__init__()
        mid = model_id or self.s.siglip_model
        log.info("loading SigLIP %s on %s (%s)", mid, self.device, self.dtype)
        self.model = AutoModel.from_pretrained(mid, dtype=self.dtype if self.device == "cuda" else torch.float32)
        self.model.to(self.device).eval()
        self.proc = AutoProcessor.from_pretrained(mid)
        self.dim = self.model.config.text_config.projection_size if hasattr(self.model.config.text_config, "projection_size") \
            else self.model.config.text_config.hidden_size
        self.scale = float(self.model.logit_scale.exp().item())
        self.bias = float(self.model.logit_bias.item())
        self._probe_cache: dict | None = None

    def _img_batch(self, imgs):
        px = self.proc(images=imgs, return_tensors="pt")["pixel_values"].to(self.device, self.model.dtype)
        return _feat(self.model.get_image_features(pixel_values=px))

    def _txt_batch(self, texts):
        t = self.proc(text=[x.lower() for x in texts], padding="max_length", max_length=64, truncation=True,
                      return_tensors="pt")
        return _feat(self.model.get_text_features(input_ids=t["input_ids"].to(self.device)))

    # ---- SigLIP pairwise sigmoid score: sigma(scale * cos + bias)
    def sigmoid_scores(self, text_emb: np.ndarray, img_embs: np.ndarray) -> np.ndarray:
        cos = img_embs @ np.asarray(text_emb, np.float32).reshape(-1)
        return 1.0 / (1.0 + np.exp(-(self.scale * cos + self.bias)))

    # ---- zero-shot attribute probe
    def probe_attributes(self, img_emb: np.ndarray, vocab: dict[str, list[str]] | None = None) -> dict[str, dict]:
        """Returns {attr: {label, score}} using sigmoid scores of 'a photo of a {x}' prompts."""
        if self._probe_cache is None or vocab is not None:
            from src.data.synthetic_catalog import CATS, COLOR_NAMES
            v = vocab or {
                "category": [c.replace("_", " ") for c in CATS],
                "color": COLOR_NAMES,
                "material": sorted({m for c in CATS.values() for m in c["mat"]}),
            }
            tmpl = {"category": "a product photo of {}", "color": "a product photo of a {} item",
                    "material": "a product photo of a {} product"}
            embs = {k: self.encode_texts([tmpl.get(k, "a photo of {}").format(x) for x in xs]) for k, xs in v.items()}
            self._probe_cache = {"vocab": v, "embs": embs}
        pc = self._probe_cache
        e = np.asarray(img_emb, np.float32).reshape(-1)
        res = {}
        for k, xs in pc["vocab"].items():
            logits = pc["embs"][k] @ e * self.scale + self.bias
            if k == "material" and "category" in res:  # restrict to materials valid for the detected category
                from src.data.synthetic_catalog import CATS
                allowed = CATS.get(res["category"]["label"].replace(" ", "_"), {}).get("mat")
                if allowed:
                    logits = np.where(np.array([x in allowed for x in xs]), logits, -1e9)
            i = int(np.argmax(logits))
            p = np.exp(logits - logits.max()); p /= p.sum()
            res[k] = {"label": xs[i], "score": float(p[i])}
        return res
