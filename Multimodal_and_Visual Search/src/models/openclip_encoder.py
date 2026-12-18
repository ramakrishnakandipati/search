"""OpenCLIP ViT-L-14 (laion2b_s32b_b82k) encoder, used as the benchmark baseline."""
from __future__ import annotations
import torch
from src.models.base_encoder import BaseEncoder, log


class OpenCLIPEncoder(BaseEncoder):
    name = "openclip"

    def __init__(self):
        super().__init__()
        import open_clip
        log.info("loading OpenCLIP %s/%s on %s", self.s.openclip_model, self.s.openclip_pretrained, self.device)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            self.s.openclip_model, pretrained=self.s.openclip_pretrained, device=self.device)
        self.model.eval()
        self.tok = open_clip.get_tokenizer(self.s.openclip_model)
        self.dim = self.model.text_projection.shape[1]

    def _img_batch(self, imgs):
        x = torch.stack([self.preprocess(i) for i in imgs]).to(self.device)
        return self.model.encode_image(x)

    def _txt_batch(self, texts):
        return self.model.encode_text(self.tok(texts).to(self.device))
