"""PyTorch datasets: catalog image encoding + CIR triplet training."""
from __future__ import annotations
import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from config.settings import get_settings
from src.data.synthetic_catalog import COLOR_NAMES, split_groups

MOD_TEMPLATES = ["in {c}", "this one in {c}", "same style but in {c}", "{c} version of this", "make it {c}",
                 "same but {c}"]


class CatalogImageDataset(Dataset):
    """Yields PIL images (collate by list) – used by encoders / DataLoader pipelines."""
    def __init__(self, df: pd.DataFrame, root: Path | None = None):
        self.df, self.root = df.reset_index(drop=True), root or get_settings().data_dir

    def __len__(self): return len(self.df)
    def __getitem__(self, i): return Image.open(self.root / self.df.image_path.iloc[i]).convert("RGB")


def make_modifier(color: str, rng: random.Random, price: float | None = None) -> str:
    m = rng.choice(MOD_TEMPLATES).format(c=color)
    return m + (f" under ${int(price)}" if price else "")


def build_triplet_specs(df: pd.DataFrame, seed: int = 42, n_templates: int = 3):
    """Color-swap triplets (ref_idx, modifier_text, target_idx) from TRAIN groups only (held-out groups excluded)."""
    _, train_groups = split_groups(df, seed)
    rng = random.Random(seed)
    solid = df[df.pattern == "solid"]
    idx = {(r.category, r.silhouette, r.material, r.color): i for i, r in solid.iterrows()}
    specs = []
    for (cat, sil, mat) in sorted(train_groups):
        for rc in COLOR_NAMES:
            for tc in COLOR_NAMES:
                if rc == tc or (cat, sil, mat, rc) not in idx:
                    continue
                for _ in range(n_templates):
                    price = None
                    if rng.random() < 0.25:
                        price = float(int(df.loc[idx[(cat, sil, mat, tc)], "price"] // 10 * 10 + 20))
                    specs.append((idx[(cat, sil, mat, rc)], make_modifier(tc, rng, price), idx[(cat, sil, mat, tc)]))
    return specs


class CIRTripletDataset(Dataset):
    """(reference_image_emb, modifier_text_emb) -> target_image_index (for InfoNCE over the catalog)."""
    def __init__(self, ref_emb: torch.Tensor, txt_emb: torch.Tensor, target_idx: torch.Tensor):
        self.r, self.t, self.y = ref_emb, txt_emb, target_idx

    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.r[i], self.t[i], self.y[i]
