"""Core search engine: image / text / composed retrieval (3 fusion modes) with 2-stage rerank."""
from __future__ import annotations
import time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from config.settings import get_settings
from src.index.reranker import Reranker
from src.index.vector_store import VectorStore, normalize_category, normalize_color, normalize_material
from src.models.base_encoder import l2norm, load_image
from src.models.fusion import vector_arithmetic
from src.models.qwen_vl_reasoner import HardFilters, QwenVLReasoner, VLMAnalysis, parse_modifier
from src.utils.logger import get_logger

log = get_logger("engine")
FUSION_MODES = ("vlm_guided", "combiner_mlp", "vector_arithmetic")
META_COLS = ["sku_id", "title", "category", "silhouette", "color", "secondary_color", "material", "style", "pattern",
             "price", "margin", "in_stock", "image_path"]


class Timer:
    def __init__(self): self.ms: dict[str, float] = {}
    @contextmanager
    def stage(self, name):
        t = time.perf_counter()
        yield
        self.ms[name] = round(self.ms.get(name, 0) + (time.perf_counter() - t) * 1000, 2)
    def total(self): return round(sum(self.ms.values()), 2)


class Retriever:
    """encoder + store (+ reranker) -> ranked product dicts. Used for SigLIP (primary) and OpenCLIP (benchmark)."""
    def __init__(self, encoder, store: VectorStore, siglip_scoring: bool = False):
        self.enc, self.store = encoder, store
        self.reranker = Reranker(encoder if siglip_scoring else None)
        self.s = get_settings()

    def search_vec(self, q, filters=None, top_k=10, text_emb=None, t: Timer | None = None, w_cross=None):
        t = t or Timer()
        with t.stage("ann_retrieval"):
            idx, sc = self.store.search(q, self.s.top_k_ann, filters)
        with t.stage("rerank"):
            rows = self.store.meta.iloc[idx]
            order, final, parts = self.reranker.rerank(rows, self.store.vecs[idx], sc, text_emb, w_cross)
        out = []
        for rank, (o, f, p) in enumerate(zip(order[:top_k], final[:top_k], parts[:top_k]), 1):
            r = rows.iloc[o]
            d = {c: (r[c].item() if hasattr(r[c], "item") else r[c]) for c in META_COLS if c in r}
            d.update(rank=rank, score=float(f), similarity=p["sim"], cross_modal=p["cross"])
            out.append(d)
        return out

    def search_image(self, img, filters=None, top_k=10, t: Timer | None = None):
        t = t or Timer()
        with t.stage("encode_image"):
            z = self.enc.encode_images([load_image(img)])[0]
        return self.search_vec(z, filters, top_k, None, t), z, t

    def search_text(self, text, filters=None, top_k=10, t: Timer | None = None):
        t = t or Timer()
        with t.stage("encode_text"):
            z = self.enc.encode_texts([text])[0]
        return self.search_vec(z, filters, top_k, z, t), z, t


class SearchEngine:
    def __init__(self, siglip, store: VectorStore, openclip=None, store_oc: VectorStore | None = None,
                 combiner=None, reasoner: QwenVLReasoner | None = None):
        self.siglip, self.store = siglip, store
        self.primary = Retriever(siglip, store, siglip_scoring=True)
        self.bench = Retriever(openclip, store_oc) if openclip is not None and store_oc is not None else None
        self.combiner = combiner
        self.reasoner = reasoner or QwenVLReasoner()
        self.s = get_settings()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, with_openclip: bool = True) -> "SearchEngine":
        from src.models.combiner_net import load_combiner
        from src.models.siglip_encoder import SigLIPEncoder
        s = get_settings()
        sig = SigLIPEncoder()
        store = VectorStore.load("siglip")
        oc = store_oc = None
        if with_openclip and (s.indices_dir / "openclip_catalog.faiss").exists():
            from src.models.openclip_encoder import OpenCLIPEncoder
            oc, store_oc = OpenCLIPEncoder(), VectorStore.load("openclip")
        return cls(sig, store, oc, store_oc, load_combiner())

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _clean_filters(f: dict | None) -> dict:
        f = dict(f or {})
        f["category"], f["color"], f["material"] = (normalize_category(f.get("category")),
                                                    normalize_color(f.get("color")), normalize_material(f.get("material")))
        return {k: v for k, v in f.items() if v not in (None, "", False)}

    def probe_source(self, z_img: np.ndarray) -> dict:
        p = self.siglip.probe_attributes(z_img)
        return {k: v["label"] for k, v in p.items()}

    def _fallback_analysis(self, z_img: np.ndarray):
        def fn(image, modifier) -> VLMAnalysis:
            src = self.probe_source(z_img)
            pm = parse_modifier(modifier)
            cat = normalize_category(src["category"]) or src["category"]
            color = pm["color"] or src["color"]
            mat = pm["material"] or src["material"]
            noun = cat.replace("_", " ")
            cap = f"a {color} {mat} {noun}" if (pm["color"] or pm["material"]) else f"{modifier} {noun}"
            return VLMAnalysis(category=cat, material=src["material"], color=src["color"],
                               target_visual_caption=cap,
                               filters=HardFilters(category=cat, color=pm["color"], material=pm["material"],
                                                   max_price=pm["max_price"]))
        return fn

    # ------------------------------------------------------------------ public API
    def search_image(self, img, filters=None, top_k=10, model: str = "siglip"):
        r = self.bench if model == "openclip" and self.bench else self.primary
        f = self._clean_filters(filters)
        res, z, t = r.search_image(img, f, top_k)
        return dict(results=res, applied_filters=f, latency_ms={**t.ms, "total": t.total()}, model=r.enc.name,
                    _vectors=dict(image=z))

    def search_text(self, text, filters=None, top_k=10, model: str = "siglip"):
        r = self.bench if model == "openclip" and self.bench else self.primary
        f = self._clean_filters(filters)
        res, z, t = r.search_text(text, f, top_k)
        return dict(results=res, applied_filters=f, latency_ms={**t.ms, "total": t.total()}, model=r.enc.name,
                    _vectors=dict(text=z))

    def search_composed(self, img, modifier: str, mode: str = "vlm_guided", filters=None, top_k=10,
                        use_vlm_filters: bool = True, alpha=None, beta=None, gamma=None):
        if mode not in FUSION_MODES:
            raise ValueError(f"fusion_mode must be one of {FUSION_MODES}")
        t, s = Timer(), self.s
        img = load_image(img)
        user_f = self._clean_filters(filters)
        pm = parse_modifier(modifier)
        with t.stage("encode_image"):
            z_img = self.siglip.encode_images([img])[0]
        analysis, z_txt, cross_txt = None, None, None
        flt = dict(user_f)
        if pm["max_price"] is not None:  # business rule from text applies to every mode
            flt["max_price"] = min(pm["max_price"], flt.get("max_price", 1e9))
        a, b, g = (alpha, beta, gamma)

        if mode == "vlm_guided":
            a, b = (1.0 if a is None else a), (1.0 if b is None else b)
            with t.stage("vlm_reasoning"):
                analysis = self.reasoner.analyze(img, modifier, self._fallback_analysis(z_img))
            with t.stage("encode_text"):
                z_txt = self.siglip.encode_texts([analysis.target_visual_caption])[0]
            with t.stage("fusion"):
                q = l2norm(a * z_img + b * z_txt)
            cross_txt = z_txt
            if use_vlm_filters:
                vf = analysis.filters
                probe_cat = normalize_category(self.probe_source(z_img)["category"])
                if vf.category and probe_cat and vf.category != probe_cat:  # VLM/probe disagree: trust 98%-accurate probe
                    analysis.notes.append(f"category filter '{vf.category}' overridden by SigLIP probe '{probe_cat}'")
                    vf.category = probe_cat
                if vf.material and not pm["material"]:  # material is a hard filter only if the user asked for it
                    analysis.notes.append(f"dropped un-requested material filter '{vf.material}'")
                    vf.material = None
                for k in ("category", "color", "material"):
                    if getattr(vf, k) and k not in flt:
                        flt[k] = getattr(vf, k)
                if vf.max_price is not None:
                    flt["max_price"] = min(vf.max_price, flt.get("max_price", 1e9))
        elif mode == "combiner_mlp":
            if self.combiner is None:
                raise RuntimeError("combiner checkpoint not found – run run_pipeline.py first")
            with t.stage("encode_text"):
                z_mod = self.siglip.encode_texts([modifier])[0]
            with t.stage("fusion"):
                q = self.combiner.compose(z_img, z_mod)
        else:  # vector_arithmetic
            a, b, g = (1.0 if a is None else a), (1.0 if b is None else b), (s.fusion_gamma if g is None else g)
            with t.stage("attribute_probe"):
                src = self.probe_source(z_img)
            noun = src["category"].rstrip("s").replace("_", " ")
            src_cap = f"a {src['color']} {noun}"
            tgt_cap = f"a {pm['color'] or src['color']} {pm['material'] or ''} {noun}".replace("  ", " ") \
                if (pm["color"] or pm["material"]) else f"{src_cap}, {modifier}"
            with t.stage("encode_text"):
                z_tgt, z_src = self.siglip.encode_texts([tgt_cap, src_cap])
            with t.stage("fusion"):
                q = vector_arithmetic(z_img, z_tgt, z_src if (pm["color"] or pm["material"]) else None, a, b, g)
            cross_txt = z_tgt
            analysis = VLMAnalysis(category=src["category"], color=src["color"], material=src["material"],
                                   target_visual_caption=tgt_cap, source="siglip-probe",
                                   filters=HardFilters(color=pm["color"], material=pm["material"], max_price=pm["max_price"]))
        res = self.primary.search_vec(q, flt, top_k, cross_txt, t, s.cross_weight_composed)
        return dict(results=res, mode=mode, analysis=analysis.model_dump() if analysis else None, applied_filters=flt,
                    latency_ms={**t.ms, "total": t.total()},
                    _vectors=dict(image=z_img, text=z_txt if z_txt is not None else cross_txt, fused=q))

    # ------------------------------------------------------------------ live upsert
    def upsert(self, image: Image.Image, meta: dict, save: bool = True) -> dict:
        t = time.perf_counter()
        row = dict(meta)
        n = len(self.store.meta)
        row.setdefault("sku_id", f"NEW-{n:05d}")
        img_rel = f"images/{row['sku_id']}.png"
        (self.s.data_dir / "images").mkdir(parents=True, exist_ok=True)
        image.convert("RGB").resize((384, 384)).save(self.s.data_dir / img_rel)
        row["image_path"] = img_rel
        row["category"] = normalize_category(row.get("category")) or row.get("category", "")
        row["color"] = normalize_color(row.get("color")) or row.get("color", "")
        row["material"] = normalize_material(row.get("material")) or row.get("material", "")
        defaults = dict(title=f"{row['color'].title()} {row['material'].title()} {row['category']}", description="",
                        silhouette="", secondary_color="", style="", pattern="solid", price=0.0, margin=0.3, in_stock=True)
        for k, v in defaults.items():
            row.setdefault(k, v)
        row = {k: row[k] for k in dict.fromkeys([*self.store.meta.columns, *row])}
        z = self.siglip.encode_images([image])[0]
        pos = self.store.upsert(z, row)
        if save:
            self.store.save()
            self.store.meta.to_parquet(self.s.data_dir / "catalog_live.parquet", index=False)
        return dict(sku_id=row["sku_id"], index_position=pos, index_size=self.store.ntotal,
                    latency_ms=round((time.perf_counter() - t) * 1000, 1))
