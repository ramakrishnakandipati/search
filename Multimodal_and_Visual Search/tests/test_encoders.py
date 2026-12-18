import numpy as np
import pytest
import torch
from PIL import Image


def test_catalog_size_and_images(catalog, settings):
    assert len(catalog) >= 300 and catalog.sku_id.is_unique
    assert set(catalog.category) == {"sofas", "armchairs", "sneakers", "dresses", "backpacks", "table_lamps"}
    im = Image.open(settings.data_dir / catalog.image_path.iloc[0])
    assert im.size == (384, 384)


def test_queries_ground_truth(queries, catalog):
    assert len(queries) == 120
    assert {t: sum(q["type"] == t for q in queries) for t in ("image", "text", "composed")} == {"image": 40, "text": 40, "composed": 40}
    c = catalog.set_index("sku_id")
    for q in queries:
        if q["type"] == "composed":
            ref, tgt = c.loc[q["ref_sku"]], c.loc[q["relevant"][0]]
            assert (ref.category, ref.silhouette, ref.material) == (tgt.category, tgt.silhouette, tgt.material)
            assert tgt.color == q["target_color"] != ref.color


def test_siglip_embeddings_normalized(siglip, cat_emb, catalog):
    assert cat_emb.shape == (len(catalog), siglip.dim == cat_emb.shape[1] and cat_emb.shape[1])
    assert np.allclose(np.linalg.norm(cat_emb, axis=1), 1, atol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_siglip_on_cuda_with_amp(siglip):
    assert next(siglip.model.parameters()).device.type == "cuda"
    assert siglip.dtype in (torch.bfloat16, torch.float16)


def test_embedding_cache_written_and_reused(siglip, catalog, settings):
    paths = [settings.data_dir / p for p in catalog.image_path[:5]]
    a = siglip.encode_images(paths, cache_key="t5")
    assert list(settings.cache_dir.glob("emb_siglip_t5_*.npy"))
    b = siglip.encode_images(paths, cache_key="t5")
    assert np.array_equal(a, b)


def test_text_image_alignment(siglip, cat_emb, catalog):
    z = siglip.encode_texts(["a navy blue velvet three-seater sofa"])[0]
    top = catalog.iloc[np.argsort(-(cat_emb @ z))[:5]]
    assert top.category.isin(["sofas", "armchairs"]).all() and (top.color == "navy blue").mean() >= 0.8
    assert "sofas" in set(top.category[:3])
    s = siglip.sigmoid_scores(z, cat_emb)
    assert s.min() >= 0 and s.max() <= 1


def test_zero_shot_probe(siglip, cat_emb, catalog):
    ok = 0
    for i in range(0, len(catalog), 27):
        p = siglip.probe_attributes(cat_emb[i])
        ok += p["category"]["label"].replace(" ", "_") == catalog.category.iloc[i] and p["color"]["label"] == catalog.color.iloc[i]
    assert ok / len(range(0, len(catalog), 27)) >= 0.8


def test_openclip_optional():
    pytest.importorskip("open_clip")
    from src.models.openclip_encoder import OpenCLIPEncoder
    e = OpenCLIPEncoder()
    z = e.encode_texts(["a red sofa"])
    assert z.shape[1] == e.dim == 768 and abs(np.linalg.norm(z[0]) - 1) < 1e-3
