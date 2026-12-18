"""Test fixtures: isolated OUTPUT_DIR (never touches real outputs/), small 324-SKU catalog, shared engine."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_TMP = tempfile.mkdtemp(prefix="mvs_test_")
os.environ["OUTPUT_DIR"] = _TMP
os.environ["N_SKUS_PER_CATEGORY"] = "54"
os.environ["LOCAL_VLM_BASE_URL"] = "http://127.0.0.1:9"   # unreachable -> deterministic fallback path
os.environ["VLM_PROBE_PORTS"] = "[]"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from config.settings import get_settings  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    s = get_settings()
    assert str(s.output_dir) == _TMP
    return s


@pytest.fixture(scope="session")
def catalog(settings):
    from src.data.synthetic_catalog import generate
    return generate(force=True)


@pytest.fixture(scope="session")
def queries(catalog, settings):
    import json
    return json.loads((settings.data_dir / "queries.json").read_text())


@pytest.fixture(scope="session")
def siglip():
    from src.models.siglip_encoder import SigLIPEncoder
    return SigLIPEncoder()


@pytest.fixture(scope="session")
def cat_emb(siglip, catalog, settings):
    return siglip.encode_images([settings.data_dir / p for p in catalog.image_path], cache_key="catalog")


@pytest.fixture(scope="session")
def engine(siglip, catalog, cat_emb, settings):
    from src.data.dataset import build_triplet_specs
    from src.data.synthetic_catalog import split_groups
    from src.engine import SearchEngine
    from src.index.vector_store import VectorStore
    from src.models.combiner_net import train_combiner
    store = VectorStore("siglip", cat_emb.shape[1]); store.build(cat_emb, catalog)
    held, _ = split_groups(catalog, settings.seed)
    pool = np.array([i for i, r in enumerate(catalog.itertuples()) if (r.category, r.silhouette, r.material) not in held])
    remap = {int(g): j for j, g in enumerate(pool)}
    specs = build_triplet_specs(catalog, settings.seed, n_templates=1)
    mods = sorted({m for _, m, _ in specs}); Tm = dict(zip(mods, siglip.encode_texts(mods)))
    net, _ = train_combiner(torch.tensor(np.stack([cat_emb[r] for r, _, _ in specs])),
                            torch.tensor(np.stack([Tm[m] for _, m, _ in specs])),
                            torch.tensor([remap[t] for _, _, t in specs]), torch.tensor(cat_emb[pool]), epochs=15)
    return SearchEngine(siglip, store, combiner=net)
