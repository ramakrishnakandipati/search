import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest
from PIL import Image

from src.index.vector_store import VectorStore, normalize_category, normalize_color
from src.models.fusion import slerp, vector_arithmetic
from src.models.qwen_vl_reasoner import QwenVLReasoner, parse_modifier


# ---------------------------------------------------------------- fusion math
def test_vector_arithmetic_unit_norm_and_direction():
    rng = np.random.default_rng(0)
    a, b, c = (v / np.linalg.norm(v) for v in rng.normal(size=(3, 64)))
    q = vector_arithmetic(a, b, c, 1, 1, 0.5)
    assert abs(np.linalg.norm(q) - 1) < 1e-5
    assert q @ b > a @ b          # moved toward target text
    assert q @ c < a @ c          # moved away from source text


def test_slerp_endpoints():
    rng = np.random.default_rng(1)
    a, b = (v / np.linalg.norm(v) for v in rng.normal(size=(2, 32)))
    assert np.allclose(slerp(a, b, 0), a, atol=1e-4) and np.allclose(slerp(a, b, 1), b, atol=1e-4)
    assert abs(np.linalg.norm(slerp(a, b, 0.5)) - 1) < 1e-5


def test_parse_modifier():
    assert parse_modifier("same sneakers in white leather under $130") == dict(color="white", material="leather", max_price=130.0)
    assert parse_modifier("make it navy")["color"] == "navy blue"
    assert parse_modifier("hello")["max_price"] is None


def test_normalizers():
    assert normalize_category("Sofa") == "sofas" and normalize_category("table lamp") == "table_lamps"
    assert normalize_category("shoes") is None
    assert normalize_color("beige") == "cream beige" and normalize_color("Navy") == "navy blue"


# ---------------------------------------------------------------- FAISS store
def test_store_filters_and_exact_match(engine, cat_emb, catalog):
    st = engine.store
    idx, sc = st.search(cat_emb[10], 5)
    assert idx[0] == 10 and sc[0] > 0.99
    idx, _ = st.search(cat_emb[10], 20, {"category": "sofas", "max_price": 800, "in_stock_only": True})
    m = st.meta.iloc[idx]
    assert len(m) > 0 and (m.category == "sofas").all() and (m.price <= 800).all() and m.in_stock.all()
    idx, _ = st.search(cat_emb[10], 10, {"color": "navy blue", "category": "sneakers"})
    assert ((st.meta.iloc[idx].color == "navy blue") & (st.meta.iloc[idx].category == "sneakers")).all()


def test_store_persistence_roundtrip(engine, settings):
    engine.store.save(settings.indices_dir)
    assert (settings.indices_dir / "siglip_catalog.faiss").exists() and (settings.indices_dir / "id_map.json").exists()
    st2 = VectorStore.load("siglip", settings.indices_dir)
    assert st2.ntotal == engine.store.ntotal and len(st2.meta) == len(engine.store.meta)


# ---------------------------------------------------------------- reasoner
class _Mock(BaseHTTPRequestHandler):
    body = {"category": "sofas", "silhouette": "three-seater", "material": "fabric", "color": "cream beige",
            "style": "modern", "target_visual_caption": "a navy blue fabric three-seater sofa",
            "filters": {"category": "sofas", "color": "navy", "material": None, "max_price": None}}

    def log_message(self, *a): pass

    def _send(self, obj):
        b = json.dumps(obj).encode(); self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self): self._send({"data": [{"id": "qwen3-vl-30b-a3b-instruct"}]})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self._send({"choices": [{"message": {"content": "```json\n" + json.dumps(self.body) + "\n```"}}]})


@pytest.fixture()
def mock_vlm():
    srv = HTTPServer(("127.0.0.1", 0), _Mock)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_reasoner_parses_mock_vlm(mock_vlm):
    r = QwenVLReasoner(mock_vlm, "qwen3-vl-30b-a3b-instruct")
    a = r.analyze(Image.new("RGB", (64, 64), "white"), "in navy blue")
    assert a.source == "qwen-vl" and a.filters.color == "navy blue" and "navy" in a.target_visual_caption


def test_reasoner_fallback_when_unreachable():
    r = QwenVLReasoner("http://127.0.0.1:9", "qwen3-vl-30b-a3b-instruct")
    r.s.vlm_probe_ports = []
    a = r.analyze(Image.new("RGB", (64, 64)), "in navy blue")
    assert a.source == "fallback" and a.error


def test_reasoner_rejects_garbage():
    with pytest.raises(Exception):
        QwenVLReasoner.parse("sorry I cannot")


# ---------------------------------------------------------------- engine composed modes
def _ref(engine, settings, color="cream beige", cat="sofas"):
    m = engine.store.meta
    r = m[(m.category == cat) & (m.color == color) & (m.pattern == "solid")].iloc[0]
    return r, Image.open(settings.data_dir / r.image_path)


@pytest.mark.parametrize("mode", ["vlm_guided", "combiner_mlp", "vector_arithmetic"])
def test_composed_modes_shift_color(engine, settings, mode):
    ref, img = _ref(engine, settings)
    res = engine.search_composed(img, "in navy blue", mode, top_k=10)
    n = len(res["results"])
    assert (n == 10 or mode == "vlm_guided") and n > 0 and res["latency_ms"]["total"] > 0  # hard filters can shrink the pool
    navy = sum(x["color"] == "navy blue" for x in res["results"][:5])
    assert navy >= min(3, n), f"{mode}: only {navy}/{min(5, n)} navy in top-5"
    assert res["results"][0]["category"] == "sofas"


def test_vlm_guided_fallback_status_logged(engine, settings):
    _, img = _ref(engine, settings)
    res = engine.search_composed(img, "in navy blue under $900", "vlm_guided")
    assert res["analysis"]["source"] == "fallback"                 # VLM unreachable in tests
    assert res["applied_filters"]["max_price"] == 900 and res["applied_filters"]["color"] == "navy blue"
    assert all(x["price"] <= 900 for x in res["results"])


def test_price_rule_applies_to_every_mode(engine, settings):
    _, img = _ref(engine, settings)
    for mode in ("combiner_mlp", "vector_arithmetic"):
        r = engine.search_composed(img, "in navy blue under $700", mode)
        assert all(x["price"] <= 700 for x in r["results"])


def test_invalid_mode(engine, settings):
    _, img = _ref(engine, settings)
    with pytest.raises(ValueError):
        engine.search_composed(img, "in navy blue", "magic")


def test_image_and_text_search(engine, settings, queries):
    q = next(x for x in queries if x["type"] == "image")
    r = engine.search_image(Image.open(settings.data_dir / q["image_path"]), top_k=10)
    assert q["relevant"][0] in [x["sku_id"] for x in r["results"]]
    r = engine.search_text("a black leather high-top sneaker", {"in_stock_only": True})
    assert r["results"][0]["category"] == "sneakers" and all(x["in_stock"] for x in r["results"])


def test_live_upsert_then_retrieve(engine, settings):
    img = Image.new("RGB", (384, 384), (200, 30, 200))
    n0 = engine.store.ntotal
    out = engine.upsert(img, dict(category="sofas", color="burgundy", material="velvet", price=123.0, title="Cold start sofa"))
    assert engine.store.ntotal == n0 + 1 and out["sku_id"].startswith("NEW-")
    r = engine.search_image(img, top_k=3)
    assert r["results"][0]["sku_id"] == out["sku_id"]
