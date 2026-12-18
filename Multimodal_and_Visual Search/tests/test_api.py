import base64
import io
import json

import pytest
from PIL import Image


@pytest.fixture(scope="module")
def client(engine):
    from api.app import create_app
    app = create_app(engine)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(scope="module")
def img_bytes(engine, settings):
    m = engine.store.meta
    r = m[(m.category == "sofas") & (m.color == "cream beige") & (m.pattern == "solid")].iloc[0]
    return (settings.data_dir / r.image_path).read_bytes()


def test_health(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok" and "cuda_available" in j and j["faiss"]["index_count"] > 0
    assert j["local_vlm"]["reachable"] is False and "siglip" in j["encoders"]


def test_swagger_ui(client):
    assert client.get("/apidocs/").status_code == 200
    spec = client.get("/apispec_1.json").get_json()
    assert "/api/v1/search/composed" in spec["paths"]


def test_search_image_multipart_and_base64(client, img_bytes):
    r = client.post("/api/v1/search/image", data={"image": (io.BytesIO(img_bytes), "q.png"), "category": "sofas",
                                                   "top_k": "5", "in_stock_only": "true"}, content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200 and len(j["results"]) == 5 and all(x["category"] == "sofas" and x["in_stock"] for x in j["results"])
    assert "encode_image" in j["latency_ms"] and "_vectors" not in j
    r = client.post("/api/v1/search/image", json={"image_base64": base64.b64encode(img_bytes).decode(), "top_k": 3,
                                                   "filters": {"max_price": 1000}})
    assert r.status_code == 200 and all(x["price"] <= 1000 for x in r.get_json()["results"])


def test_search_text(client):
    r = client.post("/api/v1/search/text", json={"query": "an emerald green cotton a-line midi dress", "top_k": 5})
    j = r.get_json()
    assert r.status_code == 200 and j["results"][0]["category"] == "dresses"
    assert client.post("/api/v1/search/text", json={}).status_code == 422


@pytest.mark.parametrize("mode", ["vlm_guided", "combiner_mlp", "vector_arithmetic"])
def test_search_composed(client, img_bytes, mode):
    r = client.post("/api/v1/search/composed", data={"image": (io.BytesIO(img_bytes), "q.png"), "modifier_text": "in navy blue",
                                                      "fusion_mode": mode}, content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200 and j["mode"] == mode and j["results"] and "total" in j["latency_ms"]
    assert "applied_filters" in j and (mode == "combiner_mlp" or j["analysis"]["target_visual_caption"])


def test_composed_validation(client, img_bytes):
    assert client.post("/api/v1/search/composed", json={"modifier_text": "x"}).status_code == 400          # no image
    assert client.post("/api/v1/search/composed", json={"image_base64": "!!!", "modifier_text": "x"}).status_code == 400
    r = client.post("/api/v1/search/composed", data={"image": (io.BytesIO(img_bytes), "q.png"), "modifier_text": "x",
                                                      "fusion_mode": "bogus"}, content_type="multipart/form-data")
    assert r.status_code == 422


def test_upsert_then_search(client):
    buf = io.BytesIO(); Image.new("RGB", (384, 384), (10, 200, 120)).save(buf, "PNG")
    md = {"category": "backpacks", "color": "emerald green", "material": "nylon", "price": 59.0, "title": "API Pack"}
    r = client.post("/api/v1/index/upsert", data={"image": (io.BytesIO(buf.getvalue()), "n.png"), "metadata": json.dumps(md)},
                    content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200 and j["sku_id"].startswith("NEW-")
    r = client.post("/api/v1/search/image", data={"image": (io.BytesIO(buf.getvalue()), "n.png"), "top_k": "1"},
                    content_type="multipart/form-data")
    assert r.get_json()["results"][0]["sku_id"] == j["sku_id"]
    assert client.post("/api/v1/index/upsert", json={"image_base64": "AAAA"}).status_code in (400, 422)


def test_metrics(client, settings):
    assert client.get("/api/v1/metrics").status_code == 404
    (settings.metrics_dir / "evaluation_summary.json").write_text(json.dumps({"encoders": {}, "fusion": {}}))
    (settings.plots_dir / "x.png").write_bytes(b"png")
    j = client.get("/api/v1/metrics").get_json()
    assert j["plots"][0]["name"] == "x.png" and "summary" in j


def test_flows_endpoint(client, settings):
    assert client.get("/api/v1/flows").status_code == 404
    (settings.metrics_dir / "flows_report.json").write_text(json.dumps({"flows": [], "overall": [], "system": {}}))
    assert client.get("/api/v1/flows").get_json()["overall"] == []
