import pytest
from PIL import Image

from src import flows as F


@pytest.fixture(scope="module")
def q_img(engine, settings):
    m = engine.store.meta
    r = m[(m.category == "sofas") & (m.color == "cream beige") & (m.pattern == "solid")].iloc[0]
    return r, Image.open(settings.data_dir / r.image_path).convert("RGB")


def test_every_flow_has_diagram_and_stages():
    assert set(F.FLOWS) == set("ABCDEFG")
    for f in F.FLOWS.values():
        assert "flowchart LR" in f["diagram"]["mermaid"] and f["diagram"]["dot"].startswith("digraph") and f["stages"]


@pytest.mark.parametrize("fid,n_stage", [("A", 4), ("B", 4), ("D", 5), ("E", 5), ("F", 5)])
def test_trace_stage_structure(engine, q_img, fid, n_stage):
    ref, img = q_img
    q = {"image": img, "text": "a navy blue velvet sofa", "modifier": "in navy blue under $900", "relevant": [ref.sku_id],
         "expected": {"category": "sofas"}, "target_color": "navy blue"}
    tr = F.trace(engine, fid, q)
    assert len(tr["stages"]) == n_stage and all(s["ms"] >= 0 for s in tr["stages"]) and tr["results"]
    assert tr["stages"][0]["info"]["l2_norm"] == pytest.approx(1.0, abs=1e-2)
    if fid == "D":  # VLM unreachable in tests -> genuine fallback path
        assert tr["analysis"]["source"] == "fallback"
        assert tr["stages"][1]["info"]["reasoner_source"] == "fallback"


def test_cold_start_flow(engine, settings):
    n_files = len(list((settings.data_dir / "images").iterdir()))
    n_idx = engine.store.ntotal
    r = F.run_coldstart(engine, n=4)
    assert r["overall"]["n_queries"] == 4 and r["overall"]["recall@10"] >= 0.5 and len(r["examples"]) == 2
    assert engine.store.ntotal == n_idx                                    # real index untouched
    assert len(list((settings.data_dir / "images").iterdir())) == n_files   # temp COLD- images cleaned


def test_markdown_render_roundtrip():
    rep = {"system": {"gpu": "x", "amp_dtype": "bf16", "faiss_backend": "f", "catalog_size": 1, "peak_vram_gb": 1, "vlm_status": {"reachable": False}, "total_runtime_s": 1},
           "overall": [], "flows": [{"id": "A", "name": "A", "description": "d", "diagram": F.FLOWS["A"]["diagram"], "n_queries": 1,
                                     "stage_metrics": [{"stage": "s", "p50_ms": 1, "p95_ms": 2, "metrics": {"a": 0.5}}], "examples": []}]}
    md = F.render_markdown(rep)
    assert "```mermaid" in md and "`a` = 0.500" in md
