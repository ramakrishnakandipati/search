"""Crop the Streamlit screenshots (outputs/screenshots) into slide-sized story images (presentation/assets/story)."""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SRC, OUT = ROOT / "outputs" / "screenshots", Path(__file__).resolve().parent / "assets" / "story"
OUT.mkdir(parents=True, exist_ok=True)


def crop(name: str, out: str, box: tuple[int, int, int, int]) -> None:
    Image.open(SRC / name).convert("RGB").crop(box).save(OUT / out, optimize=True)
    print("  ", out, Image.open(OUT / out).size)


crop("01_hybrid_search_sku.png", "s1_sku_search.png", (300, 280, 1600, 1060))
crop("01b_hybrid_search_semantic.png", "s2_semantic_search.png", (300, 280, 1600, 1060))
crop("03_token_inspector.png", "s4_token_inspector.png", (300, 220, 1600, 1210))
crop("04_ir_benchmark.png", "s5_benchmark.png", (300, 220, 1600, 1110))
crop("05_catalog_gpu.png", "s6_catalog_gpu.png", (300, 220, 1600, 1040))

# comparator: column headers + first card, then the rescued rows further down
cmp_ = Image.open(SRC / "02_retrieval_comparator.png").convert("RGB")
top, bottom = cmp_.crop((300, 440, 1600, 770)), cmp_.crop((300, 1760, 1600, 2300))
canvas = Image.new("RGB", (1300, top.height + bottom.height + 14), (241, 245, 249))
canvas.paste(top, (0, 0)); canvas.paste(bottom, (0, top.height + 14))
canvas.save(OUT / "s3_comparator.png", optimize=True); print("   s3_comparator.png", canvas.size)

# flows tab element crops (already element-sized)
f = Image.open(SRC / "06e_flow_live_ingestion.png").convert("RGB")
f.crop((0, 810, f.width, f.height)).save(OUT / "s6_flow_e_examples.png", optimize=True)
c = Image.open(SRC / "06c_flow_hybrid_search.png").convert("RGB")
c.crop((0, 0, c.width, min(c.height, 1560))).save(OUT / "s7_flow_c.png", optimize=True)
Image.open(SRC / "06_overall_metrics.png").convert("RGB").save(OUT / "s7_overall.png", optimize=True)
Image.open(SRC / "00_swagger_overview.png").convert("RGB").save(OUT / "swagger.png", optimize=True)
for n in ("06_end_to_end_flow_full.png",):
    im = Image.open(SRC / n).convert("RGB"); print("   full", im.size)
