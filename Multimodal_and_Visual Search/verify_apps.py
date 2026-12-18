"""Launch Flask API + Streamlit UI, hit every endpoint, capture Playwright screenshots, shut down cleanly.
The live index is backed up before the upsert test and restored afterwards (real catalog stays untouched)."""
from __future__ import annotations
import base64
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests
from PIL import Image

from config.settings import get_settings

S = get_settings()
PY = sys.executable
ROOT = Path(__file__).resolve().parent
procs: list[subprocess.Popen] = []
results: list[tuple[str, bool, str]] = []


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def spawn(cmd, env, log):
    f = open(S.logs_dir / log, "w", encoding="utf-8")
    p = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT)
    procs.append(p); return p


def kill_all():
    for p in procs:
        if p.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
            else:
                p.terminate()
    for p in procs:
        try: p.wait(10)
        except Exception: pass


def wait_http(url, timeout=240):
    t = time.time()
    while time.time() - t < timeout:
        try:
            if requests.get(url, timeout=3).status_code < 500: return True
        except Exception: pass
        time.sleep(1.5)
    return False


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def png_bytes(path):
    return Path(path).read_bytes()


def api_tests(base):
    import pandas as pd
    df = pd.read_parquet(S.data_dir / "catalog.parquet")
    ref = df[(df.category == "sofas") & (df.color == "cream beige") & (df.pattern == "solid")].iloc[0]
    img = png_bytes(S.data_dir / ref.image_path)
    r = requests.get(f"{base}/health", timeout=30); j = r.json()
    check("GET /health", r.ok and "cuda_available" in j, f"cuda={j.get('cuda_available')} gpu={(j.get('gpu') or {}).get('name')} vlm={j['local_vlm']['reachable']}")
    r = requests.post(f"{base}/api/v1/search/image", files={"image": ("q.png", img)}, data={"top_k": 5, "category": "sofas"}, timeout=300)
    check("POST /search/image (multipart)", r.ok and len(r.json()["results"]) == 5, f"top1={r.json()['results'][0]['sku_id']} {r.json()['latency_ms']['total']}ms" if r.ok else r.text[:200])
    r = requests.post(f"{base}/api/v1/search/image", json={"image_base64": base64.b64encode(img).decode(), "top_k": 3, "max_price": 1000}, timeout=60)
    check("POST /search/image (base64)", r.ok and all(x["price"] <= 1000 for x in r.json()["results"]))
    r = requests.post(f"{base}/api/v1/search/text", json={"query": "a burgundy leather low-top sneaker", "top_k": 5}, timeout=60)
    check("POST /search/text", r.ok and r.json()["results"][0]["category"] == "sneakers")
    for mode in ("vlm_guided", "combiner_mlp", "vector_arithmetic"):
        r = requests.post(f"{base}/api/v1/search/composed", files={"image": ("q.png", img)},
                          data={"modifier_text": "in navy blue", "fusion_mode": mode, "top_k": 5}, timeout=300)
        j = r.json() if r.ok else {}
        top = j.get("results", [{}])[0]
        check(f"POST /search/composed [{mode}]", r.ok and top.get("category") == "sofas",
              f"top1={top.get('title')} src={(j.get('analysis') or {}).get('source')} {j.get('latency_ms', {}).get('total')}ms")
    # upsert (index restored afterwards)
    new = io.BytesIO(); Image.new("RGB", (384, 384), (30, 160, 90)).save(new, "PNG")
    r = requests.post(f"{base}/api/v1/index/upsert", files={"image": ("n.png", new.getvalue())},
                      data={"metadata": json.dumps(dict(category="backpacks", color="emerald green", material="nylon", price=55, title="Verify Pack"))}, timeout=120)
    sku = r.json().get("sku_id") if r.ok else None
    check("POST /index/upsert", r.ok and sku, f"{sku} size={r.json().get('index_size') if r.ok else ''}")
    r = requests.post(f"{base}/api/v1/search/image", files={"image": ("n.png", new.getvalue())}, data={"top_k": 1}, timeout=60)
    check("upserted SKU retrievable top-1", r.ok and r.json()["results"][0]["sku_id"] == sku)
    r = requests.get(f"{base}/api/v1/metrics", timeout=30)
    check("GET /api/v1/metrics", r.ok and "summary" in r.json() and r.json()["plots"], f"{len(r.json().get('plots', []))} plots" if r.ok else r.text[:100])
    r = requests.get(f"{base}/api/v1/flows", timeout=30)
    check("GET /api/v1/flows", r.ok and len(r.json()["overall"]) >= 6, f"{len(r.json().get('overall', []))} flows" if r.ok else r.text[:100])
    check("validation error -> 400", requests.post(f"{base}/api/v1/search/composed", json={"modifier_text": "x"}, timeout=30).status_code == 400)


def screenshots(api_base, st_url):
    exc_total = []
    from playwright.sync_api import sync_playwright
    S.screenshots_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception:
            subprocess.run([PY, "-m", "playwright", "install", "chromium"], check=True)
            b = pw.chromium.launch()
        pg = b.new_page(viewport={"width": 1500, "height": 2300})

        def shot(name):
            pg.screenshot(path=str(S.screenshots_dir / name), full_page=True)
            exc_total.append((name, len(pg.query_selector_all("[data-testid='stException']"))))
        pg.goto(f"{api_base}/apidocs/"); pg.wait_for_selector(".swagger-ui .opblock", timeout=30000)
        for sel in pg.query_selector_all(".opblock-summary-control")[:0]: pass
        shot("swagger_ui.png")
        check("screenshot swagger_ui.png", True)

        pg.goto(st_url); pg.wait_for_selector("text=Image + text modifier", timeout=180000)
        pg.get_by_role("button", name="Beige sofa → navy blue").click()
        pg.wait_for_selector("text=Applied hard filters", timeout=240000)
        pg.wait_for_selector("text=Top-", timeout=60000); time.sleep(3)
        shot("streamlit_composed_search.png")
        check("screenshot streamlit_composed_search.png", True)

        import re
        tabs = pg.get_by_role("tab")
        tabs.nth(2).click(); pg.wait_for_selector("text=projection of", timeout=120000); time.sleep(3)
        shot("streamlit_latent_space.png")

        # --- story scenes: price rule, another fusion mode, text search
        tabs.nth(0).click(); time.sleep(1)
        pg.get_by_role("button", name="Burgundy sneaker → white leather < $130").click()
        pg.wait_for_selector("text=/vlm_guided · “in white leather under \\$130”/", timeout=240000); time.sleep(2)
        shot("streamlit_composed_sneaker.png")
        check("screenshot streamlit_composed_sneaker.png", True)
        pg.get_by_role("combobox", name=re.compile("Composed fusion mode")).click(); time.sleep(1)
        pg.get_by_role("option", name="combiner_mlp").click(); time.sleep(1)
        pg.get_by_role("button", name="Beige sofa → navy blue").click()
        pg.wait_for_selector("text=/combiner_mlp · “in navy blue”/", timeout=120000); time.sleep(2)
        shot("streamlit_composed_combiner.png")
        check("screenshot streamlit_composed_combiner.png", True)

        tabs.nth(1).click(); time.sleep(1)
        pg.get_by_text("Text → Image", exact=True).click(); time.sleep(1)
        try:
            pg.get_by_role("button", name="Search", exact=True).last.click(timeout=8000)
        except Exception:
            pg.screenshot(path=str(S.logs_dir / "debug_tab2.png")); raise
        pg.wait_for_selector("text=x-modal", timeout=120000); time.sleep(2)
        shot("streamlit_visual_search.png")
        check("screenshot streamlit_visual_search.png", True)

        tabs.nth(3).click(); pg.wait_for_selector("text=SigLIP vs OpenCLIP", timeout=60000); time.sleep(3)
        shot("streamlit_benchmarks.png")
        check("screenshot streamlit_benchmarks.png", True)

        # cold-start onboarding: render a procedural SKU, index it live, retrieve it
        tabs.nth(4).click(); pg.wait_for_selector("text=Cold-start SKU onboarding", timeout=60000); time.sleep(2)
        shot("streamlit_onboarding.png")
        pg.get_by_role("button", name="Generate procedural preview").click(); time.sleep(3)
        pg.get_by_role("button", name="Index to GPU vector store").click()
        pg.wait_for_selector("text=/Indexed/", timeout=120000)
        pg.get_by_role("button", name="Image search with the new image").click()
        pg.wait_for_selector("text=/new SKU retrieved/", timeout=120000); time.sleep(2)
        shot("streamlit_onboarding_indexed.png")
        check("screenshot streamlit_onboarding_indexed.png (indexed + retrieved)", True)

        pg.set_viewport_size({"width": 1500, "height": 4600})   # Streamlit scrolls an inner container: use a tall viewport
        tabs.nth(5).click(); pg.wait_for_selector("text=Overall scorecard", timeout=120000); time.sleep(4)
        shot("streamlit_flows_overall.png")
        check("screenshot streamlit_flows_overall.png", True)
        import re
        for fid in "ABCDEFG":
            pg.get_by_role("tab", name=re.compile(rf"^{fid} ·")).click(); time.sleep(2.5)
            shot(f"streamlit_flow_{fid}.png")
        check("screenshots streamlit_flow_A..G.png", all((S.screenshots_dir / f"streamlit_flow_{x}.png").exists() for x in "ABCDEFG"))
        bad = [(n, c) for n, c in exc_total if c and not n.startswith("swagger")]
        check("no Streamlit exception blocks on any captured screen", not bad, f"{len(exc_total)} screens checked; offenders: {bad}")
        b.close()


def main():
    backup = S.output_dir / "_verify_backup"
    if backup.exists(): shutil.rmtree(backup)
    shutil.copytree(S.indices_dir, backup)
    live_pq = S.data_dir / "catalog_live.parquet"
    pre_imgs = {p.name for p in S.images_dir.iterdir()}
    api_port, st_port = free_port(), free_port()
    api_base, st_url = f"http://127.0.0.1:{api_port}", f"http://127.0.0.1:{st_port}"
    try:
        spawn([PY, "api/app.py"], {"API_PORT": str(api_port)}, "verify_flask.log")
        check("Flask up", wait_http(f"{api_base}/health", 120), api_base)
        spawn([PY, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.headless", "true", "--server.port", str(st_port),
               "--browser.gatherUsageStats", "false"], {"API_PORT": str(api_port)}, "verify_streamlit.log")
        check("Streamlit up", wait_http(f"{st_url}/_stcore/health", 120), st_url)
        api_tests(api_base)
        screenshots(api_base, st_url)
    finally:
        kill_all()
        for p in S.indices_dir.glob("*"): p.unlink()
        for p in backup.iterdir(): shutil.copy(p, S.indices_dir / p.name)
        shutil.rmtree(backup)
        live_pq.unlink(missing_ok=True)
        for p in S.images_dir.iterdir():
            if p.name not in pre_imgs: p.unlink()
    bad = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(bad)}/{len(results)} checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
