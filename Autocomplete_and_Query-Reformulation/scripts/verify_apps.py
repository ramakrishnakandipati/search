"""Start Flask + Streamlit, assert every endpoint, capture Playwright screenshots, terminate cleanly."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import requests

from src.config import out_path

API_PORT, UI_PORT = 5055, 8599
API, UI = f"http://127.0.0.1:{API_PORT}", f"http://127.0.0.1:{UI_PORT}"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")


def wait(url, timeout=180):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(1.5)
    return False


def test_api():
    r = requests.get(f"{API}/health"); j = r.json()
    check("GET /health", r.status_code == 200 and j["status"] == "ok", f"gpu={j['gpu'].get('device')} llm_online={j['local_llm']['online']}")
    check("X-Latency-Ms header", "X-Latency-Ms" in r.headers and "X-Request-ID" in r.headers)
    r = requests.get(f"{API}/api/v1/autocomplete", params={"q": "wirles headp", "k": 5, "fuzzy": "true"}); j = r.json()
    check("GET /autocomplete fuzzy", r.status_code == 200 and j["suggestions"] and j["suggestions"][0]["fuzzy"], j["suggestions"][0]["suggestion"] if j["suggestions"] else "")
    r = requests.get(f"{API}/api/v1/autocomplete", params={"q": "wirles headp", "fuzzy": "false"})
    check("autocomplete fuzzy=false returns none", r.json()["suggestions"] == [])
    check("autocomplete validation 400", requests.get(f"{API}/api/v1/autocomplete", params={"q": "a", "k": 0}).status_code == 400)
    q = "mens size 11.5 waterproof neon yellow goretex trail running shoes under $40"
    r = requests.post(f"{API}/api/v1/search", json={"query": q}); j = r.json()
    check("POST /search rescue", r.status_code == 200 and j["zero_result_triggered"] and j["results"], f"{j['winning_stage']} -> {j['rewritten_query']}")
    check("POST /search schema", {"original_query", "zero_result_triggered", "winning_stage", "rewritten_query", "confidence", "semantic_similarity", "results", "trace"} <= set(j))
    check("POST /search validation 400", requests.post(f"{API}/api/v1/search", json={}).status_code == 400)
    for mode in ("cascade", "t5", "faiss", "llm", "trie"):
        r = requests.post(f"{API}/api/v1/reformulate", json={"query": "noice canceling head phones", "mode": mode, "force_llm": True})
        check(f"POST /reformulate mode={mode}", r.status_code == 200 and r.json()["trace"], r.json()["rewritten_query"] or "no rewrite")
    r = requests.get(f"{API}/api/v1/metrics"); j = r.json()
    check("GET /metrics", r.status_code == 200 and j["offline_evaluation"] and j["live"]["counters"]["total"] > 0)
    check("GET /apidocs", requests.get(f"{API}/apidocs/").status_code == 200)
    check("GET /apispec_1.json", "/api/v1/reformulate" in requests.get(f"{API}/apispec_1.json").json()["paths"])


def snap(pg, path):
    """Full-content screenshot: tall viewport (Streamlit scrolls an inner container), scrolled to top, trailing whitespace trimmed."""
    pg.evaluate("() => { const m = document.querySelector('[data-testid=stMain]'); if (m) m.scrollTo(0, 0); window.scrollTo(0, 0); }")
    time.sleep(0.5)
    pg.screenshot(path=str(path))
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    if bbox:
        im.crop((0, 0, im.width, min(im.height, bbox[3] + 40))).save(path)


def screenshots():
    from playwright.sync_api import sync_playwright
    shots = out_path("screenshots")
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(viewport={"width": 1500, "height": 1000})
        pg.goto(f"{API}/apidocs/", wait_until="networkidle"); pg.locator(".opblock").first.wait_for(timeout=30000)
        pg.screenshot(path=str(shots / "swagger_apidocs.png"), full_page=True)
        pg.set_viewport_size({"width": 1500, "height": 3000})
        pg.goto(UI, wait_until="domcontentloaded")
        pg.wait_for_selector("text=Autocomplete & Query Reformulation Workbench", timeout=120000)
        pg.wait_for_selector("[role=tab]", timeout=120000)
        time.sleep(2)
        names = ["tab1_typeahead", "tab2_cascade_xray", "tab3_trie_explorer", "tab4_evaluation", "tab5_batch_analyzer", "tab6_end_to_end_flows"]
        for i, n in enumerate(names):
            pg.locator("[role=tab]").nth(i).click(); time.sleep(1.5)
            if i == 0:
                pg.get_by_label("Type a query (suggestions update as you type)").fill("wirles headp"); pg.keyboard.press("Enter"); time.sleep(2)
                pg.get_by_role("button", name="Search", exact=True).last.click(); time.sleep(4)
            if i == 1:
                pg.get_by_role("button", name="Run all tiers").click(); time.sleep(6)
            if i == 4:
                pg.get_by_role("button", name="Reformulate batch").click(); pg.wait_for_selector("text=Rescue rate", timeout=180000); time.sleep(2)
            snap(pg, shots / f"streamlit_{n}.png")
            body = pg.inner_text("body")
            check(f"UI {n} renders", "Traceback" not in body and "StreamlitAPIException" not in body)
            if i == 0:
                check("UI rescue banner", "instead of" in body)
            if i == 1:
                check("UI X-Ray shows 3 tiers", all(s in body for s in ("T5-small", "FAISS", "Qwen3-VL")))
            if i == 4:
                check("UI batch rescue rate", "Rescue rate" in body)
        # tab 6: one screenshot per flow (A-H), each with stage-level metrics and worked examples
        pg.locator("[role=tab]").nth(5).click(); time.sleep(2)
        for fid in "ABCDEFGH":
            pg.locator("label", has_text=f"{fid} · ").first.click(); time.sleep(3.5)
            pg.wait_for_selector("text=Worked examples", timeout=60000)
            snap(pg, shots / f"streamlit_flow_{fid}.png")
            body = pg.inner_text("body")
            check(f"UI flow {fid} renders with examples", "Traceback" not in body and "Example 2" in body and "Flow-level metrics" in body)
        b.close()


def main():
    env = {**os.environ, "API_PORT": str(API_PORT), "PYTHONUTF8": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    logs = out_path("logs")
    procs = []
    try:
        procs.append(subprocess.Popen([sys.executable, "-m", "src.api.app"], cwd=ROOT, env=env, stdout=open(logs / "verify_flask.out", "w"), stderr=subprocess.STDOUT))
        procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(UI_PORT), "--server.headless", "true",
                                       "--server.address", "127.0.0.1"], cwd=ROOT, env=env, stdout=open(logs / "verify_streamlit.out", "w"), stderr=subprocess.STDOUT))
        check("Flask up", wait(f"{API}/health"))
        check("Streamlit up", wait(f"{UI}/_stcore/health"))
        test_api()
        screenshots()
    except Exception as e:
        import traceback; traceback.print_exc()
        check("verification run", False, repr(e))
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            try:
                p.wait(10)
            except Exception:
                p.kill()
    ok = all(c for _, c, _ in results)
    out_path("metrics", "verify_apps.json").write_text(json.dumps([{"check": n, "pass": c, "detail": d} for n, c, d in results], indent=2), encoding="utf-8")
    print(f"\n{sum(c for _, c, _ in results)}/{len(results)} checks passed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
