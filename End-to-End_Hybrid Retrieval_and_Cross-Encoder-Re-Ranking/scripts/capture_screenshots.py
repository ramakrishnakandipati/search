"""Start API + Streamlit, assert key endpoints, capture Playwright screenshots (6 tabs + 8 flows + Swagger) into outputs/screenshots/."""
import json, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import requests
from PIL import Image, ImageChops
from src.config import Paths

API_PORT, UI_PORT = 5071, 8561
API, UI = f"http://127.0.0.1:{API_PORT}", f"http://127.0.0.1:{UI_PORT}"
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail)); print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}", flush=True)


def wait(url, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code == 200: return True
        except Exception: pass
        time.sleep(1.5)
    return False


def snap(pg, path):
    pg.evaluate("() => { const m = document.querySelector('[data-testid=stMain]'); if (m) m.scrollTo(0, 0); window.scrollTo(0, 0); }")
    time.sleep(0.5); pg.screenshot(path=str(path))
    im = Image.open(path).convert("RGB")
    trim(path)


def trim(path, x0=330):
    """Crop trailing whitespace, measured on the main column only (the grey sidebar spans the full height)."""
    im = Image.open(path).convert("RGB"); main = im.crop((x0, 0, im.width, im.height))
    bbox = ImageChops.difference(main, Image.new("RGB", main.size, (255, 255, 255))).getbbox()
    if bbox: im.crop((0, 0, im.width, min(im.height, bbox[3] + 40))).save(path)


def test_api():
    j = requests.get(f"{API}/health", timeout=120).json(); check("GET /health", j["status"] == "ok", f"docs={j.get('documents')} gpu={j['gpu'].get('device')} llm={j['llm']['reachable']}")
    r = requests.post(f"{API}/api/v1/search", json={"query": "quiet wireless mac keyboard", "final_top_k": 3, "use_ltr_meta_ranker": True}, timeout=300); j = r.json()
    check("POST /search", r.status_code == 200 and j["results"] and "total_ms" in j["latency_ms"], f"top={j['results'][0]['sku']} {j['latency_ms']['total_ms']:.0f} ms")
    check("POST /search 400", requests.post(f"{API}/api/v1/search", json={}).status_code == 400)
    j = requests.post(f"{API}/api/v1/compare", json={"query": "wireless gaming mouse", "final_top_k": 5}).json(); check("POST /compare", len(j["strategies"]) == 4)
    check("GET /apidocs", requests.get(f"{API}/apidocs/").status_code == 200)


def main():
    from playwright.sync_api import sync_playwright
    shots = Paths().root / "screenshots"; shots.mkdir(exist_ok=True)
    env = {**os.environ, "PYTHONUTF8": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    logs = Paths().logs; procs = []
    try:
        procs.append(subprocess.Popen([sys.executable, "-c", f"from api.app import create_app; create_app().run(port={API_PORT}, threaded=True)"], cwd=ROOT, env=env, stdout=open(logs / "verify_flask.out", "w"), stderr=subprocess.STDOUT))
        procs.append(subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(UI_PORT), "--server.headless", "true", "--server.address", "127.0.0.1"], cwd=ROOT, env=env, stdout=open(logs / "verify_streamlit.out", "w"), stderr=subprocess.STDOUT))
        check("Flask up", wait(f"{API}/health")); check("Streamlit up", wait(f"{UI}/_stcore/health"))
        test_api()
        with sync_playwright() as p:
            b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1500, "height": 1000})
            pg.goto(f"{API}/apidocs/", wait_until="networkidle"); pg.locator(".opblock").first.wait_for(timeout=30000); pg.screenshot(path=str(shots / "swagger_apidocs.png"), full_page=True)
            pg.set_viewport_size({"width": 1500, "height": 5600})
            pg.goto(UI, wait_until="domcontentloaded"); pg.wait_for_selector("text=Hybrid Retrieval + Cross-Encoder Re-Ranking", timeout=120000); pg.wait_for_selector("[role=tab]", timeout=180000); time.sleep(4)
            names = ["tab1_live_search", "tab2_stage_diff", "tab3_evaluation", "tab4_qwen3_studio", "tab5_index_diagnostics", "tab6_end_to_end_flows"]
            for i, n in enumerate(names):
                pg.locator("[role=tab]").nth(i).click(); time.sleep(3 if i != 0 else 8)
                if i == 1: time.sleep(10)
                if i == 3:
                    pg.get_by_role("button", name="Run judge audit").click(); pg.wait_for_function("document.body.innerText.split('Mean grade').length - 1 >= 2", timeout=300000); pg.wait_for_selector("[data-testid=stStatusWidget]", state="detached", timeout=300000); time.sleep(2)
                if i == 5: pg.wait_for_selector("text=Overall system metrics", timeout=60000)
                snap(pg, shots / f"streamlit_{n}.png"); body = pg.inner_text("body")
                check(f"UI {n} renders", "Traceback" not in body and "DeltaGenerator" not in body and "StreamlitAPIException" not in body and "Error" not in body[:2000])
            pg.locator("[role=tab]").nth(5).click(); time.sleep(2)
            for fid in "ABCDEFGH":
                pg.locator("label", has_text=f"{fid} · ").first.click(); time.sleep(4); pg.wait_for_selector("text=Worked examples", timeout=60000)
                pg.wait_for_selector("text=Example 2", timeout=60000); time.sleep(1.5); snap(pg, shots / f"streamlit_flow_{fid}.png")
                body = pg.inner_text("body"); check(f"UI flow {fid} renders", "Traceback" not in body and "DeltaGenerator" not in body and "Example 2" in body and "Flow-level metrics" in body)
            b.close()
    except Exception as e:
        import traceback; traceback.print_exc(); check("screenshot run", False, repr(e))
    finally:
        for pr in procs: pr.terminate()
        for pr in procs:
            try: pr.wait(10)
            except Exception: pr.kill()
    (Paths().metrics / "verify_apps.json").write_text(json.dumps([{"check": n, "pass": c, "detail": d} for n, c, d in results], indent=2), encoding="utf-8")
    print(f"{sum(c for _, c, _ in results)}/{len(results)} checks passed"); sys.exit(0 if all(c for _, c, _ in results) else 1)


if __name__ == "__main__":
    main()
