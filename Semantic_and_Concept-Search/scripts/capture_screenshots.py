"""Start the Flask API + Streamlit UI, capture every tab with Playwright into outputs/screenshots/.

Usage: python scripts/capture_screenshots.py   (needs: pip install playwright && playwright install chromium)
"""
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from config.settings import get_settings  # noqa: E402

S = get_settings()
OUT = S.outputs / "screenshots"
UI_PORT = 8599


def wait_http(url: str, timeout: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code < 500:
                return
        except Exception:
            time.sleep(1.5)
    raise TimeoutError(url)


def settle(page, ms: int = 2500) -> None:
    page.wait_for_timeout(ms)
    for _ in range(120):  # wait until Streamlit finishes running
        if page.locator('[data-testid="stStatusWidget"]').count() == 0:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(1200)


def shot(page, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Streamlit scrolls inside its main container, so grow the viewport to the content height.
    h = page.evaluate("""() => { const m = document.querySelector('[data-testid="stMain"]'); return m ? m.scrollHeight : document.body.scrollHeight; }""")
    page.set_viewport_size({"width": 1500, "height": int(min(max(h + 40, 1000), 14000))})
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / name))
    page.set_viewport_size({"width": 1500, "height": 1000})
    print("saved", OUT / name)


def main() -> None:
    from playwright.sync_api import sync_playwright
    procs = [subprocess.Popen([sys.executable, "-m", "api.app"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
             subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(UI_PORT),
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    try:
        wait_http(f"http://127.0.0.1:{S.flask_port}/api/v1/health")
        requests.post(f"http://127.0.0.1:{S.flask_port}/api/v1/search", json={"query": "warmup"}, timeout=120)
        wait_http(f"http://127.0.0.1:{UI_PORT}")
        with sync_playwright() as pw:
            br = pw.chromium.launch()
            page = br.new_page(viewport={"width": 1500, "height": 1000})
            page.goto(f"http://127.0.0.1:{UI_PORT}")
            page.wait_for_selector('[data-testid="stTabs"]', timeout=120000)
            settle(page, 6000)
            tab = lambda pat: page.get_by_role("tab", name=re.compile(pat))  # noqa: E731

            tab("End-to-End Flow").click(); settle(page, 4000)
            for _ in range(8):  # expand every collapsed section (re-query: the DOM re-renders)
                closed = page.locator("details:not([open]) > summary")
                if closed.count() == 0:
                    break
                closed.first.click(timeout=5000)
                page.wait_for_timeout(500)
            settle(page, 4000)
            shot(page, "00_end_to_end_flow.png")
            (OUT / "parts").mkdir(parents=True, exist_ok=True)
            graphs = page.locator('[data-testid="stGraphVizChart"]')
            for i, nm in enumerate(["flow_overview", "flow_example_1", "flow_example_2"]):
                if graphs.count() > i:
                    graphs.nth(i).screenshot(path=str(OUT / "parts" / f"{nm}.png"))

            tab("Search Explorer").click(); settle(page)
            shot(page, "01_search_explorer.png")

            tab("Model Comparison").click(); settle(page, 5000)
            shot(page, "02_model_comparison.png")

            tab("Enrichment").click(); settle(page)
            page.get_by_role("button", name="Generate sample pairs").click(); settle(page, 4000)
            page.get_by_role("button", name="Enrich", exact=True).click(); settle(page, 4000)  # last: a rerun would clear its output
            shot(page, "03_enrichment_finetuning.png")

            tab("Evaluation").click(); settle(page, 4000)
            shot(page, "04_evaluation_visuals.png")

            tab("Telemetry").click(); settle(page, 3000)
            page.get_by_role("button", name="Send").click(); settle(page, 4000)
            shot(page, "05_telemetry_api.png")
            br.close()
    finally:
        for p in procs:
            p.terminate()
            try:
                p.wait(10)
            except Exception:
                p.kill()


if __name__ == "__main__":
    main()
