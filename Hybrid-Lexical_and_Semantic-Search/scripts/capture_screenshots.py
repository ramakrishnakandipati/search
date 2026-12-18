"""Launch the Flask API and Streamlit UI, then capture screenshots into outputs/screenshots/ (headless Chromium).

    python scripts/capture_screenshots.py
Requires: pip install playwright && playwright install chromium
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import requests  # noqa: E402
from playwright.sync_api import Page, sync_playwright  # noqa: E402

API_PORT, UI_PORT = 5055, 8511
API, UI = f"http://127.0.0.1:{API_PORT}", f"http://127.0.0.1:{UI_PORT}"
OUT = ROOT / "outputs" / "screenshots"
LOGS = ROOT / "outputs" / "logs"


def wait(url: str, timeout: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"timeout waiting for {url}")


def settle(page: Page, extra: float = 1.2, timeout: float = 240) -> None:
    """Wait until Streamlit finished rerunning."""
    time.sleep(0.6)
    t0 = time.time()
    while time.time() - t0 < timeout and page.locator('[data-testid="stStatusWidget"]').count():
        time.sleep(0.4)
    time.sleep(extra)


def open_tab(page: Page, prefix: str) -> None:
    page.locator(f'[role="tab"]:has-text("{prefix}")').first.click()
    settle(page)


def fill_visible(page: Page, label: str, text: str) -> None:
    box = page.locator(f'input[aria-label="{label}"]:visible').first
    box.fill(text)
    box.press("Enter")
    settle(page)


def shot(page: Page, name: str) -> None:
    page.screenshot(path=str(OUT / name))
    print("  saved", name)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    env = {**__import__("os").environ, "PORT": str(API_PORT), "PYTHONIOENCODING": "utf-8"}
    api = subprocess.Popen([sys.executable, "-m", "api.app"], cwd=ROOT, env=env,
                           stdout=open(LOGS / "capture_api.log", "w"), stderr=subprocess.STDOUT)
    ui = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(UI_PORT),
                           "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env,
                          stdout=open(LOGS / "capture_streamlit.log", "w"), stderr=subprocess.STDOUT)
    try:
        wait(f"{API}/api/v1/health")
        wait(f"{UI}/_stcore/health")
        samples = {}
        for name, body in {"sku_query": {"query": "PRT-4092-B", "top_k": 3},
                           "semantic_query": {"query": "footwear for muddy trails", "top_k": 3, "sparse_mode": "both",
                                              "use_reranker": True}}.items():
            samples[f"search_{name}"] = requests.post(f"{API}/api/v1/search", json=body).json()
        samples["compare"] = requests.post(f"{API}/api/v1/search/compare", json={"query": "Krova ultralight stove", "top_k": 3}).json()
        samples["health_gpu"] = requests.get(f"{API}/health/gpu").json()
        samples["flows_index_build"] = requests.get(f"{API}/api/v1/flows/index_build").json()
        # run the flows BEFORE the browser starts (idle machine -> clean latencies) and save them; the UI shows this report
        samples["flows_all"] = requests.post(f"{API}/api/v1/flows/all").json()
        (ROOT / "outputs" / "metrics" / "flows_report.json").write_text(json.dumps(samples["flows_all"], indent=2), encoding="utf-8")
        (OUT / "sample_api_responses.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
        print("  saved sample_api_responses.json")

        with sync_playwright() as p:
            b = p.chromium.launch()
            # ---------------- Swagger
            ctx = b.new_context(viewport={"width": 1400, "height": 1000})
            page = ctx.new_page()
            page.goto(f"{API}/apidocs/")
            page.wait_for_selector(".opblock-summary", timeout=60000)
            time.sleep(1.5)
            shot(page, "00_swagger_overview.png")
            ctx.close()

            # ---------------- Streamlit
            ctx = b.new_context(viewport={"width": 1600, "height": 2300}, device_scale_factor=1.0)
            page = ctx.new_page()
            page.goto(UI)
            page.wait_for_selector('[role="tab"]', timeout=180000)
            settle(page, 3)

            page.locator('button:has-text("PRT-4092-B")').first.click()
            settle(page)
            shot(page, "01_hybrid_search_sku.png")
            page.locator('button:has-text("footwear for muddy trails")').first.click()
            settle(page)
            shot(page, "01b_hybrid_search_semantic.png")

            open_tab(page, "2 ·")
            fill_visible(page, "Query", "Krova ultralight stove")
            shot(page, "02_retrieval_comparator.png")

            open_tab(page, "3 ·")
            shot(page, "03_token_inspector.png")

            open_tab(page, "4 ·")
            shot(page, "04_ir_benchmark.png")

            open_tab(page, "5 ·")
            shot(page, "05_catalog_gpu.png")

            # ---------------- End-to-end flow tab (tall viewport so every section is rendered)
            page.set_viewport_size({"width": 1600, "height": 9800})
            open_tab(page, "6 ·")
            page.wait_for_selector(".st-key-flow_overall", timeout=120000)  # loaded from flows_report.json
            page.wait_for_selector(".st-key-flow_live_ingestion", timeout=60000)
            settle(page, 3)
            shot(page, "06_end_to_end_flow_full.png")
            for key, fname in [("flow_overall", "06_overall_metrics.png"), ("flow_data_generation", "06a_flow_data_generation.png"),
                               ("flow_index_build", "06b_flow_index_build.png"), ("flow_hybrid_search", "06c_flow_hybrid_search.png"),
                               ("flow_evaluation", "06d_flow_evaluation.png"), ("flow_live_ingestion", "06e_flow_live_ingestion.png")]:
                page.locator(f".st-key-{key}").first.screenshot(path=str(OUT / fname))
                print("  saved", fname)
            b.close()
        print(f"screenshots -> {OUT}")
        return 0
    finally:
        for proc in (ui, api):
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    sys.exit(main())
