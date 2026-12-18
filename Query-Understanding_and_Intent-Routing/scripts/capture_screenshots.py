"""Launch the Flask API and Streamlit UI, then capture each tab into outputs/screenshots/ (headless Chromium).

    python scripts/capture_screenshots.py      # needs: pip install playwright && playwright install chromium
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import requests
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
UI_PORT = 8511
OUT = ROOT / "outputs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
TABS = ["query_inspector", "batch_analyzer", "teacher_distillation", "evaluation_latency", "gpu_telemetry"]


def wait(url: str, timeout: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).ok:
                return
        except requests.RequestException:
            time.sleep(1)
    raise TimeoutError(url)


def main() -> None:
    env = {**os.environ, "PYTHONUTF8": "1", "QU_API_URL": "http://127.0.0.1:5000"}
    procs = [subprocess.Popen([sys.executable, "-m", "api.app"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL),
             subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", str(UI_PORT),
                               "--server.headless", "true", "--browser.gatherUsageStats", "false"], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)]
    try:
        wait("http://127.0.0.1:5000/health")
        wait(f"http://127.0.0.1:{UI_PORT}/_stcore/health")
        with sync_playwright() as p:
            br = p.chromium.launch()
            page = br.new_page(viewport={"width": 1500, "height": 1100})
            page.goto(f"http://127.0.0.1:{UI_PORT}")
            page.wait_for_selector("text=Query Understanding", timeout=120000)
            time.sleep(6)
            page.screenshot(path=str(OUT / f"{TABS[0]}.png"), full_page=True)
            for i, name in enumerate(TABS[1:], start=1):
                page.get_by_role("tab").nth(i).click()
                if name == "batch_analyzer":
                    page.get_by_role("button", name="Run synthetic traffic").click()
                    time.sleep(8)
                time.sleep(3)
                page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
            br.close()
        print("screenshots:", sorted(p.name for p in OUT.glob("*.png")))
    finally:
        for pr in procs:
            pr.terminate()


if __name__ == "__main__":
    main()
