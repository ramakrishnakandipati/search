"""Launch the Flask API and Streamlit UI, then capture each tab into outputs/screenshots/ (headless Chromium).

    python scripts/capture_screenshots.py      # needs: pip install playwright && playwright install chromium
"""
from __future__ import annotations

import os
import re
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
TABS = ["01_query_inspector", "02_batch_analyzer", "03_teacher_distillation", "04_evaluation_latency", "05_gpu_telemetry"]
FLOW_SHOTS = {"A": "06a_flow_A_high_confidence", "B": "06b_flow_B_teacher_fallback", "C": "06c_flow_C_soft_downgrade",
              "D": "06d_flow_D_general_intent", "E": "06e_flow_E_noisy_queries"}


def wait(url: str, timeout: int = 240) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=2).ok:
                return
        except requests.RequestException:
            time.sleep(1)
    raise TimeoutError(url)


def shoot(page, name: str) -> None:
    """Streamlit scrolls inside its own container, so size the viewport to the content before capturing."""
    h = page.evaluate("""() => { const m = document.querySelector('[data-testid="stMain"]') || document.documentElement; return m.scrollHeight; }""")
    page.set_viewport_size({"width": 1500, "height": int(min(max(h + 60, 900), 9000))})
    time.sleep(1.5)
    page.screenshot(path=str(OUT / f"{name}.png"))
    page.set_viewport_size({"width": 1500, "height": 1100})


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
            shoot(page, TABS[0])
            for i, name in enumerate(TABS[1:], start=1):
                page.get_by_role("tab").nth(i).click()
                if name.endswith("batch_analyzer"):
                    page.get_by_role("button", name="Run synthetic traffic").click()
                    time.sleep(8)
                time.sleep(3)
                shoot(page, name)
            # tab 6: overall scorecard + one capture per flow (graphviz needs a moment to render)
            page.get_by_role("tab").nth(5).click()
            time.sleep(6)
            shoot(page, "06_end_to_end_overall")
            for fid, fname in FLOW_SHOTS.items():
                page.get_by_role("tab", name=re.compile(rf"^{fid} ·")).click()
                time.sleep(5)
                shoot(page, fname)
            br.close()
        print("screenshots:", sorted(p.name for p in OUT.glob("*.png")))
    finally:
        for pr in procs:
            pr.terminate()


if __name__ == "__main__":
    main()
