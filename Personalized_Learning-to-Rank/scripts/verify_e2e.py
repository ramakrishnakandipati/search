"""Automated verification: pytest -> artifact check -> Flask API health/rank -> Streamlit + Playwright headless UI check.

Usage: python scripts/verify_e2e.py [--skip-ui]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
API_PORT, UI_PORT = 5055, 8599
results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def wait_for(url: str, timeout: float = 120) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if requests.get(url, timeout=3).status_code == 200:
                return True
        except requests.RequestException:
            pass
        time.sleep(1.5)
    return False


def check_artifacts() -> None:
    need = ["models/xgb_ranker.json", "models/lgbm_ranker.txt", "models/dcn_v2.pt", "models/feature_scaler.joblib",
            "models/hybrid_index", "metrics/model_comparison.json", "metrics/model_comparison.csv", "metrics/latency_benchmarks.json",
            "plots/ndcg_comparison.png", "plots/popularity_bias_curve.png", "plots/dcn_training_curves.png",
            "plots/feature_importance.png", "plots/price_alignment_distribution.png", "logs/pipeline.log"]
    missing = [n for n in need if not (OUT / n).exists() or (OUT / n).is_file() and (OUT / n).stat().st_size == 0]
    check("outputs/ artifacts present", not missing, f"missing={missing}" if missing else "")


def check_api() -> subprocess.Popen:
    env = {**os.environ, "PORT": str(API_PORT)}
    proc = subprocess.Popen([sys.executable, "-m", "src.api.app"], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{API_PORT}"
    up = wait_for(base + "/health")
    check("API /health reachable", up)
    if up:
        r = requests.post(base + "/api/v1/rank", json={"query": "running shoes", "user_id": 1, "top_k": 5}, timeout=120)
        check("API /api/v1/rank", r.status_code == 200 and len(r.json()["results"]) == 5, f"({r.headers.get('X-Inference-Time-Ms')} ms)")
        h = requests.get(base + "/health", timeout=10).json()
        check("API reports GPU + models", h.get("gpu", {}).get("cuda") is True and "dcn_v2" in h.get("models_loaded", []), str(h.get("gpu", {}).get("name")))
        check("Swagger /apidocs", requests.get(base + "/apidocs/", timeout=10).status_code == 200)
        check("API /api/v1/metrics", requests.get(base + "/api/v1/metrics", timeout=10).status_code == 200)
    return proc


def check_ui() -> subprocess.Popen:
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.headless", "true",
                             "--server.port", str(UI_PORT), "--browser.gatherUsageStats", "false"], cwd=ROOT,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    up = wait_for(f"http://127.0.0.1:{UI_PORT}/_stcore/health")
    check("Streamlit server up", up)
    if not up:
        return proc
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        check("Playwright installed", False, "pip install playwright && playwright install chromium")
        return proc
    shots = OUT / "screenshots"
    shots.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        try:
            browser = pw.chromium.launch(headless=True)
        except Exception as exc:
            check("Playwright chromium launch", False, f"{str(exc).splitlines()[0]} -> run: playwright install chromium")
            return proc
        page = browser.new_page(viewport={"width": 1500, "height": 1100})
        page.goto(f"http://127.0.0.1:{UI_PORT}", wait_until="domcontentloaded")
        page.wait_for_selector('[role="tab"]', timeout=180_000)
        tabs = page.locator('[role="tab"]')
        check("UI renders 6 tabs", tabs.count() == 6, f"found {tabs.count()}")
        for i in range(tabs.count()):
            tabs.nth(i).click()
            page.wait_for_timeout(2500)
            errs = page.locator('[data-testid="stException"]').count()
            check(f"UI tab {i + 1} has no exception", errs == 0, tabs.nth(i).inner_text())
            if i == 5:           # End-to-End Flows: one screenshot per flow A-D
                for fid in "ABCD":
                    page.locator(f'label:has-text("{fid} · ")').locator("visible=true").first.click()
                    page.wait_for_timeout(4000)
                    check(f"UI flow {fid} has no exception", page.locator('[data-testid="stException"]').count() == 0)
                    page.screenshot(path=str(shots / f"tab6_flow{fid}.png"), full_page=True)
            else:
                page.screenshot(path=str(shots / f"tab{i + 1}.png"), full_page=True)
        browser.close()
    return proc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-ui", action="store_true")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    procs: list[subprocess.Popen] = []
    try:
        if not a.skip_tests:
            r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q"], cwd=ROOT)
            check("pytest tests/", r.returncode == 0)
        check_artifacts()
        procs.append(check_api())
        if not a.skip_ui:
            procs.append(check_ui())
    finally:
        for p in procs:                      # only stop what this script started
            if os.name == "nt":          # kill the whole process tree (streamlit spawns children)
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            else:
                p.terminate()
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()
    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
