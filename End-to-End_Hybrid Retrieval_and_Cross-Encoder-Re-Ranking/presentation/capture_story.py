"""Capture the Streamlit 'story' scenarios used in the deck (fresh browser session per scenario) -> presentation/assets/story_*.png.
Run after `python scripts/run_end_to_end.py`. Starts its own Streamlit on port 8562."""
import os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import requests
from capture_screenshots import trim
from src.config import Paths

UI = "http://127.0.0.1:8562"; OUT = HERE / "assets"; OUT.mkdir(exist_ok=True)


def main():
    import json
    from playwright.sync_api import sync_playwright
    qs = [json.loads(l) for l in open(Paths().data / "qrels.jsonl", encoding="utf-8")]
    first = {}
    for q in qs: first.setdefault(q["type"], q["query"])
    env = {**os.environ, "PYTHONUTF8": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    pr = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "ui/streamlit_app.py", "--server.port", "8562", "--server.headless", "true", "--server.address", "127.0.0.1"], cwd=ROOT, env=env,
                          stdout=open(Paths().logs / "story_streamlit.out", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                if requests.get(UI + "/_stcore/health", timeout=2).status_code == 200: break
            except Exception: time.sleep(1.5)
        with sync_playwright() as p:
            b = p.chromium.launch(); pg = b.new_page(viewport={"width": 1500, "height": 2300})

            def fresh(tab=0):
                pg.goto(UI, wait_until="domcontentloaded"); pg.wait_for_selector("[role=tab]", timeout=180000); time.sleep(3)
                if tab: pg.locator("[role=tab]").nth(tab).click(); time.sleep(2)

            def wait_idle():
                time.sleep(1.0)
                try: pg.wait_for_selector("[data-testid=stStatusWidget]", state="detached", timeout=300000)
                except Exception: pass
                time.sleep(2)

            def shot(name): pg.evaluate("() => document.querySelector('[data-testid=stMain]')?.scrollTo(0,0)"); time.sleep(.5); pg.screenshot(path=str(OUT / name)); trim(OUT / name); print("saved", name, flush=True)

            def query(text):
                pg.get_by_label("Query", exact=True).fill(text); pg.keyboard.press("Enter"); wait_idle()

            fresh(); query(first["exact_sku"]); shot("story_1_exact_sku.png")
            fresh(); query(first["semantic"]); shot("story_2_semantic.png")
            fresh(); pg.get_by_label("In stock only").check(force=True); wait_idle()
            pg.get_by_label("Max price (0 = none)").fill("300"); pg.keyboard.press("Enter"); wait_idle()
            pg.get_by_label("Category").first.click(); pg.get_by_role("option", name="monitor").click(); wait_idle()
            query("1440p monitor"); shot("story_3_filters.png")
            fresh(); pg.get_by_text("Stage-3b business LTR").click(); wait_idle(); query(first["hard_negative"]); shot("story_4_hard_negative_ltr.png")
            fresh(1); pg.get_by_label("Query to compare").fill(first["hard_negative"]); pg.keyboard.press("Enter"); wait_idle(); shot("story_5_stage_diff.png")
            fresh(3); pg.get_by_label("Query to audit").fill(first["semantic"]); pg.keyboard.press("Enter"); time.sleep(1)
            pg.get_by_role("button", name="Run judge audit").click()
            pg.wait_for_function("document.body.innerText.split('Mean grade').length - 1 >= 2", timeout=300000); wait_idle(); shot("story_6_judge.png")
            b.close()
    finally:
        pr.terminate()
        try: pr.wait(10)
        except Exception: pr.kill()


if __name__ == "__main__":
    main()
