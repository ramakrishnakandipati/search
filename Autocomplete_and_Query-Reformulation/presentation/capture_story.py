"""Drive the Streamlit workbench with Playwright and save one full-page screenshot per story scene (assets/raw/)."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(__file__).resolve().parent / "assets" / "raw"
PORT = 8601
URL = f"http://127.0.0.1:{PORT}"


def settle(pg, s=2.5):
    time.sleep(s)
    pg.wait_for_function("() => !document.querySelector('[data-testid=stStatusWidget]')", timeout=60000)


def tab(pg, i):
    pg.locator("[role=tab]").nth(i).click(); time.sleep(1.5)


def shot(pg, name):
    pg.evaluate("() => { const m = document.querySelector('section.main, [data-testid=stMain]'); if (m) m.scrollTo(0, 0); window.scrollTo(0, 0); }")
    time.sleep(0.6)
    f = RAW / f"{name}.png"
    pg.screenshot(path=str(f), full_page=True)
    from PIL import Image
    import numpy as np
    im = Image.open(f).convert("RGB"); a = np.asarray(im)
    rows = np.where((a < 245).any(axis=(1, 2)))[0]
    im.crop((0, 0, im.width, min(im.height, rows[-1] + 20))).save(f)
    print("saved", name, flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    ql = pd.read_csv(ROOT / "outputs" / "data" / "query_log.csv")
    sup = ql[(ql.catalog_hit_count == 0)].nlargest(1, "impressions")["query"].iloc[0]
    prefix = sup.split()[0][:6]
    env = {**os.environ, "PYTHONUTF8": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "src/ui/streamlit_app.py", "--server.port", str(PORT),
                          "--server.headless", "true", "--server.address", "127.0.0.1"], cwd=ROOT, env=env,
                         stdout=open(RAW / "st.out", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try:
                if requests.get(f"{URL}/_stcore/health", timeout=2).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(1)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            b = pw.chromium.launch()
            pg = b.new_page(viewport={"width": 1500, "height": 3000})
            pg.goto(URL, wait_until="domcontentloaded")
            pg.locator("[role=tab]").first.wait_for(timeout=120000); time.sleep(3)
            # S1 typeahead with typo prefix
            q = pg.get_by_label("Type a query (suggestions update as you type)", exact=True)
            q.fill("wirles headp"); q.press("Enter"); settle(pg)
            pg.get_by_text("Keystroke-by-keystroke simulation").click(); time.sleep(1.5)
            shot(pg, "s1_typeahead_typo")
            # S2 over-constrained search
            pg.get_by_role("button", name="Search", exact=True).last.click(); settle(pg, 5)
            shot(pg, "s2_search_overconstrained")
            # S3 voice-to-text search
            sq = pg.get_by_label("Run full search", exact=True)
            sq.fill("noice canceling head phones"); sq.press("Enter"); time.sleep(1)
            pg.get_by_role("button", name="Search", exact=True).last.click(); settle(pg, 5)
            shot(pg, "s3_search_voice")
            # S4 X-ray typo + constraints
            tab(pg, 1)
            xq = pg.get_by_label("Or custom query", exact=True)
            xq.fill("womens size 8.5 trial runing shoes hot pink under $30"); xq.press("Enter"); time.sleep(1)
            pg.get_by_role("button", name="Run all tiers").click(); settle(pg, 8)
            shot(pg, "s4_xray_typo_constraints")
            # S5 X-ray off-catalog
            xq = pg.get_by_label("Or custom query", exact=True)
            xq.fill("quantum flux capacitor"); xq.press("Enter"); time.sleep(1)
            pg.get_by_role("button", name="Run all tiers").click(); settle(pg, 8)
            shot(pg, "s5_xray_offcatalog")
            # S6 trie explorer: guardrail on / off
            tab(pg, 2)
            pf = pg.get_by_label("Prefix", exact=True); pf.fill(prefix); pf.press("Enter"); settle(pg, 4)
            shot(pg, "s6a_trie_guardrail_drop")
            pg.get_by_text("off (no suppression)").click(); settle(pg, 8)
            shot(pg, "s6b_trie_guardrail_off")
            # S7 evaluation
            tab(pg, 3); settle(pg, 3); shot(pg, "s7_evaluation")
            # S8 batch analyzer
            tab(pg, 4); time.sleep(1)
            pg.get_by_role("button", name="Reformulate batch").click()
            pg.wait_for_selector("text=Rescue rate", timeout=180000); settle(pg, 3)
            shot(pg, "s8_batch")
            b.close()
        print("prefix used:", prefix, "suppressed example:", sup)
    finally:
        p.terminate()
        try:
            p.wait(10)
        except Exception:
            p.kill()


if __name__ == "__main__":
    main()
