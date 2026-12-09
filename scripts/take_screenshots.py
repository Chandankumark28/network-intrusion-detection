"""Take screenshots of every tab of the running app into docs/screenshots/.

    python scripts/take_screenshots.py --url http://localhost:8095
Needs:  pip install playwright  (uses Microsoft Edge / Chrome if Playwright's Chromium is not installed)
Note: clicks "Simulate 25 flows" and uploads the sample CSV, so it adds rows to the database.
"""
import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8095")
    url = ap.parse_args().url.rstrip("/")
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception:  # Playwright's Chromium not downloaded: use the Edge / Chrome already installed
            try:
                browser = p.chromium.launch(channel="msedge")
            except Exception:
                browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1440, "height": 900})

        page.goto(f"{url}/#check")
        page.wait_for_selector(".example")
        page.screenshot(path=OUT / "1_check_traffic.png")
        page.click(".example[data-cat='DDoS']")
        page.wait_for_selector("#result:not([hidden])")
        page.wait_for_timeout(1200)
        page.locator("#result").screenshot(path=OUT / "2_attack_detected.png")

        page.goto(f"{url}/#upload")
        page.wait_for_selector("#drop")
        csv = page.request.get(f"{url}/samples/template.csv").body()
        page.set_input_files("#file", files=[{"name": "nids_sample_traffic.csv", "mimeType": "text/csv", "buffer": csv}])
        page.click("#upload-btn")
        page.wait_for_selector("#upload-result:not([hidden])")
        page.wait_for_timeout(1000)
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_timeout(400)
        page.screenshot(path=OUT / "3_upload_csv.png", full_page=True)

        page.goto(f"{url}/#dashboard")
        page.click("#simulate")
        page.wait_for_function("document.querySelector('#toast').textContent.includes('25 real')", timeout=90000)
        page.evaluate("document.querySelector('#toast').hidden = true")
        page.wait_for_timeout(1500)
        page.screenshot(path=OUT / "4_dashboard.png", full_page=True)

        page.goto(f"{url}/#models")
        page.wait_for_selector(".model-card")
        page.wait_for_timeout(1500)
        page.screenshot(path=OUT / "5_models.png", full_page=True)

        page.goto(f"{url}/#how")
        page.wait_for_timeout(500)
        page.screenshot(path=OUT / "6_how_it_works.png", full_page=True)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
