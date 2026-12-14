"""One browser transaction in the numbered acceptance campaign."""
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

dest = Path(sys.argv[1])
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, executable_path=sys.argv[2])
    page = browser.new_page(viewport={"width":1280, "height":880})
    page.set_default_timeout(45000)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    try:
        with page.expect_response(lambda r: r.url.endswith("/api/state") and r.status == 200):
            page.goto("http://127.0.0.1:5173/#/search")
        page.wait_for_function("document.querySelector('#query') !== null")
        page.wait_for_timeout(1200)
        page.locator("#query").fill("a yellow Chinese lion dance")
        with page.expect_response(lambda r: r.url.endswith("/commands") and
                                  "search.execute" in (r.request.post_data or ""), timeout=480000) as request:
            page.locator("button.search-submit").click()
        assert request.value.status == 204
        card = page.locator(".result-card").first
        card.wait_for()
        img = card.locator("img").first
        img.evaluate("img => img.decode()")
        assert img.evaluate("img => img.naturalWidth") == 320
        meta = card.inner_text()
        page.screenshot(path=str(dest / "search.png"), full_page=True)
        card.locator(".result-image").click()
        page.wait_for_url("**/#/result/*")
        page.locator("video").first.wait_for()
        video = page.locator("video").first
        assert "/media/videos/" in video.get_attribute("src")
        page.wait_for_function("document.querySelector('video').readyState >= 1", timeout=30000)
        assert page.locator(".demo-banner").count() == 0
        page.locator(".player-center button").click()
        page.wait_for_function("""() => {
            const video = document.querySelector('video');
            return !video.paused && video.readyState >= 2 && video.videoWidth > 0;
        }""", timeout=30000)
        page.screenshot(path=str(dest / "playback.png"))
        print(json.dumps({"result":meta, "url":page.url, "duration":video.evaluate("v=>v.duration"),
                          "frontend_errors":errors}))
        assert not errors
    finally:
        browser.close()
