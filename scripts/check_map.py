"""Exercise the static demo in a clean browser. Requires Playwright and Chromium."""

from __future__ import annotations

import argparse
import hashlib
import threading
from contextlib import contextmanager
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import expect, sync_playwright


class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass


@contextmanager
def serve(directory: Path):
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(directory))) as http:
        t = threading.Thread(target=http.serve_forever, daemon=True)
        t.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}/migration-map/"
        finally:
            http.shutdown()
            t.join()


def exercise(browser, url, version, width, height, images=None, expected_hash=None):
    context = browser.new_context(
        viewport={"width": width, "height": height},
        locale="ru-RU",
        is_mobile=width < 600,
        has_touch=width < 600,
        reduced_motion="reduce",
        service_workers="block",
    )
    page = context.new_page()
    errors, requests, maps = [], [], []
    page.on("pageerror", lambda _: errors.append("JS"))
    page.on("requestfailed", lambda r: errors.append(f"{r.resource_type} {r.failure}"))
    page.on("request", lambda r: requests.append(r.url))
    page.on("response", lambda r: errors.append(str(r.status)) if r.status >= 400 else None)
    page.on("response", lambda r: maps.append(r) if r.url.endswith("/map.json") else None)
    page.goto(url, wait_until="networkidle")
    expect(page.locator("footer")).to_contain_text(version)
    first = hashlib.sha256(maps[0].body()).hexdigest()
    page.reload(wait_until="networkidle")
    expect(page.locator(".badge")).to_have_text("Вымышленные данные")
    expect(page.locator("footer")).to_contain_text(version)
    page.evaluate("document.fonts.ready")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert page.evaluate("document.fonts.check('16px Manrope', 'Жильё')")
    expect(page.get_by_test_id("fraction")).to_contain_text("55 из 166")
    if images:
        images.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=images / f"demo-{width}.png", full_page=True)
    page.locator('[data-topic="home"]').focus()
    page.keyboard.press("Enter")
    page.locator('[data-topic="deposit"]').press("Space")
    expect(page.locator(".tip")).to_contain_text("Пример вопроса")
    expect(page.get_by_test_id("fraction")).to_contain_text("29 из 166")
    if images:
        page.screenshot(path=images / f"detail-{width}.png", full_page=True)
    page.get_by_role("button", name="Предыдущий месяц").click()
    expect(page.locator(".date")).to_contain_text("Май 2026")
    page.get_by_role("button", name="YouTube", exact=True).click()
    expect(page.locator(".details h2")).to_have_text("Залог за жильё")
    page.get_by_label("Повторы", exact=True).select_option("exact")
    expect(page.get_by_test_id("fraction")).to_contain_text("1 из")
    page.get_by_role("button", name="Март 2026", exact=True).click()
    expect(page.locator(".nodata")).to_contain_text("Нет данных")
    page.get_by_role("button", name="Следующий месяц").click()
    expect(page.locator(".difference")).to_contain_text("Нет данных для сравнения")
    page.get_by_role("button", name="Как читать карту").click()
    expect(page.get_by_role("dialog")).to_be_visible()
    page.keyboard.press("Escape")
    expect(page.get_by_role("dialog")).not_to_be_visible()
    page.get_by_role("button", name="Сбросить").click()
    expect(page.locator('[data-topic="home"]')).to_be_visible()
    search = page.get_by_label("Найти тему")
    search.fill("аптек")
    search.press("Enter")
    expect(page.locator(".details h2")).to_have_text("Аптеки")
    page.get_by_role("button", name="Июль 2026", exact=True).click()
    expect(page.get_by_test_id("share")).to_have_text("0,0 %")
    page.keyboard.press("Escape")
    expect(page.locator('[data-topic="home"]')).to_be_visible()
    assert not errors, errors
    assert all(
        urlsplit(s).netloc == urlsplit(url).netloc and urlsplit(s).path.startswith("/migration-map/")
        for s in requests
        if not s.startswith("data:")
    )
    assert len(maps) == 2
    checksums = {first, hashlib.sha256(maps[-1].body()).hexdigest()}
    assert len(checksums) == 1 and (not expected_hash or expected_hash in checksums)
    print(width, height, version, "OK", next(iter(checksums)))
    context.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--url", choices=["https://overleo007.github.io/migration-map/"])
    parser.add_argument("--sha256")
    parser.add_argument("--channel", choices=["chrome", "msedge"])
    parser.add_argument("--images", type=Path)
    args = parser.parse_args()
    with sync_playwright() as pw, serve(Path(__file__).resolve().parents[1] / "map-ui" / "dist") as local:
        app = pw.chromium.launch(channel=args.channel)
        for viewport in [(1440, 900), (390, 844), (1024, 768), (320, 690)]:
            exercise(app, args.url or local, args.version, *viewport, args.images, args.sha256)
        app.close()
