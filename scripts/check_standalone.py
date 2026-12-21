"""Local automated browser test. No tracing, screenshots, response or console dumps."""

import argparse
import json
import re
import sys
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
HOME = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from src.migration_map.local.corpus import Corpus
from src.migration_map.local.search import METHODS, QUERIES, Index
from src.migration_map.vectors import text_key


def value(text):
    return float(re.sub(r"\s+", "", text).replace(",", ".").replace("−", "-"))


def run_test(idx, url):
    data = {
        "verified": 0,
        "examples": 0,
        "changedSigns": 0,
        "timings": {},
        "widths": [],
    }
    violations = []
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome",
            headless=True,
            args=[
                "--disable-background-networking",
                "--disable-sync",
                "--no-first-run",
                "--disable-features=Translate,AutofillServerCommunication",
            ],
        )
        ctx = browser.new_context(
            viewport={"width": 1440, "height": 920}, service_workers="block"
        )

        ctx.set_offline(True)
        page = ctx.new_page()
        page.on("request", lambda r: violations.append("url") if r.url != url else None)
        page.set_default_timeout(45000)
        page.on("pageerror", lambda e: errors.append(type(e).__name__))
        started = perf_counter()
        page.goto(url, wait_until="commit")
        page.locator(".questions").wait_for()
        print("Open, seconds", round(perf_counter() - started, 2), flush=True)
        page.wait_for_load_state("domcontentloaded")
        assert page.locator("#mm-ready").count() == 1
        print(
            "All blocks read, seconds", round(perf_counter() - started, 2), flush=True
        )
        page.locator(".questions").wait_for()
        page.get_by_role("button", name="Вклады и примеры").click()
        assert page.locator("#study").evaluate(
            "(el)=>el.getBoundingClientRect().top < innerHeight"
        )
        assert page.locator(".details h2").inner_text() == "Деньги и обмен"
        assert "Быт" in page.locator(".details .kicker").inner_text()
        modal = page.locator("dialog.messages")
        mode = page.get_by_label("Повторы", exact=True)
        for m in ("all", "mirror", "exact"):
            mode.select_option(m)
            rowset = page.locator(".questions tbody tr")
            previous = 1e5
            for i in range(9):
                row = rowset.nth(i)
                k = int(row.get_attribute("data-question"))
                d = idx.c.slice
                q, t, n = [], [], []
                for month in ("2025-10", "2025-11"):
                    ids = d.loc[(d.month == month) & d[m], "idx"].values
                    n.append(len(ids))
                    pilot = ids[idx.c.labels[ids] == 3]
                    t.append(len(pilot))
                    q.append(int((idx.questions[pilot] == k).sum()))
                pp = 100 * (q[1] / n[1] - q[0] / n[0])
                assert abs(pp) <= previous
                previous = abs(pp)
                numeric = row.locator("td").all_inner_texts()
                for j in range(2):
                    assert int(value(numeric[j].splitlines()[0])) == q[j]
                    assert (
                        abs(
                            value(numeric[j].splitlines()[1].split("%")[0])
                            - 100 * q[j] / t[j]
                        )
                        <= 0.05001
                    )
                assert int(value(numeric[2])) == q[1] - q[0]
                assert abs(value(numeric[3]) - pp) <= 0.0005001
                data["verified"] += 1
                if m == "all":
                    data["changedSigns"] += row.locator(".flip").count()
                row.get_by_role("button").click()
                modal.locator(".record").first.wait_for()
                assert str(q[1]) in modal.locator(
                    "[role=status]"
                ).first.inner_text().replace("\xa0", "")
                data["examples"] += 1
                modal.get_by_label("Вернуться к карточке").click()
                assert mode.input_value() == m
            assert value(
                page.locator(".questions tfoot td").nth(3).inner_text()
            ) == round(100 * (t[1] / n[1] - t[0] / n[0]), 3)
        print("table and examples", data["verified"], data["examples"], flush=True)
        mode.select_option("mirror")
        page.locator(".ticks button").nth(-2).click()
        page.locator('[data-question="-1"] button').click()
        modal.locator(".record").first.wait_for()
        assert "Октябрь" in modal.locator(".studyHead").inner_text()
        modal.locator(".record").first.get_by_text("Показать оригинал").click()
        modal.get_by_text("Скрыть оригинал").wait_for()
        modal.get_by_text("Скрыть оригинал").click()
        modal.locator(".record").first.get_by_text("Похожие").click()
        modal.get_by_role("heading", name="Похожие сообщения").wait_for()
        modal.locator(".record").first.wait_for()
        modal.get_by_text("К списку").click()
        modal.locator(".record").first.wait_for()
        page.keyboard.press("Escape")
        modal.wait_for(state="detached")
        assert (
            "Октябрь" in page.locator(".date").inner_text()
            and mode.input_value() == "mirror"
        )
        assert page.locator(".details h2").inner_text() == "Деньги и обмен"
        print("verified reveal, hide, similar, return", flush=True)
        page.locator(".ticks button").last.click()
        mode.select_option("all")
        # A duplicated normalized text must lead to the selected occurrence.
        page.get_by_text("Все сообщения темы", exact=True).click()
        modal.locator(".record").first.wait_for()
        copies = modal.get_by_role(
            "button", name=re.compile(r"Вхождения\s*·\s*(?:[2-9]|[1-9]\d+)")
        )
        f = {
            "platform": "telegram",
            "month": "2025-11",
            "mode": "all",
            "topic": "t03",
            "question": None,
        }
        offset = 0
        for _ in range(10):
            if copies.count():
                break
            modal.get_by_role("button", name="Далее").click()
            offset += 10
            modal.locator(".recordActions > span").filter(
                has_text=str(offset + 1) + "–"
            ).wait_for()
        assert copies.count()
        candidates = idx.browse(f, offset=offset)["items"]
        ref = next(x["ref"] for x in candidates if x["occurrences"] > 1)
        occurrences = idx.browse(f, copies=ref)["items"]
        copies.first.click()
        modal.get_by_role("heading", name="Вхождения текста").wait_for()
        item = modal.locator(".record").nth(1)
        item.get_by_text("Показать оригинал").click()
        item.get_by_text("Скрыть оригинал").wait_for()
        row = idx.c.rows.loc[idx.handles[occurrences[1]["ref"]][1]]
        expected = idx.location.loc[(row.batch, int(row.row_id))].row_hash
        assert text_key(item.locator(".message").text_content()) == expected
        item.get_by_text("Скрыть оригинал").click()
        assert item.locator(".message").text_content() == occurrences[1]["preview"]
        item.locator("summary").click()
        item.get_by_label("Новая подтема").select_option(index=1)
        item.get_by_text("Записать предложение").click()
        item.get_by_text("Предложение сохранено", exact=False).wait_for()
        assert page.evaluate("localStorage.length") == 1
        data["originalMatchesSelection"] = True
        modal.get_by_text("К списку").click()
        modal.locator(".record").first.wait_for()
        modal.get_by_label("Вернуться к карточке").click()
        assert (
            mode.input_value() == "all"
            and "Ноябрь" in page.locator(".date").inner_text()
        )
        if "--quick" not in sys.argv:
            times = {m: [] for m in METHODS}
            for n, query in enumerate(QUERIES):
                page.locator(".ticks button").nth(-2 + n % 2).click()
                mode.select_option("mirror" if n % 4 >= 2 else "all")
                page.get_by_text("Все сообщения темы", exact=True).click()
                modal.locator(".record").first.wait_for()
                for method in METHODS:
                    modal.get_by_label("Метод поиска").select_option(method)
                    start = perf_counter()
                    modal.get_by_label("Запрос", exact=True).fill(query)
                    modal.get_by_role("button", name="Найти", exact=True).click()
                    modal.get_by_role("heading", name="Результаты поиска").wait_for()
                    modal.locator(".record").first.wait_for()
                    page.evaluate(
                        "()=>new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true))))"
                    )
                    times[method].append(round(1000 * (perf_counter() - start), 1))
                    f.update(
                        month=("2025-10", "2025-11")[n % 2],
                        mode="mirror" if n % 4 >= 2 else "all",
                    )
                    expected = idx.browse(f, method=method, query=query)["items"]
                    actual = modal.locator(".record .message").all_text_contents()
                    if actual != [x["preview"] for x in expected]:
                        print("Ranking mismatch", n + 1, method, flush=True)
                        errors.append("ranking")
                print("Search case", n + 1, flush=True)
                modal.get_by_label("Вернуться к карточке").click()
            data["timings"] = {
                m: {
                    "first": v[0],
                    "p50": float(np.median(v[1:])),
                    "p95": float(np.percentile(v[1:], 95)),
                    "ms": v,
                }
                for m, v in times.items()
            }
        for w in [1440, 1024, 390, 360]:
            page.set_viewport_size({"width": w, "height": 850})
            page.evaluate(
                "()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r(true))))"
            )
            assert page.evaluate(
                "()=>document.documentElement.scrollWidth <= innerWidth+1"
            )
            data["widths"].append(w)
        if page.locator(".branches").count():
            for n in range(page.get_by_label("Вид дерева").locator("option").count()):
                page.get_by_label("Вид дерева").select_option(index=n)
                if page.locator(".branches button").count():
                    page.locator(".branches button").first.click()
                    if n == 0:
                        badge = page.locator(".leafNumber")
                        assert int(badge.inner_text().split("·")[1]) > 0
                        group_number = badge.inner_text()
                    page.get_by_label("Название узла").fill("Пробная подпись")
                    page.get_by_text("Переименовать в этом сеансе").click()
                    assert "Пробная подпись" in page.locator(".trail").inner_text()
                    if n == 0:
                        assert badge.inner_text() == group_number
                    page.get_by_role("button", name="Назад", exact=True).click()
                    assert "Пробная подпись" in page.locator(".branches").inner_text()
            data["trees"] = n + 1
            assert data["trees"] == 10
        page.get_by_role("button", name="YouTube", exact=True).click()
        assert page.locator(".questions").count() == 0
        page.get_by_text("Все сообщения темы", exact=True).click()
        modal.locator(".record").first.wait_for()
        assert "YouTube" in modal.locator(".studyHead").inner_text()
        modal.get_by_label("Вернуться к карточке").click()
        browser.close()
    assert not errors and not violations
    data.update(violations=len(violations), errors=len(errors))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=HOME / "map-work")
    parser.add_argument("--quick", action="store_true")
    index = Index(Corpus(parser.parse_args().work.resolve() / "private/next"))
    try:
        result = run_test(index, (HOME / "Migration-Map.html").as_uri())
        print("verified", json.dumps(result))
    except Exception as exc:  # noqa: BLE001 - never echo messages or DOM excerpts
        print(
            "failed",
            type(exc).__name__,
            [
                (Path(f.filename).name, f.lineno)
                for f in traceback.extract_tb(exc.__traceback__)
            ],
        )
        sys.exit(1)
