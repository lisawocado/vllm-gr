# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
# ruff: noqa: E402 -- Optional dependencies must be checked before imports.

"""The page in a real browser, one test for each view, on the made-up model of ``toy.py``.

Skipped unless Playwright is there: ``pip install playwright && playwright install chromium``.
"""

import random
import shutil
import threading
from collections.abc import Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

playwright = pytest.importorskip("playwright.sync_api", reason="pip install playwright")

from examples.online_serving.demo import record, server
from tests.examples.online_serving.demo.test_demo import demo, url  # noqa: F401

pytestmark = [pytest.mark.cpu_test, pytest.mark.l3]
READY = "document.querySelector('#list').dataset.shown"


@pytest.fixture(scope="module")  # type: ignore[misc]
def browser() -> Iterator[Any]:
    with playwright.sync_playwright() as p:
        chromium = p.chromium.launch()
        yield chromium
        chromium.close()


@pytest.fixture  # type: ignore[misc]
def page(browser: Any) -> Iterator[Any]:
    tab, errors = browser.new_page(reduced_motion="reduce"), []
    tab.on("pageerror", lambda error: errors.append(error))
    yield tab
    tab.close()
    assert not errors


def click(page: Any, label: str) -> None:
    page.get_by_role("button", name=label, exact=True).click()


def shown(page: Any) -> list[str]:
    """The list on screen, by full title, once it belongs to what is on the shelf."""
    page.wait_for_function(READY)
    found: list[str] = page.locator("#list .place").evaluate_all("all => all.map(e => e.title)")
    return found


def expected(
    demo: server.Demo,  # noqa: F811
    history: list[int],
    mode: str = "table",
    hidden: tuple[int, ...] = (),
    most: int = 10,
) -> list[str]:
    """The top 10 without the purchases and without ``hidden``, from the server's own answer."""
    items = demo.model.items
    out = {items[i]["code"] for i in (*history, *hidden)}
    best = demo.recommend(history, mode)["candidates"]
    kept = [c for c in best if isinstance(c, str) or items[c]["code"] not in out][:most]
    return [c if isinstance(c, str) else items[c]["title"] for c in kept]


def test_what_the_list_follows_every_change(page: Any, url: str, demo: server.Demo) -> None:  # noqa: F811
    page.goto(url)
    assert shown(page) == expected(demo, [3, 4, 5])
    click(page, "Leave out: Fruit 3")
    assert shown(page) == expected(demo, [4, 5], hidden=(3,))
    click(page, "Put back: Fruit 3")
    assert shown(page) == expected(demo, [3, 4, 5])
    click(page, "Edit")
    click(page, "Move earlier: Fruit 5")
    assert shown(page) == expected(demo, [3, 5, 4])
    click(page, "Remove: Fruit 3")
    assert shown(page) == expected(demo, [5, 4])
    click(page, "Add a product")
    page.locator("#search").fill("fig")
    page.locator("#picks button").click()  # its title holds HTML, which must stay plain text
    assert shown(page) == expected(demo, [5, 4, 17])
    assert "<b>Fig</b>" in page.locator("#history").inner_text()
    page.locator("#table").uncheck()
    assert shown(page) == expected(demo, [5, 4, 17], "none")
    assert "of these 10 are not products" in page.locator("#message").inner_text()
    click(page, "Clear")
    assert page.locator("#list li").count() == 0


def test_why_says_where_a_product_would_be_without_each_purchase(
    page: Any,
    url: str,  # noqa: F811
    demo: server.Demo,  # noqa: F811
) -> None:
    page.goto(url)
    first = shown(page)[0]
    page.locator("#list .place").first.click()
    page.wait_for_function("document.querySelectorAll('.why').length === 3")
    page.wait_for_function("!document.querySelector('#list').textContent.includes('\\u2026')")
    want = []
    for rest in ([4, 5], [3, 5], [3, 4]):
        other = expected(demo, rest, hidden=(3, 4, 5), most=99)
        place = other.index(first) + 1 if first in other else 0
        want.append({0: "not in the answers", 1: "no change"}.get(place, f"number {place}"))
    assert page.locator(".why strong").all_text_contents() == want


def test_rules_hide_what_is_bought_or_out_of_stock(page: Any, url: str, demo: server.Demo) -> None:  # noqa: F811
    page.goto(url)
    before = shown(page)
    page.locator("#list .place").first.click()
    page.wait_for_function("document.querySelectorAll('.why').length === 3")
    page.wait_for_function("!document.querySelector('#list').textContent.includes('\\u2026')")
    asked = demo.backends["table"].asked
    click(page, f"Mark as out of stock: {before[0]}")
    gone = next(i for i, item in enumerate(demo.model.items) if item["title"] == before[0])
    after = shown(page)
    assert demo.backends["table"].asked == asked  # done on the page, without a new question
    assert after == expected(demo, [3, 4, 5], hidden=(gone,))
    assert f"Only {len(after)} left" in page.locator("#message").inner_text()  # of 12 beams
    click(page, f"Back in stock: {before[0]}")
    assert shown(page) == before
    page.locator("#showSeen").check()
    marked = page.locator("#list .seen .place").evaluate_all("all => all.map(e => e.title)")
    assert set(marked) <= {"Fruit 3", "Fruit 4", "Fruit 5"} and marked


def test_a_variant_of_a_purchase_is_told_apart(page: Any, url: str, demo: server.Demo) -> None:  # noqa: F811
    first = expected(demo, [3, 4, 5])[0]
    variant = next(item for item in demo.model.items if item["title"] == first)
    demo.model.items[3]["title"], variant["title"] = "Ripe Plums, red", "Ripe Plums, green"
    page.goto(url)
    shown(page)
    assert "Ripe Plums, green" in page.locator("#list .place").first.inner_text()


def test_an_old_answer_never_replaces_a_newer_one(
    page: Any,
    url: str,  # noqa: F811
    demo: server.Demo,  # noqa: F811
) -> None:
    page.goto(url)
    shown(page)
    slow = random.Random(0)
    for backend in demo.backends.values():
        backend.delay = lambda: slow.random() / 5
    click(page, "Add a product")
    history = [3, 4, 5]
    for _ in range(12):
        pick = slow.randrange(3)
        page.locator("#picks button").nth(pick).click()
        history.append(pick)
    want = expected(demo, history[-demo.model.max_history :], hidden=tuple(history))
    assert shown(page) == want
    page.wait_for_timeout(500)
    assert shown(page) == want


def test_a_recording_shows_only_saved_answers(
    page: Any,
    tmp_path: Path,
    demo: server.Demo,  # noqa: F811
) -> None:
    for file, _ in server.FILES.values():
        shutil.copy(file, tmp_path)
    record.save(tmp_path / "recorded", record.record(demo, 2, "a test"))
    handler = partial(SimpleHTTPRequestHandler, directory=str(tmp_path))
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as http:
        threading.Thread(target=http.serve_forever).start()
        try:
            page.goto(f"http://127.0.0.1:{http.server_address[1]}")
            assert shown(page) == expected(demo, [3, 4, 5])
            assert "recorded" in page.locator("#badge").inner_text()
            click(page, "Leave out: Fruit 4")
            assert shown(page) == expected(demo, [3, 5], hidden=(4,))
            click(page, "Add a product")
            picks = page.locator("#picks button")
            assert not picks.first.is_enabled()  # no saved answer for this shelf and one more
            click(page, "Edit")
            click(page, "Clear")
            picks.nth(1).click()
            picks.nth(0).click()
            assert shown(page) == expected(demo, [1, 0])
            assert not picks.first.is_enabled()  # two picks were recorded
        finally:
            http.shutdown()
