"""Offline unit tests for `BrowserManager` and HTML distillation using local fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from harness.browser import BrowserManager, distill_html_to_markdown
from harness.config import Settings

FIXTURE_HTML = Path(__file__).parent / "fixtures" / "sample.html"


class _FakeLocator:
    def __init__(self, page: _FakePage, selector: str) -> None:
        self._page = page
        self._selector = selector

    @property
    def first(self) -> _FakeLocator:
        return self

    async def click(self) -> None:
        self._page.events.append(("click", self._selector))

    async def fill(self, text: str) -> None:
        self._page.events.append(("fill", self._selector, text))

    async def press(self, key: str) -> None:
        self._page.events.append(("press", self._selector, key))

    async def aria_snapshot(self) -> str:
        return '- heading "Welcome to Omni-Harness" [level=1]\n- button "Send Request"'


class _FakeMouse:
    def __init__(self, page: _FakePage) -> None:
        self._page = page

    async def wheel(self, dx: int, dy: int) -> None:
        self._page.events.append(("wheel", dx, dy))


class _FakeKeyboard:
    def __init__(self, page: _FakePage) -> None:
        self._page = page

    async def press(self, key: str) -> None:
        self._page.events.append(("keyboard_press", key))


class _FakePage:
    def __init__(self, html: str) -> None:
        self._html = html
        self.url = "about:blank"
        self._title = "Omni-Harness QA Fixture"
        self.events: list[tuple[Any, ...]] = []
        self.mouse = _FakeMouse(self)
        self.keyboard = _FakeKeyboard(self)

    async def goto(self, url: str, wait_until: str = "domcontentloaded") -> None:
        self.url = url
        self.events.append(("goto", url, wait_until))

    async def title(self) -> str:
        return self._title

    async def content(self) -> str:
        return self._html

    def locator(self, selector: str) -> _FakeLocator:
        return _FakeLocator(self, selector)

    async def screenshot(self, path: str, full_page: bool = False) -> None:
        Path(path).write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
        self.events.append(("screenshot", path, full_page))

    async def evaluate(self, script: str) -> Any:
        self.events.append(("evaluate", script))
        return {"heading": "Welcome to Omni-Harness", "links": 2}


def test_distill_html_strips_scripts_styles_and_svg() -> None:
    html = FIXTURE_HTML.read_text(encoding="utf-8")
    md = distill_html_to_markdown(html, max_chars=4000)

    assert "# Welcome to Omni-Harness" in md
    assert "[Documentation](https://example.com/docs)" in md
    assert "[button: Send Request]" in md
    assert "should-not-appear-in-markdown" not in md
    assert "font-family" not in md
    assert "<svg" not in md


def test_distill_html_truncates_large_pages() -> None:
    big_html = "<p>" + ("hello world " * 200) + "</p>"
    md = distill_html_to_markdown(big_html, max_chars=120)
    assert len(md) < 200
    assert "truncated" in md


async def test_browser_manager_tools_offline(tmp_path: Path) -> None:
    html = FIXTURE_HTML.read_text(encoding="utf-8")
    fake_page = _FakePage(html)
    settings = Settings(
        browser_profile_dir=tmp_path / ".browser_profile",
        artifacts_dir=tmp_path / ".artifacts",
    )
    manager = BrowserManager(settings=settings, page=fake_page)

    nav = await manager.browser_navigate(FIXTURE_HTML.as_uri())
    assert nav.title == "Omni-Harness QA Fixture"
    assert "Welcome to Omni-Harness" in nav.content
    assert 'heading "Welcome to Omni-Harness"' in nav.accessibility_tree

    fill_res = await manager.browser_interact("fill", selector="input[name=email]", text="a@b.com")
    assert fill_res.status == "ok"
    await manager.browser_interact("click", selector="#submit-btn")
    await manager.browser_interact("press", text="Enter")
    await manager.browser_interact("scroll", text="down")

    assert ("fill", "input[name=email]", "a@b.com") in fake_page.events
    assert ("click", "#submit-btn") in fake_page.events
    assert ("keyboard_press", "Enter") in fake_page.events
    assert ("wheel", 0, 600) in fake_page.events

    shot_path = await manager.browser_screenshot("../escape/qa_capture")
    saved = Path(shot_path)
    assert saved.exists()
    assert saved.parent == (tmp_path / ".artifacts")
    assert saved.name == "qa_capture.png"

    eval_out = await manager.browser_eval_js("() => ({ heading: document.title })")
    assert eval_out["heading"] == "Welcome to Omni-Harness"

    with pytest.raises(ValueError, match="read-only"):
        await manager.browser_eval_js("fetch('https://evil.test')")

    with pytest.raises(ValueError, match="read-only"):
        await manager.browser_eval_js("document.querySelector('form').submit()")
