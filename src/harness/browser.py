"""Async Playwright browser manager with persistent Chromium context and token-efficient tools."""

from __future__ import annotations

import re
import uuid
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from harness.config import Settings

_IGNORED_TAGS = {"script", "style", "noscript", "svg", "template"}
_HEADING_TAGS = {"h1": "#", "h2": "##", "h3": "###", "h4": "####"}
_BLOCK_TAGS = {"p", "div", "section", "article", "li", "tr", "br", "header", "footer"}

_MUTATING_JS_PATTERNS = (
    r"\bfetch\s*\(",
    r"\bXMLHttpRequest\b",
    r"\bnavigator\.sendBeacon\b",
    r"\.submit\s*\(",
    r"\bdocument\.write\s*\(",
    r"\bdocument\.cookie\s*=",
    r"\blocalStorage\.(setItem|removeItem|clear)\s*\(",
    r"\bsessionStorage\.(setItem|removeItem|clear)\s*\(",
)


class _MarkdownDistiller(HTMLParser):
    """Minimal stdlib HTML-to-Markdown distiller stripping noise for LLM context efficiency."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._chunks: list[str] = []
        self._in_link_href: str | None = None
        self._link_text: list[str] = []
        self._in_button = False
        self._button_text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _IGNORED_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return

        attr_map = dict(attrs)
        if tag in _HEADING_TAGS:
            self._chunks.append(f"\n{_HEADING_TAGS[tag]} ")
        elif tag == "li":
            self._chunks.append("\n- ")
        elif tag in _BLOCK_TAGS:
            self._chunks.append("\n")
        elif tag == "a":
            self._in_link_href = attr_map.get("href") or ""
            self._link_text = []
        elif tag == "input":
            input_type = attr_map.get("type") or "text"
            name = attr_map.get("name") or attr_map.get("id") or ""
            placeholder = attr_map.get("placeholder") or ""
            label = name or placeholder or input_type
            self._chunks.append(f" [input:{input_type} {label}] ")
        elif tag == "button":
            self._in_button = True
            self._button_text = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _IGNORED_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return

        if tag == "a" and self._in_link_href is not None:
            label = " ".join("".join(self._link_text).split())
            if label:
                self._chunks.append(f"[{label}]({self._in_link_href}) ")
            self._in_link_href = None
            self._link_text = []
        elif tag == "button" and self._in_button:
            label = " ".join("".join(self._button_text).split())
            if label:
                self._chunks.append(f" [button: {label}] ")
            self._in_button = False
            self._button_text = []
        elif tag in _HEADING_TAGS or tag in _BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        cleaned = " ".join(data.split())
        if not cleaned:
            return
        if self._in_link_href is not None:
            self._link_text.append(cleaned + " ")
        elif self._in_button:
            self._button_text.append(cleaned + " ")
        else:
            self._chunks.append(cleaned + " ")

    def result(self) -> str:
        raw = "".join(self._chunks)
        lines = [line.strip() for line in raw.splitlines()]
        collapsed: list[str] = []
        for line in lines:
            if line:
                collapsed.append(line)
            elif collapsed and collapsed[-1] != "":
                collapsed.append("")
        return "\n".join(collapsed).strip()


def distill_html_to_markdown(html: str, max_chars: int = 8000) -> str:
    """Distill raw HTML into compact, token-efficient Markdown text."""
    parser = _MarkdownDistiller()
    parser.feed(html)
    parser.close()
    text = parser.result()
    if len(text) > max_chars:
        return text[:max_chars] + f"\n\n...[truncated {len(text) - max_chars} chars]"
    return text


class BrowserPageResult(BaseModel):
    """Token-efficient result returned by `browser_navigate`."""

    url: str
    title: str
    content: str
    accessibility_tree: str = ""


class BrowserActionResult(BaseModel):
    """Result returned by `browser_interact`."""

    action: str
    selector: str | None = None
    url: str
    title: str
    status: str = "ok"
    details: dict[str, Any] = Field(default_factory=dict)


class BrowserManager:
    """Manages a persistent Playwright Chromium context and exposes four browser tools."""

    def __init__(
        self,
        settings: Settings,
        page: Any | None = None,
        context: Any | None = None,
    ) -> None:
        self.settings = settings
        self.profile_dir = Path(settings.browser_profile_dir)
        self.artifacts_dir = Path(settings.artifacts_dir)
        self._playwright: Any | None = None
        self._context: Any | None = context
        self._page: Any | None = page
        self._owns_browser = page is None and context is None

    async def __aenter__(self) -> BrowserManager:
        await self.ensure_started()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def ensure_started(self) -> Any:
        """Lazily launch a persistent Chromium context and return the active page."""
        if self._page is not None:
            return self._page

        if self._context is None:
            from playwright.async_api import async_playwright

            self.profile_dir.mkdir(parents=True, exist_ok=True)
            self._playwright = await async_playwright().start()
            self._context = await self._playwright.chromium.launch_persistent_context(
                user_data_dir=str(self.profile_dir),
                headless=self.settings.browser_headless,
            )

        pages = getattr(self._context, "pages", [])
        if pages:
            self._page = pages[0]
        else:
            self._page = await self._context.new_page()
        return self._page

    async def close(self) -> None:
        """Close the Playwright browser context and driver if managed by this instance."""
        if not self._owns_browser:
            return
        if self._context is not None:
            await self._context.close()
            self._context = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None
        self._page = None

    async def _extract_accessibility_snapshot(self, page: Any, max_chars: int = 4000) -> str:
        """Capture a compact accessibility tree via Playwright's ARIA snapshot when supported."""
        try:
            body = page.locator("body")
            if hasattr(body, "aria_snapshot"):
                snap = await body.aria_snapshot()
                if isinstance(snap, str) and snap.strip():
                    if len(snap) > max_chars:
                        return snap[:max_chars] + "\n...[accessibility tree truncated]"
                    return snap.strip()
        except Exception:
            pass
        return ""

    async def browser_navigate(self, url: str) -> BrowserPageResult:
        """Navigate to `url` and return title, final URL, and distilled page content."""
        page = await self.ensure_started()
        await page.goto(url, wait_until="domcontentloaded")
        title = await page.title()
        final_url = page.url
        html = await page.content()
        markdown = distill_html_to_markdown(html, max_chars=8000)
        aria_tree = await self._extract_accessibility_snapshot(page)
        return BrowserPageResult(
            url=final_url,
            title=title,
            content=markdown,
            accessibility_tree=aria_tree,
        )

    async def browser_interact(
        self,
        action: Literal["click", "fill", "press", "scroll"],
        selector: str | None = None,
        text: str | None = None,
    ) -> BrowserActionResult:
        """Perform click, fill, press, or scroll on the current Playwright page."""
        page = await self.ensure_started()

        if action == "click":
            if not selector:
                raise ValueError("'selector' is required for action='click'.")
            await page.locator(selector).first.click()
        elif action == "fill":
            if not selector or text is None:
                raise ValueError("'selector' and 'text' are required for action='fill'.")
            await page.locator(selector).first.fill(text)
        elif action == "press":
            if not text:
                raise ValueError("'text' (key name) is required for action='press'.")
            if selector:
                await page.locator(selector).first.press(text)
            else:
                await page.keyboard.press(text)
        elif action == "scroll":
            direction = (text or "down").strip().lower()
            if direction == "top":
                await page.evaluate("window.scrollTo(0, 0)")
            elif direction == "bottom":
                await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            else:
                delta_y = -600 if direction == "up" else 600
                if direction.lstrip("-").isdigit():
                    delta_y = int(direction)
                await page.mouse.wheel(0, delta_y)
        else:
            raise ValueError(f"Unsupported browser action: {action}")

        return BrowserActionResult(
            action=action,
            selector=selector,
            url=page.url,
            title=await page.title(),
        )

    async def browser_screenshot(self, filename: str | None = None) -> str:
        """Capture a viewport screenshot into `.artifacts/` and return its relative path."""
        page = await self.ensure_started()
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        raw_name = Path(filename).name if filename else f"screenshot_{uuid.uuid4().hex[:8]}.png"
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
        if not safe_name.lower().endswith(".png"):
            safe_name += ".png"
        target = self.artifacts_dir / safe_name
        await page.screenshot(path=str(target), full_page=False)
        return str(target)

    async def browser_eval_js(self, script: str) -> Any:
        """Evaluate read-only JavaScript on the active page and return structured data."""
        for pattern in _MUTATING_JS_PATTERNS:
            if re.search(pattern, script):
                raise ValueError(
                    "browser_eval_js only permits read-only data extraction expressions."
                )
        page = await self.ensure_started()
        return await page.evaluate(script)
