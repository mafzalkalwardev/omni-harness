"""Offline unit tests for `OpenCodeBridge` using `httpx.MockTransport`."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from harness.config import Settings
from harness.opencode_bridge import (
    OpenCodeAPIError,
    OpenCodeBridge,
    OpenCodeConnectionError,
)


def _settings(password: str = "") -> Settings:
    return Settings(
        opencode_server_url="http://127.0.0.1:4096",
        opencode_server_password=password,
    )


async def test_health_check_primary_and_fallback() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/global/health":
            return httpx.Response(404, json={"error": "not found"})
        if request.url.path == "/health":
            return httpx.Response(200, json={"healthy": True, "version": "1.0.0"})
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    async with OpenCodeBridge(_settings(), transport=transport) as bridge:
        result = await bridge.health_check()

    assert result == {"healthy": True, "version": "1.0.0"}
    assert calls == ["/global/health", "/health"]


async def test_delegate_task_sends_auth_and_collects_diffs() -> None:
    seen_auth: str | None = None
    deleted_sessions: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_auth
        seen_auth = request.headers.get("authorization")

        if request.method == "POST" and request.url.path == "/session":
            body = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json={"id": "sess-123", "title": body.get("title", "")})

        if request.method == "POST" and request.url.path == "/session/sess-123/message":
            body = json.loads(request.content.decode("utf-8"))
            assert body["parts"][0]["text"] == "Refactor utils.py"
            return httpx.Response(
                200,
                json={
                    "info": {"id": "msg-1"},
                    "parts": [
                        {"type": "step-start"},
                        {"type": "text", "text": "Updated helper functions in utils.py."},
                    ],
                },
            )

        if request.method == "GET" and request.url.path == "/session/sess-123/diff":
            return httpx.Response(
                200,
                json=[
                    {
                        "file": "src/utils.py",
                        "additions": 12,
                        "deletions": 4,
                        "diff": "@@ -1,4 +1,12 @@",
                    }
                ],
            )

        if request.method == "DELETE" and request.url.path == "/session/sess-123":
            deleted_sessions.append("sess-123")
            return httpx.Response(200, json=True)

        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with OpenCodeBridge(_settings(password="topsecret"), transport=transport) as bridge:
        result = await bridge.delegate_task("Refactor utils.py", title="Refactor", cleanup=True)

    expected_token = base64.b64encode(b"opencode:topsecret").decode("ascii")
    assert seen_auth == f"Basic {expected_token}"
    assert result.session_id == "sess-123"
    assert result.response_text == "Updated helper functions in utils.py."
    assert len(result.diffs) == 1
    assert result.diffs[0].file == "src/utils.py"
    assert result.diffs[0].additions == 12
    assert deleted_sessions == ["sess-123"]


async def test_health_check_follows_html_ui_to_api_route() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/global/health":
            return httpx.Response(200, content=b"<!doctype html><html></html>")
        if request.url.path == "/api/global/health":
            return httpx.Response(200, json={"healthy": True, "version": "1.2.0"})
        return httpx.Response(500)

    transport = httpx.MockTransport(handler)
    async with OpenCodeBridge(_settings(), transport=transport) as bridge:
        result = await bridge.health_check()

    assert result == {"healthy": True, "version": "1.2.0"}
    assert calls == ["/global/health", "/api/global/health"]


async def test_request_handles_empty_and_non_json_bodies() -> None:
    def empty_health(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/global/health":
            return httpx.Response(200, content=b"")
        return httpx.Response(500, text="unexpected")

    transport = httpx.MockTransport(empty_health)
    async with OpenCodeBridge(_settings(), transport=transport) as bridge:
        assert await bridge.health_check() == {"status": "ok"}

    def plain_text(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json")

    transport = httpx.MockTransport(plain_text)
    async with OpenCodeBridge(_settings(), transport=transport) as bridge:
        result = await bridge._request("GET", "/global/health")

    assert result == {"status": "ok", "raw": "not-json"}


async def test_api_and_connection_errors() -> None:
    def error_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/session":
            return httpx.Response(500, text="internal failure")
        raise httpx.ConnectError("connection refused", request=request)

    transport = httpx.MockTransport(error_handler)
    async with OpenCodeBridge(_settings(), transport=transport) as bridge:
        with pytest.raises(OpenCodeAPIError) as api_exc:
            await bridge.create_session("fail")
        assert api_exc.value.status_code == 500

        with pytest.raises(OpenCodeConnectionError):
            await bridge.list_sessions()
