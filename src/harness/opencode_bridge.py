"""Async HTTP bridge to the OpenCode Server (`opencode serve`) REST API."""

from __future__ import annotations

import contextlib
from typing import Any

import httpx
from pydantic import BaseModel, Field

from harness.config import Settings


class OpenCodeError(Exception):
    """Base exception for OpenCode server communication failures."""


class OpenCodeConnectionError(OpenCodeError):
    """Raised when the OpenCode server is unreachable."""


class OpenCodeAPIError(OpenCodeError):
    """Raised when the OpenCode server returns an error HTTP status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"OpenCode API error ({status_code}): {detail}")
        self.status_code = status_code
        self.detail = detail


class OpenCodeSession(BaseModel):
    """Metadata describing an OpenCode coding session."""

    id: str
    title: str = ""
    directory: str | None = None


class OpenCodeFileDiff(BaseModel):
    """File change summary produced during an OpenCode session."""

    file: str = ""
    additions: int = 0
    deletions: int = 0
    diff: str = ""


class OpenCodeResult(BaseModel):
    """Structured outcome returned by `delegate_task`."""

    session_id: str
    response_text: str
    diffs: list[OpenCodeFileDiff] = Field(default_factory=list)
    raw_message: dict[str, Any] = Field(default_factory=dict)


class OpenCodeBridge:
    """Async httpx client wrapping `opencode serve` REST endpoints."""

    def __init__(
        self,
        settings: Settings,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings
        self.base_url = settings.opencode_server_url.rstrip("/")
        password = settings.opencode_server_password.get_secret_value()
        auth = (settings.opencode_server_username, password) if password else None

        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self.base_url,
            auth=auth,
            timeout=settings.request_timeout_seconds,
            transport=transport,
        )

    async def __aenter__(self) -> OpenCodeBridge:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Close the underlying httpx client if owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = await self._client.request(method, path, **kwargs)
        except httpx.RequestError as exc:
            raise OpenCodeConnectionError(
                f"Failed to reach OpenCode server at {self.base_url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise OpenCodeAPIError(response.status_code, response.text)

        if not response.content:
            return {"status": "ok"}
        try:
            return response.json()
        except ValueError:
            return {"status": "ok", "raw": response.text}

    @staticmethod
    def _is_html_document(data: Any) -> bool:
        """True when a decoded payload is the OpenCode web UI rather than JSON."""
        if not isinstance(data, dict):
            return False
        raw = data.get("raw")
        if not isinstance(raw, str):
            return False
        stripped = raw.lstrip().lower()
        return stripped.startswith("<!doctype html") or stripped.startswith("<html")

    async def health_check(self) -> dict[str, Any]:
        """Verify OpenCode server health (`/global/health` with `/health` fallback)."""
        try:
            data = await self._request("GET", "/global/health")
        except OpenCodeAPIError as exc:
            if exc.status_code != 404:
                raise
            data = await self._request("GET", "/health")

        # Newer `opencode serve` builds mount the API under `/api` and return
        # the web UI for `/global/health`. Follow that to the JSON health route
        # so an auth failure is reported instead of treated as a healthy page.
        if self._is_html_document(data):
            data = await self._request("GET", "/api/global/health")
        return data if isinstance(data, dict) else {"healthy": True, "raw": data}

    async def create_session(self, title: str | None = None) -> OpenCodeSession:
        """Create a new OpenCode session."""
        payload = {"title": title} if title else {}
        data = await self._request("POST", "/session", json=payload)
        return OpenCodeSession(
            id=str(data["id"]),
            title=str(data.get("title", title or "")),
            directory=data.get("directory"),
        )

    async def list_sessions(self) -> list[OpenCodeSession]:
        """List existing OpenCode sessions."""
        data = await self._request("GET", "/session")
        if not isinstance(data, list):
            return []
        return [
            OpenCodeSession(
                id=str(item["id"]),
                title=str(item.get("title", "")),
                directory=item.get("directory"),
            )
            for item in data
        ]

    async def send_message(
        self,
        session_id: str,
        prompt: str,
        model: dict[str, str] | None = None,
        agent: str | None = None,
    ) -> dict[str, Any]:
        """Send a coding/terminal task prompt to an active OpenCode session."""
        body: dict[str, Any] = {
            "parts": [{"type": "text", "text": prompt}],
        }
        if model is not None:
            body["model"] = model
        if agent is not None:
            body["agent"] = agent

        data = await self._request("POST", f"/session/{session_id}/message", json=body)
        return data if isinstance(data, dict) else {"parts": [], "raw": data}

    async def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Retrieve message history for an OpenCode session."""
        data = await self._request("GET", f"/session/{session_id}/message")
        return data if isinstance(data, list) else []

    async def get_diff(self, session_id: str) -> list[OpenCodeFileDiff]:
        """Fetch file diffs produced in the given OpenCode session."""
        data = await self._request("GET", f"/session/{session_id}/diff")
        if not isinstance(data, list):
            return []
        diffs: list[OpenCodeFileDiff] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            diffs.append(
                OpenCodeFileDiff(
                    file=str(item.get("file") or item.get("path") or ""),
                    additions=int(item.get("additions", 0) or 0),
                    deletions=int(item.get("deletions", 0) or 0),
                    diff=str(item.get("diff") or item.get("patch") or ""),
                )
            )
        return diffs

    async def abort_session(self, session_id: str) -> bool:
        """Abort a running OpenCode session."""
        data = await self._request("POST", f"/session/{session_id}/abort")
        return bool(data) if data is not None else True

    async def delete_session(self, session_id: str) -> bool:
        """Delete an OpenCode session."""
        data = await self._request("DELETE", f"/session/{session_id}")
        return bool(data) if data is not None else True

    @staticmethod
    def extract_response_text(message_payload: dict[str, Any]) -> str:
        """Extract human-readable text from an OpenCode message response payload."""
        parts = message_payload.get("parts") or []
        text_chunks: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and part.get("text"):
                text_chunks.append(str(part["text"]))
        if text_chunks:
            return "\n".join(text_chunks).strip()
        if isinstance(message_payload.get("content"), str):
            return message_payload["content"]
        return ""

    async def delegate_task(
        self,
        prompt: str,
        title: str | None = None,
        cleanup: bool = False,
    ) -> OpenCodeResult:
        """Create a session, run a multi-file coding/terminal task, and collect diffs."""
        session = await self.create_session(title=title or "Omni-Harness Delegation")
        try:
            raw_msg = await self.send_message(session.id, prompt)
            diffs = await self.get_diff(session.id)
            response_text = self.extract_response_text(raw_msg)
            return OpenCodeResult(
                session_id=session.id,
                response_text=response_text,
                diffs=diffs,
                raw_message=raw_msg,
            )
        finally:
            if cleanup:
                with contextlib.suppress(OpenCodeError):
                    await self.delete_session(session.id)
