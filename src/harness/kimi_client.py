"""Async OpenAI-compatible client for Moonshot AI's Kimi API."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, RateLimitError
from pydantic import BaseModel, Field

from harness.config import Settings


def response_cost(
    usage: Any, prompt_tokens: int, completion_tokens: int, settings: Settings
) -> float:
    """Return the provider cost, or an estimate from configured per-million rates."""
    raw = getattr(usage, "cost", None)
    if raw is None:
        raw = getattr(usage, "total_cost", None)
    if raw is None:
        extra = getattr(usage, "model_extra", None)
        if isinstance(extra, dict):
            raw = extra.get("cost")
    if raw is not None:
        return float(raw)
    return (prompt_tokens / 1_000_000 * settings.prompt_usd_per_million) + (
        completion_tokens / 1_000_000 * settings.completion_usd_per_million
    )


def model_unavailable(exc: APIStatusError) -> bool:
    """True when another model id might succeed for this API error."""
    if exc.status_code in {402, 404}:
        return True
    return exc.status_code == 400 and "model" in str(exc).lower()


def normalize_openai_base_url(url: str) -> str:
    """Return an OpenAI SDK base URL.

    OpenRouter's host is ``https://openrouter.ai``. The Chat Completions API
    lives at ``/api/v1``, and the OpenAI SDK appends ``/chat/completions`` to
    whatever base it is given, so a bare host is expanded to that path.
    """
    cleaned = url.strip().rstrip("/")
    if cleaned.lower() in {"https://openrouter.ai", "http://openrouter.ai"}:
        return f"{cleaned}/api/v1"
    return cleaned


class TokenUsage(BaseModel):
    """Accumulated token accounting across model turns."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    requests: int = 0
    cost_usd: float = 0.0

    def add(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> None:
        """Add usage metrics from a single completion response."""
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.total_tokens += total_tokens or (prompt_tokens + completion_tokens)
        self.cost_usd += cost_usd
        self.requests += 1


class ToolCallRequest(BaseModel):
    """Normalized tool invocation emitted by Kimi."""

    id: str
    name: str
    arguments: str = "{}"

    def parsed_arguments(self) -> dict[str, Any]:
        """Parse JSON tool arguments into a dictionary."""
        if not self.arguments.strip():
            return {}
        data = json.loads(self.arguments)
        if not isinstance(data, dict):
            raise ValueError(f"Tool arguments for {self.name} must decode to a JSON object.")
        return data

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize back into OpenAI assistant `tool_calls` format."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }


class KimiResponse(BaseModel):
    """Unified response returned by non-streaming and streaming Kimi calls."""

    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_assistant_message(self) -> dict[str, Any]:
        """Convert this response into an OpenAI-compatible assistant message."""
        msg: dict[str, Any] = {
            "role": "assistant",
            "content": self.content or None,
        }
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_openai_dict() for tc in self.tool_calls]
        elif msg["content"] is None:
            msg["content"] = ""
        return msg


class KimiClient:
    """Async client for Moonshot AI Kimi supporting tool calling, streaming, and usage tracking."""

    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        max_retries: int = 3,
    ) -> None:
        self.settings = settings
        self.model = settings.kimi_model
        self.max_retries = max_retries
        self.usage = TokenUsage()
        self._client = client or AsyncOpenAI(
            api_key=settings.moonshot_api_key.get_secret_value() or "missing-key",
            base_url=normalize_openai_base_url(settings.kimi_base_url),
            timeout=settings.request_timeout_seconds,
        )

    async def _call_with_retry(self, fn: Callable[[], Awaitable[Any]]) -> Any:
        """Retry transient Moonshot API connection, rate-limit, and 5xx errors."""
        delay = 1.0
        for attempt in range(self.max_retries):
            try:
                return await fn()
            except (APIConnectionError, RateLimitError):
                if attempt >= self.max_retries - 1:
                    raise
            except APIStatusError as exc:
                if exc.status_code < 500 or attempt >= self.max_retries - 1:
                    raise
            await asyncio.sleep(delay)
            delay *= 2

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()

    async def _create_completion(self, kwargs: dict[str, Any]) -> Any:
        """Call the chat API, switching to a fallback model when the primary is unavailable."""
        models = [self.model]
        for name in self.settings.fallback_models():
            if name not in models:
                models.append(name)
        last_error: APIStatusError | None = None
        for model_name in models:
            kwargs["model"] = model_name
            try:
                result = await self._call_with_retry(
                    lambda: self._client.chat.completions.create(**kwargs)
                )
            except APIStatusError as exc:
                last_error = exc
                if model_unavailable(exc) and model_name != models[-1]:
                    continue
                raise
            self.model = model_name
            return result
        if last_error is not None:
            raise last_error
        raise RuntimeError("No model was configured.")

    def _build_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int | None,
        stream: bool,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": stream,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if stream:
            kwargs["stream_options"] = {"include_usage": True}
        return kwargs

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> KimiResponse:
        """Execute a standard (non-streaming) chat completion request."""
        kwargs = self._build_kwargs(messages, tools, temperature, max_tokens, stream=False)
        completion = await self._create_completion(kwargs)
        choice = completion.choices[0]
        message = choice.message

        tool_calls = [
            ToolCallRequest(
                id=tc.id,
                name=tc.function.name,
                arguments=tc.function.arguments or "{}",
            )
            for tc in (message.tool_calls or [])
        ]

        prompt_tokens = int(getattr(completion.usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(completion.usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(completion.usage, "total_tokens", 0) or 0)
        cost_usd = response_cost(completion.usage, prompt_tokens, completion_tokens, self.settings)
        self.usage.add(prompt_tokens, completion_tokens, total_tokens, cost_usd)

        return KimiResponse(
            content=message.content or "",
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens or (prompt_tokens + completion_tokens),
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> KimiResponse:
        """Stream a chat completion, invoking `on_token` and assembling tool calls."""
        kwargs = self._build_kwargs(messages, tools, temperature, max_tokens, stream=True)
        stream = await self._create_completion(kwargs)

        content_parts: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        last_usage: Any = None

        async for chunk in stream:
            if getattr(chunk, "usage", None) is not None:
                last_usage = chunk.usage
                prompt_tokens = int(getattr(chunk.usage, "prompt_tokens", 0) or 0)
                completion_tokens = int(getattr(chunk.usage, "completion_tokens", 0) or 0)
                total_tokens = int(getattr(chunk.usage, "total_tokens", 0) or 0)

            if not chunk.choices:
                continue

            choice = chunk.choices[0]
            if choice.finish_reason is not None:
                finish_reason = choice.finish_reason

            delta = choice.delta
            if getattr(delta, "content", None):
                text = delta.content
                content_parts.append(text)
                if on_token is not None:
                    on_token(text)

            for tc_delta in getattr(delta, "tool_calls", None) or []:
                idx = int(tc_delta.index)
                buf = tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc_delta.id:
                    buf["id"] = tc_delta.id
                if tc_delta.function:
                    if tc_delta.function.name:
                        buf["name"] += tc_delta.function.name
                    if tc_delta.function.arguments:
                        buf["arguments"] += tc_delta.function.arguments

        tool_calls = [
            ToolCallRequest(
                id=buf["id"] or f"call_{idx}",
                name=buf["name"],
                arguments=buf["arguments"] or "{}",
            )
            for idx, buf in sorted(tool_buffers.items())
        ]

        cost_usd = response_cost(last_usage, prompt_tokens, completion_tokens, self.settings)
        self.usage.add(prompt_tokens, completion_tokens, total_tokens, cost_usd)
        return KimiResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens or (prompt_tokens + completion_tokens),
        )
