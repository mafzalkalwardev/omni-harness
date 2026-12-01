"""Offline tests for `AgentLoop`, `ToolRegistry`, `ApprovalGate`, `MemoryStore`, and `MCPLoader`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from typer.testing import CliRunner

from harness.cli import app
from harness.config import Settings
from harness.kimi_client import KimiClient
from harness.loop import AgentLoop
from harness.mcp_loader import MCPLoader
from harness.memory import MemoryStore
from harness.tools import ApprovalGate, ToolRegistry


class _FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if kwargs.get("stream"):

            async def _gen() -> Any:
                for chunk in next_item:
                    yield chunk

            return _gen()
        return next_item


class _FakeOpenAI:
    def __init__(self, responses: list[Any]) -> None:
        self.chat = SimpleNamespace(completions=_FakeCompletions(responses))

    async def close(self) -> None:
        return None


def _make_completion(
    content: str = "",
    tool_calls: list[tuple[str, str, dict[str, Any]]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> Any:
    tc_objs = [
        SimpleNamespace(
            id=tc_id,
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for tc_id, name, args in (tool_calls or [])
    ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls" if tc_objs else "stop",
                message=SimpleNamespace(content=content, tool_calls=tc_objs),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


async def test_agent_loop_executes_tools_and_persists_checkpoints(tmp_path: Path) -> None:
    settings = Settings(
        workspace_dir=tmp_path,
        harness_db_path=tmp_path / ".harness_state.db",
        artifacts_dir=tmp_path / "artifacts",
        require_approval=True,
    )
    fake_openai = _FakeOpenAI(
        responses=[
            _make_completion(
                tool_calls=[
                    ("tc_1", "write_file", {"path": "hello.txt", "content": "omni works!"}),
                ],
                prompt_tokens=40,
                completion_tokens=15,
            ),
            _make_completion(
                tool_calls=[("tc_2", "read_file", {"path": "hello.txt"})],
                prompt_tokens=55,
                completion_tokens=10,
            ),
            _make_completion(
                content="Created hello.txt and verified its content.",
                prompt_tokens=70,
                completion_tokens=12,
            ),
        ]
    )

    kimi = KimiClient(settings, client=fake_openai)  # type: ignore[arg-type]
    registry = ToolRegistry(
        workspace_dir=tmp_path,
        approval_gate=ApprovalGate(require_approval=True),
    )

    async with MemoryStore(settings.harness_db_path) as memory:
        loop = AgentLoop(settings=settings, kimi=kimi, tools=registry, memory=memory)
        result = await loop.run("Create hello.txt and verify it.", session_id="test-sess")

        assert result.session_id == "test-sess"
        assert result.steps == 3
        assert result.total_tokens == 40 + 15 + 55 + 10 + 70 + 12
        assert "verified" in result.final_answer
        assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "omni works!"

        checkpoints = await memory.list_checkpoints("test-sess")
        assert len(checkpoints) == 3
        session_row = await memory.get_session("test-sess")
        assert session_row is not None
        assert session_row["prompt_tokens"] == 165


async def test_kimi_streaming_assembles_tokens_and_tool_calls(tmp_path: Path) -> None:
    settings = Settings(workspace_dir=tmp_path)
    chunks = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(content="Hello ", tool_calls=None),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        content="world",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_abc",
                                function=SimpleNamespace(name="list_dir", arguments='{"path":'),
                            )
                        ],
                    ),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments='"."}'),
                            )
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8, total_tokens=28),
        ),
    ]
    fake_openai = _FakeOpenAI(responses=[chunks])
    kimi = KimiClient(settings, client=fake_openai)  # type: ignore[arg-type]

    seen_tokens: list[str] = []
    resp = await kimi.stream_chat(
        messages=[{"role": "user", "content": "hi"}],
        on_token=seen_tokens.append,
    )
    assert "".join(seen_tokens) == "Hello world"
    assert resp.content == "Hello world"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "list_dir"
    assert resp.tool_calls[0].parsed_arguments() == {"path": "."}
    assert resp.total_tokens == 28


async def test_approval_gate_blocks_destructive_commands_and_form_submits(tmp_path: Path) -> None:
    decisions: list[tuple[str, str]] = []

    def deny_callback(tool_name: str, reason: str) -> bool:
        decisions.append((tool_name, reason))
        return False

    class _DummyBrowser:
        async def browser_interact(self, **_: Any) -> Any:
            raise AssertionError("Should not execute when approval is denied")

    gate = ApprovalGate(require_approval=True, callback=deny_callback)
    registry = ToolRegistry(
        workspace_dir=tmp_path,
        approval_gate=gate,
        browser=_DummyBrowser(),  # type: ignore[arg-type]
    )

    bash_out = json.loads(await registry.execute("run_bash", {"command": "rm -rf /tmp/danger"}))
    assert bash_out["blocked"] is True

    browser_out = json.loads(
        await registry.execute(
            "browser_interact", {"action": "click", "selector": "button#submit-order"}
        )
    )
    assert browser_out["blocked"] is True
    assert len(decisions) == 2

    # Non-destructive command executes normally.
    safe_out = json.loads(await registry.execute("run_bash", {"command": 'python -c "print(42)"'}))
    assert safe_out["exit_code"] == 0
    assert safe_out["stdout"].strip() == "42"


async def test_context_compaction_triggers_when_history_exceeds_threshold(tmp_path: Path) -> None:
    settings = Settings(
        workspace_dir=tmp_path,
        harness_db_path=tmp_path / ".harness_state.db",
        compaction_message_threshold=8,
        tool_output_max_chars=500,
    )
    fake_openai = _FakeOpenAI(responses=[_make_completion(content="Done.")])
    kimi = KimiClient(settings, client=fake_openai)  # type: ignore[arg-type]
    registry = ToolRegistry(workspace_dir=tmp_path)

    async with MemoryStore(settings.harness_db_path) as memory:
        sid = await memory.create_session("Compaction test")
        await memory.append_message(sid, {"role": "system", "content": "sys"})
        for idx in range(10):
            await memory.append_message(sid, {"role": "user", "content": f"turn {idx}"})

        loop = AgentLoop(settings=settings, kimi=kimi, tools=registry, memory=memory)
        result = await loop.run("final question", session_id=sid)
        assert result.compactions == 1

        stored = await memory.get_messages(sid)
        assert any("Context Compaction Summary" in (m.get("content") or "") for m in stored)
        assert len(stored) < 12


async def test_mcp_loader_registers_and_invokes_dynamic_tools(tmp_path: Path) -> None:
    class _FakeMCPSession:
        async def list_tools(self) -> Any:
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="echo",
                        description="Echo input text",
                        inputSchema={
                            "type": "object",
                            "properties": {"text": {"type": "string"}},
                            "required": ["text"],
                        },
                    )
                ]
            )

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            return SimpleNamespace(content=[SimpleNamespace(text=f"{name}:{arguments['text']}")])

    registry = ToolRegistry(workspace_dir=tmp_path)
    loader = MCPLoader(tmp_path / "missing.json")
    assert loader.load_config().mcpServers == {}

    registered = await loader.register_session_tools("mock", _FakeMCPSession(), registry)
    assert registered == ["mcp__mock__echo"]
    out = await registry.execute("mcp__mock__echo", {"text": "ping"})
    assert out == "echo:ping"


def test_cli_doctor_runs_cleanly(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MOONSHOT_API_KEY", "")
    runner = CliRunner()
    res = runner.invoke(app, ["doctor"])
    # Exits 1 because MOONSHOT_API_KEY is missing, while rendering the diagnostic table cleanly.
    assert res.exit_code == 1
    assert "Omni-Harness Doctor" in res.stdout
    assert "Moonshot API Key" in res.stdout


def test_cli_without_command_opens_repl(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MOONSHOT_API_KEY", "")
    runner = CliRunner()
    res = runner.invoke(app, [])
    assert res.exit_code == 1
    assert "MOONSHOT_API_KEY" in res.stdout
