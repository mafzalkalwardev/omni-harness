"""Tests for budgets, journals, workers, tracker, memory, and model fallback."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
from openai import APIStatusError

from harness.config import Settings
from harness.kimi_client import KimiClient, model_unavailable
from harness.loop import AgentLoop
from harness.memory import MemoryStore
from harness.tools import ApprovalGate, ToolRegistry, summarize_journal


def _completion(
    content: str = "",
    tool_calls: list[tuple[str, str, dict[str, Any]]] | None = None,
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
) -> Any:
    calls = [
        SimpleNamespace(
            id=tc_id,
            function=SimpleNamespace(name=name, arguments=json.dumps(args)),
        )
        for tc_id, name, args in (tool_calls or [])
    ]
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="tool_calls" if calls else "stop",
                message=SimpleNamespace(content=content, tool_calls=calls),
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


class _Completions:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self._responses.pop(0)


class _Client:
    def __init__(self, responses: list[Any]) -> None:
        self.chat = SimpleNamespace(completions=_Completions(responses))

    async def close(self) -> None:
        return None


def _status_error(status_code: int, message: str) -> APIStatusError:
    request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    response = httpx.Response(status_code, request=request, json={"error": {"message": message}})
    return APIStatusError(message, response=response, body=None)


def test_model_unavailable_flags_missing_models() -> None:
    assert model_unavailable(_status_error(404, "No endpoints for model"))
    assert model_unavailable(_status_error(400, "model not found"))
    assert not model_unavailable(_status_error(400, "invalid json"))


async def test_client_switches_to_fallback_model(tmp_path: Path) -> None:
    class _Flaky:
        def __init__(self) -> None:
            self.models: list[str] = []

        async def create(self, **kwargs: Any) -> Any:
            self.models.append(kwargs["model"])
            if kwargs["model"] == "missing-model":
                raise _status_error(404, "model not found")
            return _completion(content="fallback ok")

    flaky = _Flaky()
    settings = Settings(
        workspace_dir=tmp_path,
        kimi_model="missing-model",
        kimi_fallback_models="openrouter/free",
        harness_db_path=tmp_path / "state.db",
    )
    kimi = KimiClient(settings, client=SimpleNamespace(chat=SimpleNamespace(completions=flaky)))  # type: ignore[arg-type]
    result = await kimi.chat([{"role": "user", "content": "hi"}])
    assert result.content == "fallback ok"
    assert flaky.models == ["missing-model", "openrouter/free"]
    assert kimi.model == "openrouter/free"


async def test_budget_stops_before_the_next_model_call(tmp_path: Path) -> None:
    settings = Settings(
        workspace_dir=tmp_path,
        harness_db_path=tmp_path / "state.db",
        artifacts_dir=tmp_path / "artifacts",
        max_total_tokens=30,
        require_approval=False,
    )
    client = _Client(
        [
            _completion(
                tool_calls=[("tc", "list_dir", {"path": "."})],
                prompt_tokens=20,
                completion_tokens=20,
            ),
            _completion(content="should not run"),
        ]
    )
    kimi = KimiClient(settings, client=client)  # type: ignore[arg-type]
    registry = ToolRegistry(workspace_dir=tmp_path, memory=MemoryStore(settings.harness_db_path))
    async with MemoryStore(settings.harness_db_path) as memory:
        registry.memory = memory
        loop = AgentLoop(settings=settings, kimi=kimi, tools=registry, memory=memory)
        result = await loop.run("Look around.", session_id="budget-sess")

    assert result.stop_reason == "budget_exceeded"
    assert result.steps == 1
    assert len(client.chat.completions.calls) == 1
    journal = summarize_journal(tmp_path / "artifacts" / "runs" / "budget-sess.jsonl")
    assert journal["entries"] > 0
    assert "tool_call" in journal["kinds"]


async def test_memory_tracker_playbook_and_workers(tmp_path: Path) -> None:
    async with MemoryStore(tmp_path / "state.db") as memory:
        registry = ToolRegistry(
            workspace_dir=tmp_path,
            memory=memory,
            artifacts_dir=tmp_path / "artifacts",
        )
        registry.session_id = "sess-1"

        saved = json.loads(
            await registry.execute("memory_save", {"topic": "port", "content": "the app uses 4096"})
        )
        assert saved["saved"] is True
        found = json.loads(await registry.execute("memory_search", {"query": "4096"}))
        assert found["matches"][0]["topic"] == "port"

        todos = json.loads(
            await registry.execute(
                "todo_write",
                {
                    "todos": [
                        {"id": "1", "content": "survey repo", "status": "done"},
                        {"id": "2", "content": "run tests", "status": "pending"},
                    ]
                },
            )
        )
        assert [item["id"] for item in todos["todos"]] == ["1", "2"]

        await registry.execute(
            "tracker_upsert",
            {"table": "files", "key": "cli.py", "data": {"owner": "worker-a"}},
        )
        rows = json.loads(await registry.execute("tracker_query", {"table": "files"}))
        assert rows["rows"][0]["data"]["owner"] == "worker-a"

        playbook = json.loads(await registry.execute("load_playbook", {"name": "repo-survey"}))
        assert "list_dir" in playbook["steps"]
        (tmp_path / "playbooks").mkdir()
        (tmp_path / "playbooks" / "repo-survey.md").write_text("custom steps", encoding="utf-8")
        custom = json.loads(await registry.execute("load_playbook", {"name": "repo-survey"}))
        assert custom["steps"] == "custom steps"

        acceptance = json.loads(
            await registry.execute(
                "record_acceptance",
                {"statement": "tests passed", "passed": True},
            )
        )
        assert acceptance["passed"] is True

        async def _worker(task: str) -> str:
            return f"report:{task}"

        registry.bind_workers(_worker, concurrency=2)
        reports = json.loads(await registry.execute("spawn_workers", {"tasks": ["alpha", "beta"]}))
        assert [item["report"] for item in reports["workers"]] == ["report:alpha", "report:beta"]


async def test_spawn_workers_from_the_loop(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello from disk", encoding="utf-8")
    settings = Settings(
        workspace_dir=tmp_path,
        harness_db_path=tmp_path / "state.db",
        artifacts_dir=tmp_path / "artifacts",
        worker_max_steps=2,
        require_approval=False,
    )
    client = _Client(
        [
            _completion(
                tool_calls=[
                    ("w1", "spawn_workers", {"tasks": ["Read note.txt and quote it."]}),
                ]
            ),
            _completion(
                tool_calls=[("r1", "read_file", {"path": "note.txt"})],
            ),
            _completion(content="note.txt says hello from disk"),
            _completion(content="Worker quoted hello from disk."),
        ]
    )
    kimi = KimiClient(settings, client=client)  # type: ignore[arg-type]
    async with MemoryStore(settings.harness_db_path) as memory:
        registry = ToolRegistry(workspace_dir=tmp_path, memory=memory)
        loop = AgentLoop(settings=settings, kimi=kimi, tools=registry, memory=memory)
        result = await loop.run("Fan out the file read.", session_id="fanout")

    assert result.stop_reason == "completed"
    assert "hello from disk" in result.final_answer
    assert len(client.chat.completions.calls) == 4


async def test_cost_budget_stops_the_next_call(tmp_path: Path) -> None:
    settings = Settings(
        workspace_dir=tmp_path,
        harness_db_path=tmp_path / "state.db",
        artifacts_dir=tmp_path / "artifacts",
        max_cost_usd=1,
        prompt_usd_per_million=1_000_000,
        completion_usd_per_million=1_000_000,
        require_approval=False,
    )
    client = _Client(
        [
            _completion(
                tool_calls=[("tc", "list_dir", {"path": "."})],
                prompt_tokens=20,
                completion_tokens=20,
            ),
            _completion(content="should not run"),
        ]
    )
    kimi = KimiClient(settings, client=client)  # type: ignore[arg-type]
    async with MemoryStore(settings.harness_db_path) as memory:
        registry = ToolRegistry(workspace_dir=tmp_path, memory=memory)
        loop = AgentLoop(settings=settings, kimi=kimi, tools=registry, memory=memory)
        result = await loop.run("Look around.", session_id="cost-sess")

    assert result.stop_reason == "cost_exceeded"
    assert len(client.chat.completions.calls) == 1


async def test_approval_decision_survives_a_second_request(tmp_path: Path) -> None:
    calls: list[str] = []

    def approve(tool_name: str, reason: str) -> bool:
        calls.append(tool_name)
        return reason == "rm -rf"

    async with MemoryStore(tmp_path / "state.db") as memory:
        gate = ApprovalGate(require_approval=True, callback=approve, memory=memory)
        gate.session_id = "sess"
        gate.tool_call_id = "call-1"
        assert await gate.request_approval("run_bash", "rm -rf") is True
        assert await gate.request_approval("run_bash", "rm -rf") is True
        gate.tool_call_id = "call-2"
        assert await gate.request_approval("run_bash", "other") is False

    assert calls == ["run_bash", "run_bash"]


async def test_schedule_and_orphan_tool_resume(tmp_path: Path) -> None:
    settings = Settings(
        workspace_dir=tmp_path,
        harness_db_path=tmp_path / "state.db",
        artifacts_dir=tmp_path / "artifacts",
        require_approval=False,
    )
    async with MemoryStore(settings.harness_db_path) as memory:
        scheduled = await memory.schedule_task("say hi", 0)
        due = await memory.list_due_schedules()
        assert scheduled["id"] in {item["id"] for item in due}

        sid = await memory.create_session("orphan", session_id="orphan-sess")
        await memory.append_message(sid, {"role": "system", "content": "sys"})
        await memory.append_message(sid, {"role": "user", "content": "list the folder"})
        await memory.append_message(
            sid,
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "tc_orphan",
                        "type": "function",
                        "function": {"name": "list_dir", "arguments": '{"path": "."}'},
                    }
                ],
            },
        )
        client = _Client([_completion(content="The folder is listed.")])
        kimi = KimiClient(settings, client=client)  # type: ignore[arg-type]
        registry = ToolRegistry(workspace_dir=tmp_path, memory=memory)
        loop = AgentLoop(settings=settings, kimi=kimi, tools=registry, memory=memory)
        result = await loop.run("continue", session_id=sid)
        stored = await memory.get_messages(sid)
        assert any(msg.get("tool_call_id") == "tc_orphan" for msg in stored)
        assert result.final_answer == "The folder is listed."
