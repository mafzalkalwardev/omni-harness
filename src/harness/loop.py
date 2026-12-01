"""Main async ReAct/tool-execution loop orchestrating Kimi, Playwright, OpenCode, and SQLite."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from harness.config import Settings
from harness.kimi_client import KimiClient
from harness.memory import MemoryStore
from harness.tools import READ_ONLY_TOOLS, ToolRegistry

DEFAULT_SYSTEM_PROMPT = (
    "You are Omni-Harness, an autonomous agent. Solve the task with tools, then report facts.\n"
    "Local: run_bash, read_file, write_file, edit_file, search_files, list_dir, http_request.\n"
    "Browser: browser_navigate, browser_interact, browser_screenshot, browser_eval_js.\n"
    "Coding delegate: opencode_delegate. MCP tools are named mcp__*.\n"
    "Plan with todo_write. Save facts with memory_save and recall them with memory_search.\n"
    "For several independent lookups, call spawn_workers. Track rows with tracker_upsert "
    "and tracker_query. Load a procedure with load_playbook. "
    "Record checks with record_acceptance. Queue a later run with schedule_task.\n"
    "The run journal is written automatically; inspect_journal summarizes it.\n"
    "Destructive shell commands and form submissions wait for approval. "
    "Verify edits before you say the task is done."
)

WORKER_SYSTEM_PROMPT = (
    "You are a read-only Omni worker. Use read_file, list_dir, and search_files only. "
    "Return a short factual report. Do not claim that you edited files."
)


LoopEventKind = Literal[
    "thinking",
    "token",
    "tool_call",
    "tool_result",
    "compaction",
    "checkpoint",
    "final",
    "error",
]


class LoopEvent(BaseModel):
    """Structured event emitted during agent execution for UI/logging hooks."""

    step: int
    kind: LoopEventKind
    data: dict[str, Any] = Field(default_factory=dict)


class AgentRunResult(BaseModel):
    """Summary returned when `AgentLoop.run()` finishes a task."""

    session_id: str
    final_answer: str
    steps: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    compactions: int = 0
    reached_max_iterations: bool = False
    stop_reason: Literal["completed", "max_iterations", "budget_exceeded", "cost_exceeded"] = (
        "completed"
    )


class AgentLoop:
    """Async ReAct tool-execution loop with context compaction and SQLite checkpointing."""

    def __init__(
        self,
        settings: Settings,
        kimi: KimiClient,
        tools: ToolRegistry,
        memory: MemoryStore,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        on_event: Callable[[LoopEvent], None] | None = None,
    ) -> None:
        self.settings = settings
        self.kimi = kimi
        self.tools = tools
        self.memory = memory
        self.system_prompt = system_prompt
        self.on_event = on_event
        self._journal_path: Path | None = None
        self._budget_baseline = 0
        self._cost_baseline = 0.0

    def _emit(self, step: int, kind: LoopEventKind, **data: Any) -> None:
        if self.on_event is not None:
            self.on_event(LoopEvent(step=step, kind=kind, data=data))
        self._append_journal(step, kind, data)

    def _append_journal(self, step: int, kind: str, data: dict[str, Any]) -> None:
        if self._journal_path is None or kind == "token":
            return
        try:
            self._journal_path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps({"step": step, "kind": kind, "data": data}, default=str)
            with self._journal_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            return

    async def _resume_orphan_tool_calls(
        self, session_id: str, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Finish tool calls that were saved but never got a result, such as a killed approval."""
        idx = len(messages) - 1
        while idx >= 0 and messages[idx].get("role") == "tool":
            idx -= 1
        if idx < 0 or messages[idx].get("role") != "assistant":
            return messages
        tool_calls = messages[idx].get("tool_calls") or []
        if not tool_calls:
            return messages
        answered = {
            msg.get("tool_call_id") for msg in messages[idx + 1 :] if msg.get("role") == "tool"
        }
        for tc in tool_calls:
            tc_id = str(tc.get("id") or "")
            if not tc_id or tc_id in answered:
                continue
            function = tc.get("function") or {}
            name = str(function.get("name") or "")
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError as exc:
                raw_result = json.dumps({"error": f"Invalid tool JSON arguments: {exc}"})
            else:
                if not isinstance(arguments, dict):
                    arguments = {}
                self.tools.approval_gate.tool_call_id = tc_id
                raw_result = await self.tools.execute(name, arguments)
            tool_msg = {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": name,
                "content": self.compact_tool_output(
                    raw_result, self.settings.tool_output_max_chars
                ),
            }
            messages.append(tool_msg)
            await self.memory.append_message(session_id, tool_msg)
        return messages

    async def _run_worker(self, task: str) -> str:
        """Run one read-only sub-agent and return its report."""
        child_tools = ToolRegistry(
            workspace_dir=self.settings.resolved_workspace_dir(),
            approval_gate=self.tools.approval_gate,
        )
        child_tools.restrict_to(READ_ONLY_TOOLS)
        child_budget = 0
        if self.settings.max_total_tokens:
            spent = (
                self.kimi.usage.prompt_tokens + self.kimi.usage.completion_tokens
            ) - self._budget_baseline
            child_budget = self.settings.max_total_tokens - spent
            if child_budget <= 0:
                return "Stopped: token budget already used."
        if self.settings.max_cost_usd:
            spent_cost = self.kimi.usage.cost_usd - self._cost_baseline
            if spent_cost >= self.settings.max_cost_usd:
                return "Stopped: cost budget already used."
        child_settings = self.settings.model_copy(
            update={
                "max_iterations": self.settings.worker_max_steps,
                "max_total_tokens": child_budget,
            }
        )
        child_memory = MemoryStore(":memory:")
        try:
            child = AgentLoop(
                settings=child_settings,
                kimi=self.kimi,
                tools=child_tools,
                memory=child_memory,
                system_prompt=WORKER_SYSTEM_PROMPT,
            )
            result = await child.run(task, stream=False)
            return result.final_answer or "(worker returned no text)"
        finally:
            await child_memory.close()

    @staticmethod
    def compact_tool_output(output: str, max_chars: int) -> str:
        """Truncate oversized tool output while preserving head and tail context."""
        if len(output) <= max_chars:
            return output
        head_len = int(max_chars * 0.6)
        tail_len = max(100, int(max_chars * 0.3))
        omitted = len(output) - head_len - tail_len
        return (
            f"{output[:head_len]}\n\n"
            f"...[compacted {omitted} chars from {len(output)} total chars]...\n\n"
            f"{output[-tail_len:]}"
        )

    @staticmethod
    def _fallback_compaction_summary(dropped_messages: list[dict[str, Any]]) -> str:
        bullets: list[str] = []
        for msg in dropped_messages:
            role = msg.get("role", "unknown")
            content = (msg.get("content") or "").strip().replace("\n", " ")
            if len(content) > 160:
                content = content[:160] + "..."
            if role == "assistant" and msg.get("tool_calls"):
                names = [tc.get("function", {}).get("name", "tool") for tc in msg["tool_calls"]]
                bullets.append(f"- assistant called {', '.join(names)}")
            elif content:
                bullets.append(f"- {role}: {content}")
        return "\n".join(bullets[-15:]) or "Prior turns compacted."

    async def maybe_compact_history(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        step: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Compact older conversation turns when message count exceeds threshold."""
        threshold = self.settings.compaction_message_threshold
        keep_tail = 6
        if len(messages) <= threshold or len(messages) <= keep_tail + 2:
            return messages, False

        system_msg = messages[0]
        middle = messages[1:-keep_tail]
        tail = messages[-keep_tail:]

        # Keep tool_calls and matching tool responses aligned at the cut boundary.
        while tail and tail[0].get("role") == "tool" and middle:
            tail.insert(0, middle.pop())
        if not middle:
            return messages, False

        summary_text = self._fallback_compaction_summary(middle)
        summary_msg = {
            "role": "system",
            "content": (
                f"[Context Compaction Summary of {len(middle)} earlier messages]\n{summary_text}"
            ),
        }
        compacted = [system_msg, summary_msg, *tail]
        await self.memory.replace_messages(session_id, compacted)
        self._emit(step, "compaction", dropped=len(middle), remaining=len(compacted))
        return compacted, True

    async def run(
        self,
        task: str,
        session_id: str | None = None,
        stream: bool = False,
    ) -> AgentRunResult:
        """Execute the ReAct loop for a user task until completion or max iterations."""
        await self.memory.initialize()
        sid = await self.memory.create_session(title=task[:80] or "Task", session_id=session_id)
        messages = await self.memory.get_messages(sid)

        if not messages:
            sys_msg = {"role": "system", "content": self.system_prompt}
            messages.append(sys_msg)
            await self.memory.append_message(sid, sys_msg)

        openai_tools = self.tools.to_openai_tools()
        compactions = 0
        final_answer = ""
        reached_max = False
        steps_executed = 0
        stop_reason: Literal["completed", "max_iterations", "budget_exceeded", "cost_exceeded"] = (
            "completed"
        )

        start_prompt_tokens = self.kimi.usage.prompt_tokens
        start_completion_tokens = self.kimi.usage.completion_tokens
        self._budget_baseline = start_prompt_tokens + start_completion_tokens
        self._cost_baseline = self.kimi.usage.cost_usd
        self.tools.session_id = sid
        self.tools.approval_gate.session_id = sid
        self.tools.approval_gate.memory = self.memory
        self.tools.bind_workers(self._run_worker, concurrency=self.settings.worker_concurrency)
        self._journal_path = self.settings.artifacts_dir / "runs" / f"{sid}.jsonl"
        messages = await self._resume_orphan_tool_calls(sid, messages)
        user_msg = {"role": "user", "content": task}
        messages.append(user_msg)
        await self.memory.append_message(sid, user_msg)

        for step in range(1, self.settings.max_iterations + 1):
            spent_tokens = (
                self.kimi.usage.prompt_tokens
                + self.kimi.usage.completion_tokens
                - self._budget_baseline
            )
            if self.settings.max_total_tokens and spent_tokens >= self.settings.max_total_tokens:
                stop_reason = "budget_exceeded"
                final_answer = (
                    f"Stopped: token budget of {self.settings.max_total_tokens} "
                    f"reached after {spent_tokens} tokens."
                )
                await self.memory.save_checkpoint(
                    sid,
                    step=max(step - 1, 0),
                    state={"status": "budget_exceeded", "message_count": len(messages)},
                    summary=final_answer,
                )
                self._emit(step, "final", content=final_answer, stop_reason=stop_reason)
                break
            spent_cost = self.kimi.usage.cost_usd - self._cost_baseline
            if self.settings.max_cost_usd and spent_cost >= self.settings.max_cost_usd:
                stop_reason = "cost_exceeded"
                final_answer = (
                    f"Stopped: cost budget of ${self.settings.max_cost_usd:.4f} "
                    f"reached after ${spent_cost:.4f}."
                )
                await self.memory.save_checkpoint(
                    sid,
                    step=max(step - 1, 0),
                    state={"status": "cost_exceeded", "message_count": len(messages)},
                    summary=final_answer,
                )
                self._emit(step, "final", content=final_answer, stop_reason=stop_reason)
                break

            steps_executed = step
            messages, did_compact = await self.maybe_compact_history(sid, messages, step)
            if did_compact:
                compactions += 1

            self._emit(step, "thinking", model=self.kimi.model)

            if stream:
                response = await self.kimi.stream_chat(
                    messages=messages,
                    tools=openai_tools,
                    on_token=lambda tok, s=step: self._emit(s, "token", text=tok),
                )
            else:
                response = await self.kimi.chat(messages=messages, tools=openai_tools)

            await self.memory.record_usage(sid, response.prompt_tokens, response.completion_tokens)

            assistant_msg = response.to_assistant_message()
            messages.append(assistant_msg)
            await self.memory.append_message(sid, assistant_msg)

            if not response.tool_calls:
                final_answer = response.content
                await self.memory.save_checkpoint(
                    sid,
                    step=step,
                    state={"status": "completed", "message_count": len(messages)},
                    summary=final_answer[:240],
                )
                self._emit(step, "checkpoint", status="completed")
                self._emit(step, "final", content=final_answer)
                break

            for tc in response.tool_calls:
                try:
                    parsed_args = tc.parsed_arguments()
                except Exception as exc:
                    parsed_args = {}
                    raw_result = json.dumps({"error": f"Invalid tool JSON arguments: {exc}"})
                else:
                    self._emit(step, "tool_call", name=tc.name, arguments=parsed_args)
                    self.tools.approval_gate.tool_call_id = tc.id
                    raw_result = await self.tools.execute(tc.name, parsed_args)

                compact_result = self.compact_tool_output(
                    raw_result, self.settings.tool_output_max_chars
                )
                self._emit(step, "tool_result", name=tc.name, output=compact_result)

                tool_msg = {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": compact_result,
                }
                messages.append(tool_msg)
                await self.memory.append_message(sid, tool_msg)

            await self.memory.save_checkpoint(
                sid,
                step=step,
                state={
                    "status": "in_progress",
                    "tools": [tc.name for tc in response.tool_calls],
                    "message_count": len(messages),
                },
                summary=f"Executed {', '.join(tc.name for tc in response.tool_calls)}",
            )
            self._emit(step, "checkpoint", status="in_progress")
        else:
            reached_max = True
            stop_reason = "max_iterations"
            final_answer = (
                f"Reached maximum iteration limit ({self.settings.max_iterations}) "
                "before completing the task."
            )
            await self.memory.save_checkpoint(
                sid,
                step=self.settings.max_iterations,
                state={"status": "max_iterations", "message_count": len(messages)},
                summary=final_answer,
            )
            self._emit(self.settings.max_iterations, "final", content=final_answer)

        prompt_delta = self.kimi.usage.prompt_tokens - start_prompt_tokens
        completion_delta = self.kimi.usage.completion_tokens - start_completion_tokens
        return AgentRunResult(
            session_id=sid,
            final_answer=final_answer,
            steps=steps_executed,
            prompt_tokens=prompt_delta,
            completion_tokens=completion_delta,
            total_tokens=prompt_delta + completion_delta,
            compactions=compactions,
            reached_max_iterations=reached_max,
            stop_reason=stop_reason,
        )
