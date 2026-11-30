"""Core local tool primitives, Pydantic schemas, and human-in-the-loop approval gate."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, Field

from harness.browser import BrowserManager
from harness.opencode_bridge import OpenCodeBridge, OpenCodeError

ApprovalCallback = Callable[[str, str], Awaitable[bool] | bool]

_DESTRUCTIVE_COMMAND_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\brm\s+-[^\s]*r[^\s]*f|\brm\s+-[^\s]*f[^\s]*r", "recursive force delete (rm -rf)"),
    (r"\bdel\s+/[sq]|\brmdir\s+/s|\bRemove-Item\b.*-Recurse", "recursive Windows delete"),
    (r"\b(mkfs|format)\b", "filesystem format command"),
    (r"\bdd\s+if=", "raw disk write (dd)"),
    (r"\b(shutdown|reboot|poweroff|halt)\b", "system power command"),
    (r"\bgit\s+push\b.*(--force|-f)\b", "force git push"),
    (r"\bgit\s+reset\s+--hard\b", "hard git reset"),
    (r"\bgit\s+clean\s+-[^\s]*f", "force git clean"),
    (r"\bchmod\s+-R\s+777\b", "world-writable recursive chmod"),
    (r"(curl|wget)\b[^|]*\|\s*(sh|bash|zsh|pwsh|powershell)", "piped remote script execution"),
    (r"\b(DROP\s+TABLE|DROP\s+DATABASE|TRUNCATE\s+TABLE)\b", "destructive SQL statement"),
    (r":\(\)\s*\{\s*:\|\:&\s*\}\s*;:", "fork bomb pattern"),
)

_FORM_SUBMIT_SELECTOR_RE = re.compile(
    r"(submit|checkout|purchase|buy|pay|confirm|send|publish|delete|remove|post)",
    re.IGNORECASE,
)


class RunBashArgs(BaseModel):
    """Arguments for executing a shell command."""

    command: str = Field(..., min_length=1, description="Shell command to execute.")
    cwd: str | None = Field(default=None, description="Optional working directory.")
    timeout_seconds: int = Field(
        default=30, ge=1, le=300, description="Command timeout in seconds."
    )


class ReadFileArgs(BaseModel):
    """Arguments for reading a file."""

    path: str = Field(..., min_length=1, description="Path to the file to read.")
    start_line: int | None = Field(default=None, ge=1, description="Optional 1-based start line.")
    end_line: int | None = Field(default=None, ge=1, description="Optional 1-based end line.")


class WriteFileArgs(BaseModel):
    """Arguments for writing or appending to a file."""

    path: str = Field(..., min_length=1, description="Path to the file to write.")
    content: str = Field(..., description="Text content to write.")
    append: bool = Field(default=False, description="Append instead of overwriting.")


class EditFileArgs(BaseModel):
    """Arguments for exact search-and-replace editing of a file."""

    path: str = Field(..., min_length=1, description="Path to the file to edit.")
    target: str = Field(..., min_length=1, description="Exact existing substring to replace.")
    replacement: str = Field(..., description="Replacement text.")


class SearchFilesArgs(BaseModel):
    """Arguments for regex/text search across workspace files."""

    pattern: str = Field(..., min_length=1, description="Regex or substring pattern to search.")
    path: str = Field(default=".", description="Root directory or file to search.")
    glob_pattern: str = Field(default="*", description="Filename glob filter, e.g. '*.py'.")


class HttpRequestArgs(BaseModel):
    """Arguments for sending structured HTTP requests during API testing."""

    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"] = Field(
        default="GET", description="HTTP method."
    )
    url: str = Field(..., min_length=1, description="Target HTTP/HTTPS URL.")
    headers: dict[str, str] = Field(default_factory=dict, description="Optional request headers.")
    json_body: Any = Field(default=None, description="Optional JSON request payload.")
    body: str | None = Field(default=None, description="Optional raw text request body.")
    timeout_seconds: int = Field(default=15, ge=1, le=120, description="Request timeout seconds.")


class ListDirArgs(BaseModel):
    """Arguments for listing directory contents."""

    path: str = Field(default=".", description="Directory path to list.")


class OpenCodeDelegateArgs(BaseModel):
    """Arguments for delegating a coding task to OpenCode Server."""

    prompt: str = Field(..., min_length=1, description="Detailed coding/repository task prompt.")
    title: str | None = Field(default=None, description="Optional OpenCode session title.")


class BrowserNavigateArgs(BaseModel):
    """Arguments for `browser_navigate`."""

    url: str = Field(..., min_length=1, description="Target URL to open.")


class BrowserInteractArgs(BaseModel):
    """Arguments for `browser_interact`."""

    action: Literal["click", "fill", "press", "scroll"] = Field(
        ..., description="Interaction type."
    )
    selector: str | None = Field(default=None, description="CSS/Playwright selector.")
    text: str | None = Field(default=None, description="Text, key name, or scroll direction.")


class BrowserScreenshotArgs(BaseModel):
    """Arguments for `browser_screenshot`."""

    filename: str | None = Field(default=None, description="Optional PNG filename.")


class BrowserEvalJsArgs(BaseModel):
    """Arguments for `browser_eval_js`."""

    script: str = Field(..., min_length=1, description="Read-only JavaScript expression.")


class ApprovalGate:
    """Human-in-the-loop safety gate for destructive commands and external form submissions."""

    def __init__(
        self,
        require_approval: bool = True,
        callback: ApprovalCallback | None = None,
    ) -> None:
        self.require_approval = require_approval
        self.callback = callback

    @staticmethod
    def is_destructive_command(command: str) -> str | None:
        """Return a reason string if `command` matches a destructive pattern, else None."""
        for pattern, reason in _DESTRUCTIVE_COMMAND_PATTERNS:
            if re.search(pattern, command, re.IGNORECASE):
                return reason
        return None

    @staticmethod
    def is_external_form_submission(
        action: str,
        selector: str | None,
        text: str | None,
    ) -> str | None:
        """Return a reason string if a browser interaction looks like a form submission."""
        if action == "click" and selector and _FORM_SUBMIT_SELECTOR_RE.search(selector):
            return f"browser click on form/action element '{selector}'"
        if (
            action == "press"
            and (text or "").strip().lower() == "enter"
            and selector
            and any(k in selector.lower() for k in ("form", "input", "submit", "login"))
        ):
            return f"Enter keypress submitting element '{selector}'"
        return None

    async def request_approval(self, tool_name: str, reason: str) -> bool:
        """Evaluate whether a gated action may proceed."""
        if not self.require_approval:
            return True
        if self.callback is None:
            return False
        decision = self.callback(tool_name, reason)
        if inspect.isawaitable(decision):
            return bool(await decision)
        return bool(decision)


@dataclass
class ToolDefinition:
    """Registered tool metadata, schema, and async executor."""

    name: str
    description: str
    parameters_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], Awaitable[str]]
    args_model: type[BaseModel] | None = None

    def to_openai_schema(self) -> dict[str, Any]:
        """Serialize into OpenAI function-calling tool format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class ToolRegistry:
    """Validates, gates, and dispatches local, browser, OpenCode, and MCP tools."""

    def __init__(
        self,
        workspace_dir: str | Path = ".",
        approval_gate: ApprovalGate | None = None,
        browser: BrowserManager | None = None,
        opencode: OpenCodeBridge | None = None,
    ) -> None:
        self.workspace_dir = Path(workspace_dir).resolve()
        self.approval_gate = approval_gate or ApprovalGate(require_approval=True)
        self.browser = browser
        self.opencode = opencode
        self._tools: dict[str, ToolDefinition] = {}
        self._register_builtin_tools()

    def register_tool(
        self,
        name: str,
        description: str,
        parameters_schema: dict[str, Any],
        handler: Callable[[dict[str, Any]], Awaitable[str]],
        args_model: type[BaseModel] | None = None,
    ) -> None:
        """Register or replace a tool definition in the registry."""
        self._tools[name] = ToolDefinition(
            name=name,
            description=description,
            parameters_schema=parameters_schema,
            handler=handler,
            args_model=args_model,
        )

    def register_pydantic_tool(
        self,
        name: str,
        description: str,
        args_model: type[BaseModel],
        handler: Callable[[BaseModel], Awaitable[str]],
    ) -> None:
        """Register a tool whose inputs are validated by a Pydantic model."""

        async def _wrapped(raw: dict[str, Any]) -> str:
            parsed = args_model.model_validate(raw)
            return await handler(parsed)

        self.register_tool(
            name=name,
            description=description,
            parameters_schema=args_model.model_json_schema(),
            handler=_wrapped,
            args_model=args_model,
        )

    def list_tool_names(self) -> list[str]:
        """Return sorted list of registered tool names."""
        return sorted(self._tools.keys())

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Export all registered tools in OpenAI `tools` payload format."""
        return [tool.to_openai_schema() for tool in self._tools.values()]

    def _resolve_path(self, raw_path: str) -> tuple[Path, bool]:
        candidate = Path(raw_path)
        resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (self.workspace_dir / candidate).resolve()
        )
        try:
            resolved.relative_to(self.workspace_dir)
            in_workspace = True
        except ValueError:
            in_workspace = False
        return resolved, in_workspace

    def _register_builtin_tools(self) -> None:
        self.register_pydantic_tool(
            name="run_bash",
            description=(
                "Execute a shell command in the workspace and return stdout/stderr and exit code."
            ),
            args_model=RunBashArgs,
            handler=self._exec_run_bash,
        )
        self.register_pydantic_tool(
            name="read_file",
            description="Read UTF-8 text from a file, optionally bounded by 1-based line numbers.",
            args_model=ReadFileArgs,
            handler=self._exec_read_file,
        )
        self.register_pydantic_tool(
            name="write_file",
            description="Write or append text content to a file inside the workspace.",
            args_model=WriteFileArgs,
            handler=self._exec_write_file,
        )
        self.register_pydantic_tool(
            name="edit_file",
            description="Perform exact search-and-replace editing on an existing file.",
            args_model=EditFileArgs,
            handler=self._exec_edit_file,
        )
        self.register_pydantic_tool(
            name="search_files",
            description="Search workspace files with a regex pattern and return matching lines.",
            args_model=SearchFilesArgs,
            handler=self._exec_search_files,
        )
        self.register_pydantic_tool(
            name="list_dir",
            description="List files and subdirectories in a directory.",
            args_model=ListDirArgs,
            handler=self._exec_list_dir,
        )
        self.register_pydantic_tool(
            name="http_request",
            description=(
                "Send an HTTP request (GET, POST, PUT, PATCH, DELETE, HEAD) "
                "to inspect or test API endpoints."
            ),
            args_model=HttpRequestArgs,
            handler=self._exec_http_request,
        )

        if self.browser is not None:
            self.register_pydantic_tool(
                name="browser_navigate",
                description=(
                    "Navigate Playwright Chromium to a URL and return title, URL, "
                    "and distilled Markdown/ARIA text."
                ),
                args_model=BrowserNavigateArgs,
                handler=self._exec_browser_navigate,
            )
            self.register_pydantic_tool(
                name="browser_interact",
                description=(
                    "Interact with the active web page using click, fill, press, or scroll."
                ),
                args_model=BrowserInteractArgs,
                handler=self._exec_browser_interact,
            )
            self.register_pydantic_tool(
                name="browser_screenshot",
                description=(
                    "Capture a viewport screenshot to `.artifacts/` "
                    "and return the saved file path."
                ),
                args_model=BrowserScreenshotArgs,
                handler=self._exec_browser_screenshot,
            )
            self.register_pydantic_tool(
                name="browser_eval_js",
                description=(
                    "Run a read-only JavaScript expression in the browser "
                    "to extract structured data."
                ),
                args_model=BrowserEvalJsArgs,
                handler=self._exec_browser_eval_js,
            )

        if self.opencode is not None:
            self.register_pydantic_tool(
                name="opencode_delegate",
                description=(
                    "Delegate complex multi-file software engineering or terminal tasks "
                    "to the OpenCode Server sub-agent."
                ),
                args_model=OpenCodeDelegateArgs,
                handler=self._exec_opencode_delegate,
            )

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool by name with schema validation and error formatting."""
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps({"error": f"Unknown tool: {name}"})
        try:
            return await tool.handler(arguments)
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    async def _exec_run_bash(self, args: BaseModel) -> str:
        assert isinstance(args, RunBashArgs)
        reason = self.approval_gate.is_destructive_command(args.command)
        if reason is not None:
            approved = await self.approval_gate.request_approval(
                "run_bash",
                f"Destructive command detected ({reason}): {args.command}",
            )
            if not approved:
                return json.dumps(
                    {
                        "blocked": True,
                        "reason": f"Approval denied for destructive command ({reason}).",
                    }
                )

        cwd = self.workspace_dir
        if args.cwd:
            resolved_cwd, in_workspace = self._resolve_path(args.cwd)
            if not in_workspace:
                approved = await self.approval_gate.request_approval(
                    "run_bash",
                    f"Run shell command outside workspace ({resolved_cwd}): {args.command}",
                )
                if not approved:
                    return json.dumps(
                        {"blocked": True, "reason": "Approval denied for outside-workspace cwd."}
                    )
            cwd = resolved_cwd

        proc = await asyncio.create_subprocess_shell(
            args.command,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(),
                timeout=args.timeout_seconds,
            )
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return json.dumps(
                {"error": f"Command timed out after {args.timeout_seconds}s", "exit_code": -1}
            )

        return json.dumps(
            {
                "exit_code": proc.returncode,
                "stdout": stdout_b.decode("utf-8", errors="replace"),
                "stderr": stderr_b.decode("utf-8", errors="replace"),
            }
        )

    async def _exec_read_file(self, args: BaseModel) -> str:
        assert isinstance(args, ReadFileArgs)
        path, in_workspace = self._resolve_path(args.path)
        if not in_workspace:
            approved = await self.approval_gate.request_approval(
                "read_file", f"Read file outside workspace: {path}"
            )
            if not approved:
                return json.dumps({"blocked": True, "reason": "Approval denied for external read."})

        if not path.is_file():
            return json.dumps({"error": f"File not found: {args.path}"})

        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = (args.start_line - 1) if args.start_line else 0
        end = args.end_line if args.end_line else len(lines)
        selected = lines[start:end]
        return json.dumps(
            {
                "path": str(path),
                "total_lines": len(lines),
                "start_line": start + 1,
                "end_line": min(end, len(lines)),
                "content": "\n".join(selected),
            }
        )

    async def _exec_write_file(self, args: BaseModel) -> str:
        assert isinstance(args, WriteFileArgs)
        path, in_workspace = self._resolve_path(args.path)
        if not in_workspace:
            approved = await self.approval_gate.request_approval(
                "write_file", f"Write file outside workspace: {path}"
            )
            if not approved:
                return json.dumps(
                    {"blocked": True, "reason": "Approval denied for external write."}
                )

        path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.append else "w"
        with path.open(mode, encoding="utf-8") as fh:
            fh.write(args.content)
        return json.dumps(
            {
                "path": str(path),
                "bytes_written": len(args.content.encode("utf-8")),
                "append": args.append,
            }
        )

    async def _exec_list_dir(self, args: BaseModel) -> str:
        assert isinstance(args, ListDirArgs)
        path, in_workspace = self._resolve_path(args.path)
        if not in_workspace:
            approved = await self.approval_gate.request_approval(
                "list_dir", f"List directory outside workspace: {path}"
            )
            if not approved:
                return json.dumps({"blocked": True, "reason": "Approval denied for external list."})
        if not path.is_dir():
            return json.dumps({"error": f"Directory not found: {args.path}"})

        entries = [
            {"name": entry.name, "type": "dir" if entry.is_dir() else "file"}
            for entry in sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        ]
        return json.dumps({"path": str(path), "entries": entries})

    async def _exec_edit_file(self, args: BaseModel) -> str:
        assert isinstance(args, EditFileArgs)
        path, in_workspace = self._resolve_path(args.path)
        if not in_workspace:
            approved = await self.approval_gate.request_approval(
                "edit_file", f"Edit file outside workspace: {path}"
            )
            if not approved:
                return json.dumps({"blocked": True, "reason": "Approval denied for external edit."})
        if not path.is_file():
            return json.dumps({"error": f"File not found: {args.path}"})

        text = path.read_text(encoding="utf-8", errors="replace")
        occurrences = text.count(args.target)
        if occurrences == 0:
            return json.dumps({"error": "Target text not found in file."})
        updated = text.replace(args.target, args.replacement)
        path.write_text(updated, encoding="utf-8")
        return json.dumps({"path": str(path), "replacements": occurrences})

    async def _exec_search_files(self, args: BaseModel) -> str:
        assert isinstance(args, SearchFilesArgs)
        root, in_workspace = self._resolve_path(args.path)
        if not in_workspace:
            approved = await self.approval_gate.request_approval(
                "search_files", f"Search outside workspace: {root}"
            )
            if not approved:
                return json.dumps(
                    {"blocked": True, "reason": "Approval denied for external search."}
                )
        if not root.exists():
            return json.dumps({"error": f"Path not found: {args.path}"})

        ignored_dirs = {
            ".git",
            ".venv",
            "__pycache__",
            "node_modules",
            ".browser_profile",
            ".artifacts",
        }
        regex = re.compile(args.pattern)
        matches: list[dict[str, Any]] = []
        candidates = [root] if root.is_file() else root.rglob(args.glob_pattern)
        for file_path in candidates:
            if not file_path.is_file() or any(part in ignored_dirs for part in file_path.parts):
                continue
            try:
                content = file_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for idx, line in enumerate(content.splitlines(), start=1):
                if regex.search(line):
                    matches.append(
                        {"file": str(file_path), "line": idx, "text": line[:200]}
                    )
                    if len(matches) >= 100:
                        return json.dumps({"matches": matches, "truncated": True})
        return json.dumps({"matches": matches, "truncated": False})

    async def _exec_http_request(self, args: BaseModel) -> str:
        assert isinstance(args, HttpRequestArgs)
        parsed = urlparse(args.url)
        host = (parsed.hostname or "").lower()
        is_local = host in {"127.0.0.1", "localhost", "::1"}
        if args.method in {"POST", "PUT", "PATCH", "DELETE"} and not is_local:
            approved = await self.approval_gate.request_approval(
                "http_request",
                f"External mutating HTTP {args.method} request to {args.url}",
            )
            if not approved:
                return json.dumps(
                    {
                        "blocked": True,
                        "reason": f"Approval denied for external HTTP {args.method}.",
                    }
                )

        async with httpx.AsyncClient(timeout=args.timeout_seconds) as client:
            resp = await client.request(
                method=args.method,
                url=args.url,
                headers=args.headers or None,
                json=args.json_body,
                content=args.body,
            )
        return json.dumps(
            {
                "status_code": resp.status_code,
                "headers": dict(resp.headers),
                "body": resp.text[:8000],
            }
        )

    async def _exec_browser_navigate(self, args: BaseModel) -> str:
        assert isinstance(args, BrowserNavigateArgs)
        assert self.browser is not None
        res = await self.browser.browser_navigate(args.url)
        return res.model_dump_json()

    async def _exec_browser_interact(self, args: BaseModel) -> str:
        assert isinstance(args, BrowserInteractArgs)
        assert self.browser is not None
        reason = self.approval_gate.is_external_form_submission(
            args.action, args.selector, args.text
        )
        if reason is not None:
            approved = await self.approval_gate.request_approval(
                "browser_interact", f"External form/action submission ({reason})"
            )
            if not approved:
                return json.dumps(
                    {
                        "blocked": True,
                        "reason": f"Approval denied for external form submission ({reason}).",
                    }
                )
        res = await self.browser.browser_interact(
            action=args.action,
            selector=args.selector,
            text=args.text,
        )
        return res.model_dump_json()

    async def _exec_browser_screenshot(self, args: BaseModel) -> str:
        assert isinstance(args, BrowserScreenshotArgs)
        assert self.browser is not None
        saved_path = await self.browser.browser_screenshot(args.filename)
        return json.dumps({"screenshot_path": saved_path})

    async def _exec_browser_eval_js(self, args: BaseModel) -> str:
        assert isinstance(args, BrowserEvalJsArgs)
        assert self.browser is not None
        result = await self.browser.browser_eval_js(args.script)
        return json.dumps({"result": result}, default=str)

    async def _exec_opencode_delegate(self, args: BaseModel) -> str:
        assert isinstance(args, OpenCodeDelegateArgs)
        assert self.opencode is not None
        try:
            res = await self.opencode.delegate_task(prompt=args.prompt, title=args.title)
            return res.model_dump_json()
        except OpenCodeError as exc:
            return json.dumps({"error": str(exc)})
