"""Typer + Rich CLI entrypoint for Omni-Harness (`omni run`, `omni chat`, `omni doctor`)."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Confirm
from rich.table import Table

from harness.browser import BrowserManager
from harness.config import Settings, get_settings
from harness.kimi_client import KimiClient
from harness.loop import AgentLoop, LoopEvent
from harness.mcp_loader import MCPLoader
from harness.memory import MemoryStore
from harness.opencode_bridge import OpenCodeBridge
from harness.tools import ApprovalGate, ToolRegistry

app = typer.Typer(
    name="omni",
    help="Omni-Harness: Autonomous AI agent for Moonshot Kimi, OpenCode, and Playwright.",
    no_args_is_help=True,
)
console = Console()


def _cli_approval_prompt(tool_name: str, reason: str) -> bool:
    console.print(
        Panel(
            f"[bold yellow]Tool:[/bold yellow] {tool_name}\n[bold]Reason:[/bold] {reason}",
            title="Human-in-the-Loop Approval Required",
            border_style="yellow",
        )
    )
    return Confirm.ask("Approve execution?", default=False)


def _render_event(event: LoopEvent) -> None:
    if event.kind == "tool_call":
        name = event.data.get("name", "")
        args = event.data.get("arguments", {})
        console.print(f"[cyan]Step {event.step} -> {name}[/cyan] {args}")
    elif event.kind == "tool_result":
        name = event.data.get("name", "")
        preview = str(event.data.get("output", ""))[:220].replace("\n", " ")
        console.print(f"[dim]  <- {name}: {preview}[/dim]")
    elif event.kind == "compaction":
        dropped = event.data.get("dropped", 0)
        console.print(f"[magenta]Compacted {dropped} older messages to preserve context.[/magenta]")


async def _execute_task(
    task: str,
    settings: Settings,
    session_id: str | None,
    stream: bool,
) -> None:
    gate = ApprovalGate(
        require_approval=settings.require_approval,
        callback=_cli_approval_prompt,
    )
    memory = MemoryStore(settings.harness_db_path)
    kimi = KimiClient(settings)
    browser = BrowserManager(settings)
    opencode = OpenCodeBridge(settings)
    mcp_loader = MCPLoader(settings.mcp_config_path)

    try:
        await memory.initialize()
        registry = ToolRegistry(
            workspace_dir=settings.resolved_workspace_dir(),
            approval_gate=gate,
            browser=browser,
            opencode=opencode,
        )
        await mcp_loader.load_into_registry(registry)

        loop = AgentLoop(
            settings=settings,
            kimi=kimi,
            tools=registry,
            memory=memory,
            on_event=_render_event,
        )
        result = await loop.run(task=task, session_id=session_id, stream=stream)
        console.print(
            Panel(
                Markdown(result.final_answer or "_(empty response)_"),
                title=(
                    f"Session {result.session_id} | "
                    f"Steps: {result.steps} | Tokens: {result.total_tokens}"
                ),
                border_style="green",
            )
        )
    finally:
        await mcp_loader.close()
        await browser.close()
        await opencode.close()
        await kimi.close()
        await memory.close()


async def _interactive_chat(settings: Settings, session_id: str | None, stream: bool) -> None:
    gate = ApprovalGate(
        require_approval=settings.require_approval,
        callback=_cli_approval_prompt,
    )
    memory = MemoryStore(settings.harness_db_path)
    kimi = KimiClient(settings)
    browser = BrowserManager(settings)
    opencode = OpenCodeBridge(settings)
    mcp_loader = MCPLoader(settings.mcp_config_path)

    try:
        await memory.initialize()
        sid = await memory.create_session(title="Interactive Chat", session_id=session_id)
        registry = ToolRegistry(
            workspace_dir=settings.resolved_workspace_dir(),
            approval_gate=gate,
            browser=browser,
            opencode=opencode,
        )
        loaded_mcp = await mcp_loader.load_into_registry(registry)
        loop = AgentLoop(
            settings=settings,
            kimi=kimi,
            tools=registry,
            memory=memory,
            on_event=_render_event,
        )

        console.print(
            Panel(
                f"Session: [bold]{sid}[/bold] | Model: [bold]{settings.kimi_model}[/bold] | "
                f"MCP Tools: {len(loaded_mcp)}\n"
                "Commands: [cyan]/history[/cyan], [cyan]/checkpoints[/cyan], "
                "[cyan]/usage[/cyan], [cyan]/exit[/cyan]",
                title="Omni-Harness Interactive Chat",
                border_style="blue",
            )
        )

        while True:
            user_input = console.input("[bold green]you>[/bold green] ").strip()
            if not user_input:
                continue
            if user_input in {"/exit", "/quit", "exit", "quit"}:
                break
            if user_input == "/usage":
                console.print(kimi.usage.model_dump())
                continue
            if user_input == "/history":
                msgs = await memory.get_messages(sid)
                console.print(f"Messages in session {sid}: {len(msgs)}")
                continue
            if user_input == "/checkpoints":
                cps = await memory.list_checkpoints(sid)
                console.print(cps)
                continue

            result = await loop.run(task=user_input, session_id=sid, stream=stream)
            console.print(Markdown(result.final_answer or "_(no text response)_"))
    finally:
        await mcp_loader.close()
        await browser.close()
        await opencode.close()
        await kimi.close()
        await memory.close()


def _opencode_health_detail(settings: Settings, health: dict[str, Any]) -> str:
    """Summarize a health payload without dumping an HTML document into the table."""
    url = settings.opencode_server_url
    raw = health.get("raw")
    if isinstance(raw, str) and (len(raw) > 160 or raw.lstrip().lower().startswith("<!")):
        return (
            f"Reachable at {url}, but the body was not JSON ({len(raw)} bytes). "
            "Check OPENCODE_SERVER_URL."
        )
    rendered = str(health)
    if len(rendered) > 180:
        rendered = rendered[:177] + "..."
    return f"Healthy at {url}: {rendered}"


async def _run_doctor(settings: Settings) -> list[tuple[str, str, str]]:
    checks: list[tuple[str, str, str]] = []

    # 1. Moonshot API Key
    if settings.has_moonshot_key():
        checks.append(("Moonshot API Key", "PASS", f"Configured (model={settings.kimi_model})"))
    else:
        checks.append(
            ("Moonshot API Key", "FAIL", "Missing MOONSHOT_API_KEY in environment or .env")
        )

    # 2. Kimi Endpoint Reachability
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(settings.kimi_base_url)
            checks.append(
                ("Kimi Base URL", "PASS", f"{settings.kimi_base_url} (HTTP {resp.status_code})")
            )
    except Exception as exc:
        checks.append(("Kimi Base URL", "WARN", f"{settings.kimi_base_url} unreachable: {exc}"))

    # 3. Playwright & Chromium
    try:
        from playwright.async_api import async_playwright

        async with async_playwright() as p:
            exe = p.chromium.executable_path
            checks.append(("Playwright Chromium", "PASS", f"Installed at {exe}"))
    except Exception as exc:
        checks.append(
            (
                "Playwright Chromium",
                "FAIL",
                f"Unavailable ({exc}). Run: playwright install chromium",
            )
        )

    # 4. OpenCode Server Health
    bridge = OpenCodeBridge(settings)
    try:
        health: dict[str, Any] = await bridge.health_check()
        checks.append(("OpenCode Server", "PASS", _opencode_health_detail(settings, health)))
    except Exception as exc:
        checks.append(
            (
                "OpenCode Server",
                "WARN",
                f"Unavailable at {settings.opencode_server_url} ({exc}). "
                "Start with: opencode serve --port 4096. "
                "If it is already running, confirm OPENCODE_SERVER_PASSWORD "
                "matches the server HTTP basic auth password.",
            )
        )
    finally:
        await bridge.close()

    # 5. SQLite Persistence
    store = MemoryStore(settings.harness_db_path)
    try:
        await store.initialize()
        checks.append(("SQLite Memory", "PASS", f"Writable at {settings.harness_db_path}"))
    except Exception as exc:
        checks.append(("SQLite Memory", "FAIL", f"DB error: {exc}"))
    finally:
        await store.close()

    # 6. MCP Config
    if settings.mcp_config_path.is_file():
        try:
            cfg = MCPLoader(settings.mcp_config_path).load_config()
            checks.append(
                (
                    "MCP Config",
                    "PASS",
                    f"{len(cfg.mcpServers)} server(s) in {settings.mcp_config_path}",
                )
            )
        except Exception as exc:
            checks.append(("MCP Config", "FAIL", f"Invalid {settings.mcp_config_path}: {exc}"))
    else:
        checks.append(("MCP Config", "PASS", "No mcp_servers.json (optional)"))

    return checks


@app.command()
def run(
    task: str = typer.Argument(..., help="Autonomous task instruction to execute."),
    session: str | None = typer.Option(
        None, "--session", "-s", help="Existing or custom session ID."
    ),
    no_approve: bool = typer.Option(
        False, "--no-approve", help="Disable interactive approval prompts."
    ),
    max_steps: int | None = typer.Option(
        None, "--max-steps", help="Override max ReAct iterations."
    ),
    stream: bool = typer.Option(False, "--stream/--no-stream", help="Stream model tokens."),
    headed: bool = typer.Option(
        False, "--headed", help="Launch Chromium in headed (visible) mode."
    ),
) -> None:
    """Execute a single autonomous task through Omni-Harness."""
    settings = get_settings()
    if no_approve:
        settings.require_approval = False
    if max_steps is not None:
        settings.max_iterations = max_steps
    if headed:
        settings.browser_headless = False

    if not settings.has_moonshot_key():
        console.print("[red]Error:[/red] MOONSHOT_API_KEY is not configured. Run `omni doctor`.")
        raise typer.Exit(code=1)

    asyncio.run(_execute_task(task=task, settings=settings, session_id=session, stream=stream))


@app.command()
def chat(
    session: str | None = typer.Option(None, "--session", "-s", help="Session ID to resume."),
    no_approve: bool = typer.Option(
        False, "--no-approve", help="Disable interactive approval prompts."
    ),
    stream: bool = typer.Option(False, "--stream/--no-stream", help="Stream model tokens."),
) -> None:
    """Start an interactive multi-turn agent chat session."""
    settings = get_settings()
    if no_approve:
        settings.require_approval = False

    if not settings.has_moonshot_key():
        console.print("[red]Error:[/red] MOONSHOT_API_KEY is not configured. Run `omni doctor`.")
        raise typer.Exit(code=1)

    asyncio.run(_interactive_chat(settings=settings, session_id=session, stream=stream))


@app.command()
def doctor() -> None:
    """Verify API keys, Playwright Chromium installation, SQLite DB, and OpenCode server health."""
    settings = get_settings()
    results = asyncio.run(_run_doctor(settings))

    table = Table(title="Omni-Harness Doctor")
    table.add_column("Component", style="bold")
    table.add_column("Status")
    table.add_column("Details")

    has_failure = False
    for name, status, detail in results:
        color = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}[status]
        if status == "FAIL":
            has_failure = True
        table.add_row(name, f"[{color}]{status}[/{color}]", detail)

    console.print(table)
    if has_failure:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
