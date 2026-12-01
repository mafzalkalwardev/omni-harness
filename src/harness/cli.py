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
    help="Omni-Harness: interactive agent for files, shell, browser, and OpenCode.",
    no_args_is_help=False,
    invoke_without_command=True,
)
console = Console()


@app.callback()
def main(ctx: typer.Context) -> None:
    """Open the interactive agent. With no command, this starts the REPL."""
    if ctx.invoked_subcommand is None:
        chat()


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
            memory=memory,
            artifacts_dir=settings.artifacts_dir,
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
                    + ("" if result.stop_reason == "completed" else f" | {result.stop_reason}")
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


def _print_repl_banner(settings: Settings, session_id: str, mcp_count: int) -> None:
    workspace = settings.resolved_workspace_dir()
    console.print(
        Panel(
            "\n".join(
                [
                    "[bold]Omni[/bold]  [dim]interactive agent[/dim]",
                    f"[dim]model[/dim]      {settings.kimi_model}",
                    f"[dim]workspace[/dim]  {workspace}",
                    f"[dim]session[/dim]    {session_id}",
                    f"[dim]mcp tools[/dim]  {mcp_count}",
                    "",
                    "[dim]Ask for a task in plain language. /help lists commands.[/dim]",
                ]
            ),
            border_style="cyan",
            title="omni",
            padding=(1, 2),
        )
    )


def _print_repl_help() -> None:
    console.print(
        "\n".join(
            [
                "[bold]/help[/bold]            Show these commands",
                "[bold]/exit[/bold]            Leave Omni",
                "[bold]/new[/bold]             Start a fresh session",
                "[bold]/sessions[/bold]        List recent sessions",
                "[bold]/resume <id>[/bold]     Continue a saved session",
                "[bold]/history[/bold]         Show recent messages in this session",
                "[bold]/checkpoints[/bold]     Show saved step checkpoints",
                "[bold]/approvals[/bold]       Show approvals interrupted before a decision",
                "[bold]/schedules[/bold]       Show queued follow-ups",
                "[bold]/run-due[/bold]         Run follow-ups whose time has arrived",
                "[bold]/usage[/bold]           Show token and cost usage for this process",
            ]
        )
    )


async def _repl_command(
    command: str,
    *,
    memory: MemoryStore,
    kimi: KimiClient,
    state: dict[str, str],
    loop: AgentLoop | None = None,
    stream: bool = True,
) -> bool:
    """Handle a slash command. Return True when the REPL should exit."""
    parts = command.split(maxsplit=1)
    name = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if name in {"/exit", "/quit"}:
        return True
    if name == "/help":
        _print_repl_help()
        return False
    if name == "/usage":
        usage = kimi.usage.model_dump()
        console.print(
            f"requests {usage['requests']}  "
            f"prompt {usage['prompt_tokens']}  "
            f"completion {usage['completion_tokens']}  "
            f"total {usage['total_tokens']}  "
            f"cost ${usage['cost_usd']:.4f}"
        )
        return False
    if name == "/new":
        state["sid"] = await memory.create_session(title="Interactive Chat")
        console.print(f"[green]New session[/green] {state['sid']}")
        return False
    if name == "/sessions":
        sessions = await memory.list_sessions(limit=10)
        if not sessions:
            console.print("[dim]No sessions yet.[/dim]")
            return False
        for item in sessions:
            marker = "←" if item["id"] == state["sid"] else " "
            console.print(f"{marker} [bold]{item['id']}[/bold]  {item['title']}")
        return False
    if name == "/resume":
        if not arg:
            console.print("[yellow]Usage:[/yellow] /resume <session-id>")
            return False
        existing = await memory.get_session(arg)
        if existing is None:
            console.print(f"[red]No session[/red] {arg}")
            return False
        state["sid"] = arg
        console.print(f"[green]Resumed[/green] {arg}  {existing['title']}")
        return False
    if name == "/history":
        messages = await memory.get_messages(state["sid"])
        visible = [
            msg
            for msg in messages
            if msg.get("role") in {"user", "assistant"} and (msg.get("content") or "").strip()
        ]
        if not visible:
            console.print("[dim]No messages yet.[/dim]")
            return False
        for msg in visible[-8:]:
            text = str(msg.get("content") or "").replace("\n", " ")
            if len(text) > 140:
                text = text[:137] + "..."
            color = "green" if msg["role"] == "user" else "white"
            console.print(f"[{color}]{msg['role']}[/{color}] {text}")
        return False
    if name == "/checkpoints":
        checkpoints = await memory.list_checkpoints(state["sid"])
        if not checkpoints:
            console.print("[dim]No checkpoints yet.[/dim]")
            return False
        for item in checkpoints[:8]:
            console.print(f"[dim]step {item.get('step', '?')}[/dim] {item.get('summary', '')}")
        return False
    if name == "/approvals":
        pending = await memory.list_pending_approvals()
        if not pending:
            console.print("[dim]No interrupted approvals.[/dim]")
            return False
        for item in pending:
            console.print(
                f"[bold]#{item['id']}[/bold] {item['tool_name']}  "
                f"session {item.get('session_id') or '-'}  {item['reason']}"
            )
        return False
    if name == "/schedules":
        queued = await memory.list_schedules()
        if not queued:
            console.print("[dim]No queued follow-ups.[/dim]")
            return False
        for item in queued:
            preview = str(item["prompt"])[:80]
            console.print(f"[bold]#{item['id']}[/bold] due {item['run_at']}  {preview}")
        return False
    if name == "/run-due":
        if loop is None:
            console.print("[yellow]The scheduler is not available in this session.[/yellow]")
            return False
        due = await memory.list_due_schedules()
        if not due:
            console.print("[dim]Nothing is due.[/dim]")
            return False
        for item in due:
            console.print(f"[cyan]Scheduled #{item['id']}[/cyan] {item['prompt'][:120]}")
            await loop.run(str(item["prompt"]), session_id=state["sid"], stream=stream)
            await memory.finish_schedule(int(item["id"]))
        return False

    console.print(f"[yellow]Unknown command[/yellow] {name}. Type [bold]/help[/bold].")
    return False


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
            memory=memory,
            artifacts_dir=settings.artifacts_dir,
        )
        loaded_mcp = await mcp_loader.load_into_registry(registry)
        state = {"sid": sid}
        saw_stream = False

        def _on_event(event: LoopEvent) -> None:
            nonlocal saw_stream
            if event.kind == "token":
                text = str(event.data.get("text", ""))
                if text:
                    saw_stream = True
                    console.print(text, end="")
                return
            if event.kind == "final" and saw_stream:
                console.print()
                return
            _render_event(event)

        loop = AgentLoop(
            settings=settings,
            kimi=kimi,
            tools=registry,
            memory=memory,
            on_event=_on_event,
        )

        _print_repl_banner(settings, state["sid"], len(loaded_mcp))
        pending = await memory.list_pending_approvals()
        due = await memory.list_due_schedules()
        if pending:
            console.print(
                f"[yellow]{len(pending)} approval(s) were interrupted.[/yellow] "
                "Resume that session and the action is asked again. See /approvals."
            )
        if due:
            console.print(f"[yellow]{len(due)} scheduled task(s) are due.[/yellow] Type /run-due.")

        while True:
            try:
                user_input = console.input("[bold cyan]❯[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not user_input:
                continue
            if user_input.startswith("/"):
                if await _repl_command(
                    user_input,
                    memory=memory,
                    kimi=kimi,
                    state=state,
                    loop=loop,
                    stream=stream,
                ):
                    break
                continue

            saw_stream = False
            try:
                result = await loop.run(task=user_input, session_id=state["sid"], stream=stream)
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted.[/yellow]")
                continue
            if not saw_stream:
                console.print()
                console.print(Markdown(result.final_answer or "_(no text response)_"))
                console.print()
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
    stream: bool = typer.Option(True, "--stream/--no-stream", help="Stream model tokens."),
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
