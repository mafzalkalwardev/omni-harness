# AGENTS.md — Omni-Harness Architecture Map

This file provides a concise, factual technical map for coding assistants working in `omni-harness`.

## Repository Layout

- `pyproject.toml`: Package metadata, Python >=3.11 dependencies, `omni = "harness.cli:app"` script entrypoint, Ruff & Pytest config.
- `.env.example`: Environment template for Moonshot Kimi, OpenCode Server, Playwright, SQLite, and safety settings.
- `opencode.json`: OpenCode Server provider configuration routing `moonshot/kimi-k3` to `https://moonshot.ai`.
- `src/harness/`
  - `config.py`: `Settings` (`pydantic-settings`) loading `.env` and environment variables.
  - `memory.py`: `MemoryStore` (`aiosqlite`) managing `sessions`, `messages`, and `checkpoints` in `.harness_state.db`.
  - `kimi_client.py`: `KimiClient` (`openai.AsyncOpenAI`) supporting structured tool calling, streaming, and `TokenUsage` tracking.
  - `opencode_bridge.py`: `OpenCodeBridge` (`httpx.AsyncClient`) wrapping `opencode serve` REST endpoints (`/global/health`, `/session`, `/session/{id}/message`, `/session/{id}/diff`).
  - `browser.py`: `BrowserManager` (async Playwright persistent Chromium context) exposing `browser_navigate`, `browser_interact`, `browser_screenshot`, and read-only `browser_eval_js`.
  - `tools.py`: `ToolRegistry` and `ApprovalGate` implementing `run_bash`, `read_file`, `write_file`, `list_dir`, plus browser, OpenCode, and MCP tool dispatch.
  - `mcp_loader.py`: `MCPLoader` connecting stdio MCP servers defined in `mcp_servers.json` and registering `mcp__<server>__<tool>` entries.
  - `loop.py`: `AgentLoop` async ReAct orchestrator with oversized tool-output compaction, rolling history compaction, and per-step SQLite checkpoints.
  - `cli.py`: Typer + Rich CLI (`omni run`, `omni chat`, `omni doctor`).
- `docker/Dockerfile` & `docker-compose.yml`: Isolated Playwright + Python runtime alongside `opencode serve`.
- `tests/`: Offline unit tests (`test_loop.py`, `test_browser.py`, `test_opencode_bridge.py`) using mocks and local HTML fixtures.

## Development Commands

- Lint: `ruff check .`
- Test: `pytest`
- Health check: `omni doctor`
