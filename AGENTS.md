# AGENTS.md — Omni-Harness Architecture Map

This file provides a concise, factual technical map for coding assistants working in `omni-harness`.

## Repository Layout

- `pyproject.toml`: Package metadata, Python >=3.11 dependencies, `omni = "harness.cli:app"` script entrypoint, Ruff & Pytest config.
- `.env.example`: Environment template. The free path is OpenRouter (`KIMI_BASE_URL=https://openrouter.ai`, `KIMI_MODEL=openrouter/free`). Comments also show Moonshot direct (`https://api.moonshot.ai/v1`) and local Ollama (`http://127.0.0.1:11434/v1`).
- `opencode.json`: OpenCode Server provider configuration. It routes `openrouter/free` (and, when listed, `moonshotai/kimi-k2:free` / `qwen/qwen3-coder:free`) through `https://openrouter.ai/api/v1` with `{env:MOONSHOT_API_KEY}`.
- `src/harness/`
  - `config.py`: `Settings` (`pydantic-settings`) loading `.env` and environment variables.
  - `memory.py`: `MemoryStore` (`aiosqlite`) managing `sessions`, `messages`, and `checkpoints` in `.harness_state.db`.
  - `kimi_client.py`: `KimiClient` (`openai.AsyncOpenAI`) supporting structured tool calling, streaming, and `TokenUsage` tracking. `normalize_openai_base_url()` appends `/api/v1` when `KIMI_BASE_URL` is `https://openrouter.ai`.
  - `opencode_bridge.py`: `OpenCodeBridge` (`httpx.AsyncClient`) wrapping `opencode serve` REST endpoints (`/global/health`, `/session`, `/session/{id}/message`, `/session/{id}/diff`).
  - `browser.py`: `BrowserManager` (async Playwright persistent Chromium context) exposing `browser_navigate`, `browser_interact`, `browser_screenshot`, and read-only `browser_eval_js`.
  - `tools.py`: `ToolRegistry` and `ApprovalGate` implementing `run_bash`, `read_file`, `write_file`, `list_dir`, plus browser, OpenCode, and MCP tool dispatch.
  - `mcp_loader.py`: `MCPLoader` connecting stdio MCP servers defined in `mcp_servers.json` and registering `mcp__<server>__<tool>` entries.
  - `loop.py`: `AgentLoop` async ReAct orchestrator with oversized tool-output compaction, rolling history compaction, and per-step SQLite checkpoints.
  - `cli.py`: Typer + Rich CLI (`omni run`, `omni chat`, `omni doctor`).
- `docker/Dockerfile` & `docker-compose.yml`: Isolated Playwright + Python runtime alongside `opencode serve`.
- `tests/`: Offline unit tests (`test_loop.py`, `test_browser.py`, `test_opencode_bridge.py`) using mocks and local HTML fixtures.

## Inference

The Python loop and the OpenCode sub-agent share one OpenAI-compatible provider:

- **OpenRouter (free):** `MOONSHOT_API_KEY` is an `sk-or-v1-...` key, `KIMI_BASE_URL=https://openrouter.ai`, `KIMI_MODEL=openrouter/free`. Named free models `moonshotai/kimi-k2:free` and `qwen/qwen3-coder:free` are wired in `opencode.json` for when OpenRouter lists them. `opencode.json` uses the same key and host.
- **Moonshot direct:** `KIMI_BASE_URL=https://api.moonshot.ai/v1` and a Moonshot model such as `kimi-k2`.
- **Local Ollama:** `KIMI_BASE_URL=http://127.0.0.1:11434/v1`, the pulled model name, and any non-empty `MOONSHOT_API_KEY` (Ollama ignores it).

## Development Commands

- Lint: `ruff check .`
- Test: `pytest`
- Health check: `omni doctor`
