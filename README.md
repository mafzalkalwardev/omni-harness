<div align="center">
  <img src="assets/logo.png" alt="Omni-Harness Logo" width="860"/>
</div>

# Omni-Harness: Autonomous Python AI Agent Harness for Kimi, OpenCode & Playwright

<div align="center">

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Playwright](https://img.shields.io/badge/Playwright-Chromium-45ba4b.svg)](https://playwright.dev/python/)
[![OpenCode](https://img.shields.io/badge/OpenCode-Server%20API-black.svg)](https://opencode.ai/docs)
[![Kimi API](https://img.shields.io/badge/Moonshot%20AI-Kimi%20K2-6e40c9.svg)](https://platform.moonshot.ai/docs)
[![Tests](https://img.shields.io/badge/tests-12%20passed-brightgreen.svg)](#)
[![Ruff](https://img.shields.io/badge/ruff-passing-blue.svg)](https://docs.astral.sh/ruff/)

</div>

**Omni-Harness** is an open-source, production-ready **autonomous AI agent harness** built in Python 3.11+. It pairs Moonshot AI's **Kimi K3** reasoning model with a **Playwright LLM browser agent**, an **OpenCode Python integration** for multi-file software engineering, Model Context Protocol (**MCP**) extensibility, and async SQLite checkpointing. Unlike brittle single-turn chat wrappers, Omni-Harness executes multi-step ReAct loops with context compaction, Pydantic tool validation, and a human-in-the-loop approval gate for destructive actions.

## Architecture

```mermaid
flowchart LR
    User["User CLI (omni run / chat)"] --> Loop["Python ReAct AgentLoop"]
    Loop --> Kimi["Kimi Brain (KimiClient / Moonshot API)"]
    Loop --> Browser["Playwright Browser (Persistent Chromium)"]
    Loop --> OpenCode["OpenCode Sub-Agent (opencode serve REST)"]
    Loop --> Tools["Local Primitives & MCP Tools (ApprovalGate)"]
    Loop --> Memory["SQLite Memory (.harness_state.db)"]
```

## Key Capabilities & Entity Definitions

- **Omni-Harness (`harness.loop.AgentLoop`)**: An async Python orchestration runtime that coordinates reasoning, tool execution, automatic context compaction, and per-step checkpoint recovery.
- **Kimi Tool Calling (`harness.kimi_client.KimiClient`)**: An async OpenAI-compatible client with structured function calling, token streaming, and prompt/completion usage accounting. The free default is [OpenRouter](https://openrouter.ai/docs/guides/features/compatibility) (`https://openrouter.ai`, model `openrouter/free`). The same client also talks to Moonshot directly or to local Ollama.
- **OpenCode Server Bridge (`harness.opencode_bridge.OpenCodeBridge`)**: An async `httpx` client wrapping `opencode serve` REST endpoints (`POST /session`, `POST /session/{id}/message`, `GET /session/{id}/diff`) to delegate repository-scale refactors to a **sandboxed coding agent**. See the [OpenCode Server Documentation](https://opencode.ai/docs).
- **Playwright Browser Manager (`harness.browser.BrowserManager`)**: A persistent Chromium automation layer exposing four token-efficient tools: `browser_navigate` (distilled Markdown + ARIA accessibility tree), `browser_interact` (`click`, `fill`, `press`, `scroll`), `browser_screenshot` (`.artifacts/`), and read-only `browser_eval_js`.
- **MCP Tool Loader (`harness.mcp_loader.MCPLoader`)**: Dynamically connects to stdio [Model Context Protocol](https://modelcontextprotocol.io/) servers defined in `mcp_servers.json` and exposes their tools as `mcp__<server>__<tool>`.

## Comparison: Omni-Harness vs. Single-Purpose Chat Wrappers

| Capability | Omni-Harness | Typical Chat Wrapper |
| :--- | :--- | :--- |
| **Reasoning & Tool Loop** | Async ReAct loop with Kimi K3 tool calling & compaction | Single-turn prompt/response |
| **Multi-File Coding** | Delegates repo edits & diffs to `opencode serve` | Pastes snippets into chat |
| **Real Browser Control** | Persistent Playwright Chromium with ARIA/Markdown distillation | None or raw HTML dumps |
| **State & Recovery** | Async SQLite sessions, message history & step checkpoints | Ephemeral in-memory history |
| **Safety Controls** | Pydantic validation + `ApprovalGate` for shell & form submits | Unchecked or absent |
| **Extensibility** | Dynamic MCP server loading (`mcp_servers.json`) | Hardcoded integrations |

## 3-Step Quickstart

### 1. Install dependencies & Chromium

```bash
git clone https://github.com/mafzalkalwardev/omni-harness.git
cd omni-harness
python -m venv .venv
# Linux/macOS: source .venv/bin/activate | Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"
playwright install chromium
```

### 2. Configure environment & start OpenCode Server

```bash
cp .env.example .env
# Free path: put an OpenRouter key (sk-or-v1-...) in MOONSHOT_API_KEY.
# .env.example already sets KIMI_BASE_URL=https://openrouter.ai and
# KIMI_MODEL=openrouter/free
opencode serve --port 4096
```

### 3. Verify health & run an autonomous task

```bash
omni doctor
omni run "Inspect this repository, run pytest, and summarize any failing checks."
omni chat
```

## Inference Providers

`KimiClient` and OpenCode Server both speak the OpenAI Chat Completions API. Use the same provider for the Python loop and for `opencode.json`, so delegated coding stays on the same free or local route.

### Free: OpenRouter

1. Create a key at [openrouter.ai/keys](https://openrouter.ai/keys). It starts with `sk-or-v1-`.
2. Put it in `.env` as `MOONSHOT_API_KEY`. Do not commit `.env`.
3. Keep these values:

```bash
KIMI_BASE_URL=https://openrouter.ai
KIMI_MODEL=openrouter/free
```

`KimiClient` expands a bare OpenRouter host to `https://openrouter.ai/api/v1` before calling the OpenAI SDK. `openrouter/free` stays on OpenRouter's zero-price pool and accepts tool calls. When the catalog lists them, switch `KIMI_MODEL` to `moonshotai/kimi-k2:free` or `qwen/qwen3-coder:free`; both are already declared in `opencode.json`. OpenCode Server reads the same key via `{env:MOONSHOT_API_KEY}` and posts to `https://openrouter.ai/api/v1`. OpenRouter's free tier is rate limited.

### Moonshot direct

```bash
MOONSHOT_API_KEY=your_moonshot_key
KIMI_BASE_URL=https://api.moonshot.ai/v1
KIMI_MODEL=kimi-k2
```

Keys come from the [Moonshot console](https://platform.moonshot.ai/console/api-keys). Point `opencode.json` at the same base URL and model if OpenCode should use Moonshot too.

### Local Ollama

Start `ollama serve`, pull a model, and point the harness at Ollama's OpenAI-compatible endpoint. Any non-empty `MOONSHOT_API_KEY` satisfies the CLI check; Ollama does not validate it.

```bash
MOONSHOT_API_KEY=ollama
KIMI_BASE_URL=http://127.0.0.1:11434/v1
KIMI_MODEL=qwen2.5-coder
```

## Real-World Prompt Examples

- **Full-Stack App Building (OpenCode + Local Shell):**
  ```bash
  omni run "Delegate to OpenCode to scaffold a FastAPI health endpoint with unit tests, then run pytest locally to verify."
  ```
- **Automated UI QA (Playwright + Artifacts):**
  ```bash
  omni run "Open http://127.0.0.1:8000, navigate to /signup, verify validation errors on empty submit, and save a screenshot to .artifacts/qa.png."
  ```
- **Authenticated Web Research (Persistent Browser Profile):**
  ```bash
  omni run --headed "Navigate to our internal dashboard, extract the weekly metrics table with browser_eval_js, and write a summary to metrics.md."
  ```

## Security Model Breakdown

Omni-Harness enforces defense-in-depth before executing side effects:

1. **Human-in-the-Loop `ApprovalGate`**: When `REQUIRE_APPROVAL=true`, destructive shell patterns (`rm -rf`, `git push --force`, `git reset --hard`, `DROP TABLE`, piped `curl | sh`, etc.) and external browser form submissions require explicit operator confirmation (failing closed in non-interactive runs).
2. **Workspace Anchoring**: `read_file`, `write_file`, `list_dir`, and `run_bash` resolve paths relative to `WORKSPACE_DIR`; escaping the workspace triggers an approval prompt.
3. **Read-Only JavaScript Evaluation**: `browser_eval_js` rejects mutating DOM/network calls (`fetch`, `XMLHttpRequest`, `.submit()`, `document.cookie =`, `localStorage.setItem`).
4. **Docker Sandbox Isolation**: `docker/Dockerfile` (`mcr.microsoft.com/playwright/python`) and `docker-compose.yml` isolate Chromium, Python, and `opencode serve` in dedicated containers.

## Configuration Reference

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MOONSHOT_API_KEY` | `""` | OpenRouter key for the free path, a Moonshot key for direct Kimi, or any non-empty placeholder (for example `ollama`) for local Ollama |
| `KIMI_MODEL` | `kimi-k3` | Model id. `.env.example` uses `openrouter/free`. Named alternatives, when listed: `moonshotai/kimi-k2:free`, `qwen/qwen3-coder:free` |
| `KIMI_BASE_URL` | `https://moonshot.ai` | OpenAI-compatible base. Free: `https://openrouter.ai` (client calls `/api/v1`). Moonshot: `https://api.moonshot.ai/v1`. Ollama: `http://127.0.0.1:11434/v1` |
| `OPENCODE_SERVER_URL` | `http://127.0.0.1:4096` | Running `opencode serve` endpoint |
| `OPENCODE_SERVER_PASSWORD` | `""` | Optional HTTP Basic Auth password for OpenCode |
| `BROWSER_HEADLESS` | `true` | Run Playwright Chromium headless (`false` for `--headed`) |
| `BROWSER_PROFILE_DIR` | `.browser_profile` | Persistent Chromium user-data directory |
| `REQUIRE_APPROVAL` | `true` | Enforce human approval on destructive commands & form submits |

## Frequently Asked Questions

### What is an AI agent harness?

An AI agent harness is the execution runtime wrapping a language model to turn reasoning into reliable real-world actions. It provides structured tool schemas, a multi-step ReAct loop, context window compaction, persistent session memory, and safety guardrails so models can execute code, browse websites, and recover from errors autonomously.

### How does Omni-Harness combine OpenCode and Playwright?

Omni-Harness uses Moonshot Kimi as the central planner inside an async Python loop. When a task requires multi-file repository engineering, Kimi calls `opencode_delegate` to dispatch work to `opencode serve` and collect unified diffs. When web verification or scraping is needed, Kimi calls Playwright browser tools directly.

### How do you prevent an autonomous agent from running destructive commands?

Omni-Harness inspects every `run_bash` invocation and `browser_interact` form action through `ApprovalGate`. Destructive shell patterns—such as `rm -rf`, `git push --force`, `DROP TABLE`, or piped remote scripts—and external form submissions pause for explicit human approval when `REQUIRE_APPROVAL=true`, and fail closed in headless mode.

### How does Omni-Harness keep Playwright browser context token-efficient?

Instead of dumping raw HTML into the LLM prompt, `browser_navigate` strips scripts, styles, and inline SVGs, distilling the DOM into compact Markdown alongside Playwright's ARIA accessibility snapshot. Oversized tool outputs are automatically truncated by `AgentLoop` while preserving head and tail context.

## License

Released under the [MIT License](LICENSE).
