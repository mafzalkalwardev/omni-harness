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
- **Kimi K3 Tool Calling (`harness.kimi_client.KimiClient`)**: An async OpenAI-compatible client targeting Moonshot AI (`https://moonshot.ai`) with structured function calling, token streaming, and prompt/completion usage accounting. See the [Moonshot AI Kimi Documentation](https://platform.moonshot.ai/docs).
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
# Add your MOONSHOT_API_KEY in .env
opencode serve --port 4096
```

### 3. Verify health & run an autonomous task

```bash
omni doctor
omni run "Inspect this repository, run pytest, and summarize any failing checks."
omni chat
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
| `MOONSHOT_API_KEY` | `""` | Moonshot AI API key for Kimi inference |
| `KIMI_MODEL` | `kimi-k3` | Kimi model identifier |
| `KIMI_BASE_URL` | `https://moonshot.ai` | OpenAI-compatible Moonshot API base URL |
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
