"""Omni-Harness: Autonomous AI Agent Harness for Kimi, OpenCode, and Playwright."""

from harness.browser import BrowserManager
from harness.config import Settings, get_settings
from harness.kimi_client import KimiClient
from harness.loop import AgentLoop
from harness.memory import MemoryStore
from harness.opencode_bridge import OpenCodeBridge
from harness.tools import ApprovalGate, ToolRegistry

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AgentLoop",
    "ApprovalGate",
    "BrowserManager",
    "KimiClient",
    "MemoryStore",
    "OpenCodeBridge",
    "Settings",
    "ToolRegistry",
    "get_settings",
]
