"""Lightweight MCP client adapter dynamically registering tools from `mcp_servers.json`."""

from __future__ import annotations

import json
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from harness.tools import ToolRegistry


class MCPServerConfig(BaseModel):
    """Configuration entry for a single stdio MCP server."""

    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True


class MCPConfigFile(BaseModel):
    """Top-level `mcp_servers.json` schema."""

    mcpServers: dict[str, MCPServerConfig] = Field(default_factory=dict)


class MCPLoader:
    """Connects to configured MCP servers and registers their tools into `ToolRegistry`."""

    def __init__(self, config_path: str | Path = "mcp_servers.json") -> None:
        self.config_path = Path(config_path)
        self._stack = AsyncExitStack()
        self._sessions: dict[str, Any] = {}
        self.errors: dict[str, str] = {}

    async def __aenter__(self) -> MCPLoader:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Shut down all open MCP server sessions and transports."""
        await self._stack.aclose()
        self._sessions.clear()

    def load_config(self) -> MCPConfigFile:
        """Read and validate `mcp_servers.json`, returning empty config if absent."""
        if not self.config_path.is_file():
            return MCPConfigFile()
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        return MCPConfigFile.model_validate(raw)

    async def load_into_registry(self, registry: ToolRegistry) -> list[str]:
        """Connect to all enabled MCP servers and register their tools.

        Returns the list of dynamically registered tool names.
        """
        config = self.load_config()
        if not config.mcpServers:
            return []

        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        registered: list[str] = []
        for server_name, server_cfg in config.mcpServers.items():
            if not server_cfg.enabled:
                continue
            try:
                params = StdioServerParameters(
                    command=server_cfg.command,
                    args=server_cfg.args,
                    env=server_cfg.env or None,
                )
                read_stream, write_stream = await self._stack.enter_async_context(
                    stdio_client(params)
                )
                session = await self._stack.enter_async_context(
                    ClientSession(read_stream, write_stream)
                )
                await session.initialize()
                self._sessions[server_name] = session
                registered.extend(
                    await self.register_session_tools(server_name, session, registry)
                )
            except Exception as exc:
                self.errors[server_name] = f"{type(exc).__name__}: {exc}"

        return registered

    @staticmethod
    def _format_mcp_result(result: Any) -> str:
        content = getattr(result, "content", None)
        if not content:
            return json.dumps({"result": str(result)})
        parts: list[str] = []
        for item in content:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(parts)

    async def register_session_tools(
        self,
        server_name: str,
        session: Any,
        registry: ToolRegistry,
    ) -> list[str]:
        """Query `session.list_tools()` and register each tool into `registry`."""
        tools_response = await session.list_tools()
        tools_list = getattr(tools_response, "tools", []) or []
        registered: list[str] = []

        for tool in tools_list:
            tool_name = getattr(tool, "name", "")
            if not tool_name:
                continue
            full_name = f"mcp__{server_name}__{tool_name}"
            description = (
                getattr(tool, "description", None)
                or f"MCP tool {tool_name} ({server_name})"
            )
            schema = getattr(tool, "inputSchema", None) or {"type": "object", "properties": {}}

            async def _call_mcp(
                arguments: dict[str, Any],
                _session: Any = session,
                _tool_name: str = tool_name,
            ) -> str:
                res = await _session.call_tool(_tool_name, arguments)
                return self._format_mcp_result(res)

            registry.register_tool(
                name=full_name,
                description=description,
                parameters_schema=schema,
                handler=_call_mcp,
            )
            registered.append(full_name)

        return registered
