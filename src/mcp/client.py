"""MCP client manager: connect, discover, invoke (with allowlist, permissions, timeouts)."""

from __future__ import annotations

import asyncio
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict

from mcp import ClientSession, StdioServerParameters
from src.core.constants import Permission, RiskLevel
from src.core.exceptions import ResourceNotFoundError, ToolExecutionError
from src.core.logging import get_logger
from src.core.policy import Principal
from src.tools.base import ToolRegistry, ToolSpec

log = get_logger(__name__)


@dataclass
class MCPToolPolicy:
    """Explicit allowlist entry: only listed tools of a server are exposed."""

    permission: Permission = Permission.TOOLS_EXECUTE
    risk: RiskLevel = RiskLevel.LOW


@dataclass
class MCPServerConfig:
    name: str
    module: str  # python module run with `-m`
    env: dict[str, str] = field(default_factory=dict)
    allowed_tools: dict[str, MCPToolPolicy] = field(default_factory=dict)
    timeout: float = 30.0


@dataclass
class _Conn:
    session: ClientSession
    tools: dict[str, dict[str, Any]]


class _AnyArgs(BaseModel):
    model_config = ConfigDict(extra="allow")


class MCPClientManager:
    def __init__(self) -> None:
        self._configs: dict[str, MCPServerConfig] = {}
        self._conns: dict[str, _Conn] = {}
        self._stack = AsyncExitStack()
        self._errors: dict[str, str] = {}

    def add_config(self, cfg: MCPServerConfig) -> None:
        self._configs[cfg.name] = cfg

    async def connect(self, name: str) -> list[str]:
        cfg = self._configs[name]
        params = StdioServerParameters(
            command=sys.executable, args=["-m", cfg.module], env=_child_env(cfg.env)
        )
        try:
            read, write = await self._stack.enter_async_context(stdio_client(params))
            session = await self._stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), timeout=cfg.timeout)
            listed = await asyncio.wait_for(session.list_tools(), timeout=cfg.timeout)
        except Exception as exc:
            self._errors[name] = type(exc).__name__
            log.error("mcp_connect_failed", server=name, error=type(exc).__name__)
            raise ToolExecutionError(f"Could not connect to MCP server '{name}'") from exc
        tools = {
            t.name: {"description": t.description or "", "schema": t.input_schema}
            for t in listed.tools
            if t.name in cfg.allowed_tools  # allowlist: unlisted tools are never exposed
        }
        self._conns[name] = _Conn(session, tools)
        self._errors.pop(name, None)
        return list(tools)

    async def connect_all(self) -> None:
        for name in self._configs:
            try:
                await self.connect(name)
            except ToolExecutionError:
                continue

    def discovered(self, name: str) -> dict[str, dict[str, Any]]:
        if name not in self._conns:
            raise ResourceNotFoundError(f"MCP server not connected: {name}")
        return self._conns[name].tools

    async def call_tool(self, server: str, tool: str, arguments: dict[str, Any]) -> str:
        conn = self._conns.get(server)
        if conn is None or tool not in conn.tools:
            raise ResourceNotFoundError(f"MCP tool not available: {server}.{tool}")
        timeout = self._configs[server].timeout
        try:
            res = await asyncio.wait_for(conn.session.call_tool(tool, arguments), timeout=timeout)
        except TimeoutError as exc:
            raise ToolExecutionError(f"MCP tool timed out: {server}.{tool}") from exc
        text = "\n".join(getattr(c, "text", "") for c in res.content)  # type: ignore[union-attr]
        if getattr(res, "is_error", False):
            raise ToolExecutionError(text or "MCP tool error")
        return text

    async def health(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name in self._configs:
            conn = self._conns.get(name)
            if conn is None:
                out[name] = (
                    f"error:{self._errors[name]}" if name in self._errors else "disconnected"
                )
                continue
            try:
                await asyncio.wait_for(conn.session.list_tools(), timeout=5)
                out[name] = "connected"
            except Exception:
                out[name] = "error"
        return out

    def register_into(self, registry: ToolRegistry) -> None:
        """Expose connected MCP tools through the unified ToolRegistry (so policies apply)."""
        for server, conn in self._conns.items():
            policy_map = self._configs[server].allowed_tools
            for tool_name, info in conn.tools.items():
                pol = policy_map[tool_name]

                async def handler(args: BaseModel, _p: Principal, s=server, t=tool_name) -> str:  # type: ignore[no-untyped-def]
                    return await self.call_tool(s, t, args.model_dump())

                registry.register(
                    ToolSpec(
                        name=f"{server}.{tool_name}",
                        description=info["description"],
                        args_model=_AnyArgs,
                        handler=handler,
                        permission=pol.permission,
                        risk=pol.risk,
                        source=f"mcp:{server}",
                    )
                )

    async def close(self) -> None:
        await self._stack.aclose()
        self._conns.clear()


def _child_env(extra: dict[str, str]) -> dict[str, str]:
    import os

    keep = {
        k: v for k, v in os.environ.items() if k in {"PATH", "SYSTEMROOT", "PYTHONPATH", "HOME"}
    }
    return {**keep, **extra}


def default_server_configs(workspace: str, db_path: str, dsn: str = "") -> list[MCPServerConfig]:
    low = MCPToolPolicy()
    return [
        MCPServerConfig(
            "files", "src.mcp.servers.files_server", {"AIC_WORKSPACE": workspace},
            {"list_files": low, "read_file": low,
             "write_file": MCPToolPolicy(Permission.TOOLS_EXECUTE, RiskLevel.MEDIUM)},
        ),
        MCPServerConfig(
            "database", "src.mcp.servers.database_server",
            {"AIC_READONLY_DSN": dsn} if dsn else {"AIC_READONLY_DB": db_path},
            {"query": low, "list_tables": low},
        ),
        MCPServerConfig(
            "business", "src.mcp.servers.business_server", {},
            {"company_profile": low, "get_policy": low},
        ),
        MCPServerConfig(
            "utility", "src.mcp.servers.utility_server", {},
            {"calculate": low, "text_stats": low, "utc_now": low},
        ),
    ]  # fmt: skip
