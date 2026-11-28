"""MCP server: approved utility tools (calculator, text statistics, time)."""

from __future__ import annotations

from datetime import UTC, datetime

from mcp.server.mcpserver import MCPServer

from src.tools.builtin import safe_eval


def build_server() -> MCPServer:
    server = MCPServer("aic-utility")

    @server.tool()
    def calculate(expression: str) -> float:
        """Evaluate an arithmetic expression safely."""
        return safe_eval(expression)

    @server.tool()
    def text_stats(text: str) -> dict:
        """Return word, character and sentence counts."""
        sentences = [s for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
        return {"words": len(text.split()), "characters": len(text), "sentences": len(sentences)}

    @server.tool()
    def utc_now() -> str:
        """Current UTC time (ISO 8601)."""
        return datetime.now(UTC).isoformat()

    return server


if __name__ == "__main__":
    build_server().run("stdio")
