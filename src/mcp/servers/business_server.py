"""MCP server: static business information (company profile, departments, policies)."""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

COMPANY = {
    "name": "AIC Enterprise Demo Co.",
    "departments": ["HR", "Sales", "Finance", "Marketing", "Customer Support", "Operations"],
    "working_hours": "Mon-Fri 09:00-18:00",
}
POLICIES = {
    "expense": "Expenses above 500 USD require manager approval.",
    "email": "External emails require human approval before sending.",
    "data": "Customer data must never leave approved systems.",
}


def build_server() -> MCPServer:
    server = MCPServer("aic-business")

    @server.tool()
    def company_profile() -> dict:
        """Return the company profile."""
        return COMPANY

    @server.tool()
    def get_policy(topic: str) -> str:
        """Return a company policy by topic (expense, email, data)."""
        key = topic.strip().lower()
        if key not in POLICIES:
            raise ValueError(f"Unknown policy topic. Available: {', '.join(sorted(POLICIES))}")
        return POLICIES[key]

    return server


if __name__ == "__main__":
    build_server().run("stdio")
