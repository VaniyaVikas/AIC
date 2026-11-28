"""MCP server: file operations strictly confined to a workspace directory."""

from __future__ import annotations

import os
from pathlib import Path

from mcp.server.mcpserver import MCPServer

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 100_000


class WorkspaceError(ValueError):
    pass


def resolve_in_workspace(root: Path, relative: str) -> Path:
    """Resolve `relative` under `root`; reject absolute paths, traversal, symlink escapes."""
    if not relative or "\x00" in relative:
        raise WorkspaceError("Invalid path")
    if Path(relative).is_absolute() or Path(relative).drive:
        raise WorkspaceError("Absolute paths are not allowed")
    root = root.resolve()
    target = (root / relative).resolve()
    if target != root and root not in target.parents:
        raise WorkspaceError("Path escapes the workspace")
    return target


def build_server(workspace: Path) -> MCPServer:
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    server = MCPServer("aic-files")

    @server.tool()
    def list_files(directory: str = ".") -> list[str]:
        """List files in a workspace directory."""
        d = resolve_in_workspace(workspace, directory) if directory != "." else workspace
        if not d.is_dir():
            raise WorkspaceError("Not a directory")
        return sorted(str(p.relative_to(workspace)) for p in d.iterdir())

    @server.tool()
    def read_file(path: str) -> str:
        """Read a UTF-8 text file from the workspace."""
        f = resolve_in_workspace(workspace, path)
        if not f.is_file():
            raise WorkspaceError("File not found")
        if f.stat().st_size > MAX_READ_BYTES:
            raise WorkspaceError("File too large")
        return f.read_text(encoding="utf-8", errors="replace")

    @server.tool()
    def write_file(path: str, content: str) -> str:
        """Write a UTF-8 text file inside the workspace (creates parent directories)."""
        if len(content.encode()) > MAX_WRITE_BYTES:
            raise WorkspaceError("Content too large")
        f = resolve_in_workspace(workspace, path)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}"

    return server


if __name__ == "__main__":
    build_server(Path(os.environ.get("AIC_WORKSPACE", "./data/workspace"))).run("stdio")
