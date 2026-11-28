"""MCP server: read-only SQL access to a SQLite database (SELECT only)."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path

from mcp.server.mcpserver import MCPServer

MAX_ROWS = 200
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b",
    re.I,
)


class SQLRejectedError(ValueError):
    pass


def validate_read_only_sql(sql: str) -> str:
    """Allow exactly one SELECT/WITH statement; reject everything else."""
    cleaned = sql.strip().rstrip(";").strip()
    if not cleaned:
        raise SQLRejectedError("Empty query")
    if ";" in cleaned:
        raise SQLRejectedError("Multiple statements are not allowed")
    if "--" in cleaned or "/*" in cleaned:
        raise SQLRejectedError("SQL comments are not allowed")
    if not re.match(r"^(select|with)\b", cleaned, re.I):
        raise SQLRejectedError("Only SELECT queries are allowed")
    if _FORBIDDEN.search(cleaned):
        raise SQLRejectedError("Query contains forbidden keywords")
    return cleaned


def run_query(db_path: Path, sql: str) -> list[dict]:
    cleaned = validate_read_only_sql(sql)
    # mode=ro enforces read-only at the SQLite level as a second line of defence
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        rows = conn.execute(cleaned).fetchmany(MAX_ROWS)
        return [dict(r) for r in rows]
    finally:
        conn.close()


_PG_FORBIDDEN = re.compile(
    r"\b(pg_read_file|pg_read_binary_file|pg_ls_dir|lo_import|lo_export|dblink|pg_sleep|"
    r"set_config|pg_terminate_backend|copy)\b",
    re.I,
)


def run_query_pg(dsn: str, sql: str) -> list[dict]:
    """PostgreSQL read-only execution: read-only transaction + statement timeout + row cap.

    For production, point `dsn` at a dedicated role that only has SELECT on approved tables.
    """
    import psycopg
    from psycopg.rows import dict_row

    cleaned = validate_read_only_sql(sql)
    if _PG_FORBIDDEN.search(cleaned):
        raise SQLRejectedError("Query contains forbidden functions")
    with psycopg.connect(
        dsn, autocommit=False, row_factory=dict_row,
        options="-c default_transaction_read_only=on -c statement_timeout=5000",
    ) as conn:  # fmt: skip
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(cleaned)  # type: ignore[arg-type]
            rows = cur.fetchmany(MAX_ROWS)
        conn.rollback()
        return [dict(r) for r in rows]


def build_server(target: Path | str) -> MCPServer:
    """`target` is a SQLite file path or a PostgreSQL DSN (postgresql://...)."""
    server = MCPServer("aic-database")
    is_pg = isinstance(target, str) and target.startswith("postgresql")

    def run(sql: str) -> list[dict]:
        return run_query_pg(str(target), sql) if is_pg else run_query(Path(target), sql)

    @server.tool()
    def query(sql: str) -> list[dict]:
        """Run a read-only SELECT query (max 200 rows)."""
        return run(sql)

    @server.tool()
    def list_tables() -> list[str]:
        """List tables in the database."""
        if is_pg:
            rows = run(
                "SELECT table_name AS name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1"
            )
        else:
            rows = run("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
        return [r["name"] for r in rows]

    return server


if __name__ == "__main__":
    dsn = os.environ.get("AIC_READONLY_DSN", "")
    build_server(dsn if dsn else Path(os.environ.get("AIC_READONLY_DB", "./data/aic.db"))).run(
        "stdio"
    )
