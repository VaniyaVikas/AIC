"""Checkpointer factory: PostgreSQL (production), SQLite (dev) or in-memory (tests)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from sqlalchemy.engine import make_url

from src.core.config import Settings


def postgres_dsn(settings: Settings) -> str | None:
    """psycopg-style DSN if the app is configured for PostgreSQL, else None."""
    if settings.checkpoint_postgres_url:
        return settings.checkpoint_postgres_url
    url = make_url(settings.database_url)
    if url.get_backend_name() == "postgresql":
        return url.set(drivername="postgresql").render_as_string(hide_password=False)
    return None


@asynccontextmanager
async def open_checkpointer(settings: Settings) -> AsyncIterator[Any]:
    path = settings.checkpoint_db_path
    if path == ":memory:":
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()
        return
    if dsn := postgres_dsn(settings):
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(dsn) as saver:
            await saver.setup()  # idempotent: creates LangGraph checkpoint tables
            yield saver
        return
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        yield saver
