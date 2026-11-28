"""Async engine / session factory."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

from sqlalchemy import event
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.database.base import Base


def create_engine(database_url: str) -> AsyncEngine:
    url = make_url(database_url)
    if url.drivername.startswith("sqlite") and url.database and url.database != ":memory:":
        Path(url.database).parent.mkdir(parents=True, exist_ok=True)
    engine = create_async_engine(database_url, future=True)
    if url.drivername.startswith("sqlite"):

        @event.listens_for(engine.sync_engine, "connect")
        def _fk_on(dbapi_conn, _rec):  # type: ignore[no-untyped-def]
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

    return engine


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


async def create_all(engine: AsyncEngine) -> None:
    import src.database.models  # noqa: F401  (register models)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def session_scope(factory: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def ensure_schema(engine: AsyncEngine, *, production: bool) -> list[str]:
    """Create missing tables and handle columns added by newer versions of the app.

    Development: missing NULLABLE columns are added automatically (so an older dev database keeps working).
    Production: never alters the schema implicitly - fails fast and tells the operator to run Alembic.
    Returns the list of "table.column" entries that were missing.
    """
    from sqlalchemy import inspect

    import src.database.models  # noqa: F401
    from src.core.exceptions import ConfigurationError

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        def find_missing(sync_conn):  # type: ignore[no-untyped-def]
            insp = inspect(sync_conn)
            missing = []
            for table in Base.metadata.sorted_tables:
                have = {c["name"] for c in insp.get_columns(table.name)}
                missing += [(table, col) for col in table.columns if col.name not in have]
            return missing

        missing = await conn.run_sync(find_missing)
        if not missing:
            return []
        names = [f"{t.name}.{c.name}" for t, c in missing]
        if production:
            raise ConfigurationError(
                "Database schema is outdated (missing: "
                + ", ".join(names)
                + "). Run: alembic upgrade head"
            )
        for table, col in missing:
            if not col.nullable and col.default is None and col.server_default is None:
                raise ConfigurationError(
                    f"Cannot auto-add required column {table.name}.{col.name}; run: alembic upgrade head"
                )
            ddl = col.type.compile(dialect=engine.dialect)
            await conn.exec_driver_sql(f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {ddl}')
        return names
