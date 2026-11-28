import os

os.environ.setdefault("SECRET_KEY", "test-secret-key-for-unit-tests-0123456789abcdef")
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///:memory:"
os.environ["GROQ_API_KEY"] = ""

import pytest  # noqa: E402

from src.core.constants import UserRole  # noqa: E402
from src.core.policy import Principal  # noqa: E402


@pytest.fixture
def employee() -> Principal:
    return Principal("u-emp", UserRole.EMPLOYEE, "dept-1")


@pytest.fixture
def admin() -> Principal:
    return Principal("u-admin", UserRole.ADMIN, None)


@pytest.fixture
def viewer() -> Principal:
    return Principal("u-view", UserRole.VIEWER, "dept-1")


import pytest_asyncio  # noqa: E402

from src.core.config import Settings  # noqa: E402
from src.database.models import Department  # noqa: E402
from src.database.session import create_all, create_session_factory  # noqa: E402


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        secret_key="test-secret-key-for-unit-tests-0123456789abcdef",
        database_url="sqlite+aiosqlite:///:memory:",
        upload_dir=str(tmp_path / "uploads"), workspace_dir=str(tmp_path / "ws"),
        groq_api_key="", max_failed_logins=3,
    )  # fmt: skip


@pytest_asyncio.fixture
async def db(settings):
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import StaticPool

    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    from sqlalchemy import event

    @event.listens_for(engine.sync_engine, "connect")
    def _fk(c, _r):
        cur = c.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    await create_all(engine)
    factory = create_session_factory(engine)
    yield factory
    await engine.dispose()


@pytest_asyncio.fixture
async def session(db):
    async with db() as s:
        yield s
        await s.rollback()


@pytest_asyncio.fixture
async def dept(session) -> Department:
    d = Department(name="Finance")
    session.add(d)
    await session.flush()
    return d
