"""Integration tests against REAL services. Skipped unless the env vars below are set:

  AIC_TEST_PG_URL=postgresql+asyncpg://user:pass@host/db   (database is wiped by these tests!)
  AIC_TEST_REDIS_URL=redis://localhost:6379/0
SMTP uses an in-process aiosmtpd server and always runs.
"""

import asyncio
import os
import socket
import subprocess
import sys

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from src.core.config import Settings, get_settings
from src.core.constants import UserRole
from src.core.exceptions import RateLimitExceededError
from src.core.policy import Principal
from src.core.rate_limit import RedisRateLimiter
from src.database.base import Base
from src.database.session import create_all, create_session_factory
from src.graph.checkpoint import open_checkpointer
from src.mcp.client import MCPClientManager, default_server_configs
from src.mcp.servers.database_server import SQLRejectedError, run_query_pg
from src.services.approvals import ApprovalService
from src.services.auth import AuthService
from src.services.mailer import send_email
from src.services.rag import RAGService
from src.services.workflow import WorkflowManager
from src.tools.base import ToolRegistry
from src.tools.builtin import register_builtin_tools
from tests.helpers import ScriptedLLM

PG_URL = os.environ.get("AIC_TEST_PG_URL", "")
REDIS_URL = os.environ.get("AIC_TEST_REDIS_URL", "")
PW = "Str0ngPassword1"
needs_pg = pytest.mark.skipif(not PG_URL, reason="AIC_TEST_PG_URL not set")
needs_redis = pytest.mark.skipif(not REDIS_URL, reason="AIC_TEST_REDIS_URL not set")
EMAIL = {"action": "tool", "tool": "send_email",
         "arguments": {"to": "c@example.com", "subject": "Hi", "body": "Hello there"}}  # fmt: skip
PLAN = [{"key": "t1", "title": "Follow up", "description": "email client", "agent_type": "sales"}]


def _psycopg_dsn(url: str) -> str:
    return url.replace("+asyncpg", "")


@pytest_asyncio.fixture
async def pg():
    engine = create_async_engine(PG_URL)
    async with engine.begin() as c:
        await c.run_sync(Base.metadata.drop_all)
        await c.execute(
            text(
                "DROP TABLE IF EXISTS checkpoints, checkpoint_blobs, checkpoint_writes, checkpoint_migrations CASCADE"
            )
        )
    await create_all(engine)
    yield create_session_factory(engine), engine
    await engine.dispose()


@needs_pg
async def test_postgres_full_approval_workflow_with_postgres_checkpointer(
    pg, tmp_path, monkeypatch
):
    factory, _ = pg
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "ws"))
    get_settings.cache_clear()
    settings = Settings(
        secret_key="k" * 40, database_url=PG_URL, checkpoint_db_path="ignored", app_env="test",
        workspace_dir=str(tmp_path / "ws"), upload_dir=str(tmp_path / "up"), workflow_task_timeout_seconds=10,
    )  # fmt: skip
    async with factory() as s:
        auth = AuthService(s, settings)
        emp = await auth.register("emp@example.com", PW, "emp")
        mgr_u = await auth.register("mgr@example.com", PW, "mgr", role=UserRole.DEPARTMENT_MANAGER)
        await s.commit()
    emp_p, mgr_p = (
        Principal(emp.id, UserRole.EMPLOYEE),
        Principal(mgr_u.id, UserRole.DEPARTMENT_MANAGER),
    )
    tools = ToolRegistry()
    register_builtin_tools(tools)
    llm = ScriptedLLM(plan=PLAN, agent_script={"Sales specialist": EMAIL})
    async with open_checkpointer(settings) as saver:
        assert type(saver).__name__ == "AsyncPostgresSaver"
        mgr = WorkflowManager(factory, settings, llm, tools, saver)
        wf = await mgr.start(emp_p, "Send a follow up email to the client about the offer")
        await mgr.wait(wf.id, 30)
        async with factory() as s:
            from src.database.models import Approval, Workflow

            assert (await s.get(Workflow, wf.id)).status == "awaiting_approval"
            approval = (await s.execute(text("select id from approvals"))).scalar_one()
            await ApprovalService(s, settings).decide(mgr_p, approval, True, "ok")
            await s.commit()
        assert await mgr.resume(wf.id)
        await mgr.wait(wf.id, 30)
        async with factory() as s:
            assert (await s.get(Workflow, wf.id)).status == "completed"
            assert (await s.get(Approval, approval)).status == "approved"
            n = (await s.execute(text("select count(*) from checkpoints"))).scalar_one()
            assert n > 0  # state lives in Postgres
            assert (await s.execute(text("select count(*) from workflow_events"))).scalar_one() > 5
        assert len(list((tmp_path / "ws" / "outbox").glob("*.json"))) == 1
    get_settings.cache_clear()


@needs_pg
async def test_postgres_rag_ingest_and_access_control(pg, settings):
    factory, _ = pg
    from src.rag.embeddings import HashingEmbedder
    from src.rag.index import VectorIndex

    async with factory() as s:
        auth = AuthService(s, settings)
        a, b = (
            await auth.register("a@example.com", PW, "a"),
            await auth.register("b@example.com", PW, "b"),
        )
        pa, pb = Principal(a.id, UserRole.EMPLOYEE), Principal(b.id, UserRole.EMPLOYEE)
        svc = RAGService(s, VectorIndex(HashingEmbedder()), settings)
        await svc.ingest(pa, "p.txt", b"Annual leave is 24 days per year for staff.")
        await s.commit()
        assert await svc.search(pa, "annual leave") and not await svc.search(pb, "annual leave")
        fresh = RAGService(s, VectorIndex(HashingEmbedder()), settings)
        assert await fresh.rebuild_index() >= 1  # rebuild from Postgres


@needs_pg
def test_postgres_readonly_sql_and_mcp_server(pg):
    dsn = _psycopg_dsn(PG_URL)
    assert run_query_pg(dsn, "SELECT 1 AS one") == [{"one": 1}]
    for bad in [
        "DELETE FROM users",
        "SELECT 1; DROP TABLE users",
        "SELECT pg_read_file('/etc/passwd')",
        "WITH d AS (DELETE FROM users RETURNING *) SELECT * FROM d",
        "COPY users TO '/tmp/x'",
    ]:
        with pytest.raises(SQLRejectedError):
            run_query_pg(dsn, bad)

    async def via_mcp():
        mgr = MCPClientManager()
        cfgs = [c for c in default_server_configs("/tmp/ws", "", dsn) if c.name == "database"]
        mgr.add_config(cfgs[0])
        try:
            await mgr.connect_all()
            tables = await mgr.call_tool("database", "list_tables", {})
            assert "users" in tables and "workflows" in tables
            assert "one" in await mgr.call_tool("database", "query", {"sql": "SELECT 1 AS one"})
            with pytest.raises(Exception):  # noqa: B017
                await mgr.call_tool("database", "query", {"sql": "DROP TABLE users"})
        finally:
            await mgr.close()

    asyncio.run(via_mcp())


@needs_pg
def test_alembic_upgrade_on_postgres():
    env = {**os.environ, "DATABASE_URL": PG_URL}
    drop = subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio;from sqlalchemy.ext.asyncio import create_async_engine as c;from sqlalchemy import text\n"
            "async def m():\n e=c(%r)\n async with e.begin() as x:\n  await x.execute(text('DROP SCHEMA public CASCADE'));await x.execute(text('CREATE SCHEMA public'))\n await e.dispose()\n"
            "asyncio.run(m())" % PG_URL,
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert drop.returncode == 0, drop.stderr
    up = subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        env=env,
        capture_output=True,
        text=True,
    )
    chk = subprocess.run(
        [sys.executable, "-m", "alembic", "check"], env=env, capture_output=True, text=True
    )
    assert up.returncode == 0, up.stderr
    assert chk.returncode == 0 and "No new upgrade operations" in chk.stdout, (
        chk.stdout + chk.stderr
    )


@needs_redis
async def test_redis_rate_limiter_shared_between_instances():
    a = RedisRateLimiter(REDIS_URL, 3, 60, prefix=f"t{os.getpid()}a")
    b = RedisRateLimiter(REDIS_URL, 3, 60, prefix=f"t{os.getpid()}a")  # "second worker", same Redis
    await a._r.delete(*[k async for k in a._r.scan_iter(f"{a.prefix}:*")] or ["none"])
    await a.acheck("ip1")
    await b.acheck("ip1")
    await a.acheck("ip1")
    with pytest.raises(RateLimitExceededError):
        await b.acheck("ip1")  # limit counted across both
    await b.acheck("ip2")
    await a.aclose()
    await b.aclose()


async def test_rate_limiter_degrades_when_redis_down():
    lim = RedisRateLimiter("redis://127.0.0.1:1/0", 2, 60)
    await lim.acheck("x")
    await lim.acheck("x")
    with pytest.raises(RateLimitExceededError):  # still enforced in-process
        await lim.acheck("x")
    await lim.aclose()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_real_smtp_delivery_and_approved_tool_uses_smtp(tmp_path, monkeypatch):
    from aiosmtpd.controller import Controller

    received = []

    class Handler:
        async def handle_DATA(self, server, session, envelope):  # noqa: N802
            received.append(envelope)
            return "250 OK"

    port = _free_port()
    ctl = Controller(Handler(), hostname="127.0.0.1", port=port)
    ctl.start()
    try:
        s = Settings(smtp_host="127.0.0.1", smtp_port=port, smtp_starttls=False, smtp_from="aic@test.local",
                     workspace_dir=str(tmp_path))  # fmt: skip
        assert "via SMTP" in await send_email(s, "client@example.com", "Offer", "Hello client")
        assert received and received[0].rcpt_tos == ["client@example.com"]
        assert b"Subject: Offer" in received[0].content and b"Hello client" in received[0].content
        assert not (tmp_path / "outbox").exists()
        # the approval-gated tool goes through the same mailer
        monkeypatch.setenv("SMTP_HOST", "127.0.0.1")
        monkeypatch.setenv("SMTP_PORT", str(port))
        monkeypatch.setenv("SMTP_STARTTLS", "false")
        get_settings.cache_clear()
        reg = ToolRegistry()
        register_builtin_tools(reg)
        res = await reg.execute("send_email", {"to": "x@example.com", "subject": "S", "body": "B"},
                                Principal("u", UserRole.EMPLOYEE), approved=True)  # fmt: skip
        assert res.ok and "SMTP" in res.output and len(received) == 2
    finally:
        ctl.stop()
        get_settings.cache_clear()


@needs_redis
def test_web_session_store_in_redis_is_shared_and_expires():
    from webui.store import RedisStore

    a, b = (
        RedisStore(REDIS_URL, ttl_seconds=60, prefix=f"t{os.getpid()}:"),
        RedisStore(REDIS_URL, ttl_seconds=60, prefix=f"t{os.getpid()}:"),
    )
    a.put("sid1", {"a": "access", "r": "refresh"})
    assert b.get("sid1") == {"a": "access", "r": "refresh"}  # another web instance sees it
    b.delete("sid1")
    assert a.get("sid1") is None and a.get(None) is None
    short = RedisStore(REDIS_URL, ttl_seconds=1, prefix=f"t{os.getpid()}x:")
    short.put("s", {"a": "1", "r": "2"})
    import time as _t

    _t.sleep(1.6)
    assert short.get("s") is None
