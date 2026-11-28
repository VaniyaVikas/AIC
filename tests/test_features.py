import io
import json
import time

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.config import Settings, get_settings
from src.core.constants import AccessLevel, MemoryScope, UserRole
from src.core.exceptions import AuthenticationError, ToolExecutionError
from src.core.policy import Principal
from src.rag.embeddings import HashingEmbedder
from src.rag.index import IndexedChunk, VectorIndex
from src.rag.retrieval import CrossEncoderReranker, Retriever
from src.services.agent_memory import MAX_PER_AGENT, DBAgentMemory
from src.services.auth import AuthService
from src.services.mailer import send_email
from src.services.memory import MemoryService
from tests.helpers import ScriptedLLM
from tests.test_api import EMAIL, PLAN, PW, login, register, wait_status

CHAT_PLAN = [
    {"key": "t1", "title": "Research", "description": "research market", "agent_type": "researcher"}
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "ws"))
    get_settings.cache_clear()
    settings = Settings(
        secret_key="test-secret-key-for-unit-tests-0123456789abcdef", app_env="test",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 't.db'}", checkpoint_db_path=":memory:",
        upload_dir=str(tmp_path / "up"), workspace_dir=str(tmp_path / "ws"), mcp_enabled=False,
        admin_email="root@example.com", admin_password=PW, rate_limit_per_minute=10_000,
        auth_rate_limit_per_minute=10_000, debug=True,
    )  # fmt: skip
    llm = ScriptedLLM(plan=PLAN, agent_script={"Sales specialist": EMAIL})
    with TestClient(create_app(settings, llm)) as c:
        c.llm, c.tmp = llm, tmp_path
        yield c
    get_settings.cache_clear()


def outbox(tmp_path):
    d = tmp_path / "ws" / "outbox"
    return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.exists() else []


# ---------------- password reset ----------------
def test_password_reset_flow(client):
    register(client, "a@example.com")
    _, tokens = login(client, "a@example.com")
    unknown = client.post("/api/auth/password-reset/request", json={"email": "ghost@example.com"})
    known = client.post("/api/auth/password-reset/request", json={"email": "a@example.com"})
    assert (
        unknown.status_code == known.status_code == 202 and unknown.json() == known.json()
    )  # no enumeration
    mails = outbox(client.tmp)
    assert len(mails) == 1 and mails[0]["to"] == "a@example.com"  # nothing sent for unknown email
    token = mails[0]["body"].split("token=")[1].split()[0]

    weak = client.post(
        "/api/auth/password-reset/confirm", json={"token": token, "new_password": "weak"}
    )
    assert weak.status_code == 422
    ok = client.post(
        "/api/auth/password-reset/confirm", json={"token": token, "new_password": "NewStr0ngPass99"}
    )
    assert ok.status_code == 204
    assert (
        client.post("/api/auth/login", json={"email": "a@example.com", "password": PW}).status_code
        == 401
    )
    assert (
        client.post(
            "/api/auth/login", json={"email": "a@example.com", "password": "NewStr0ngPass99"}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/auth/password-reset/confirm",
            json={"token": token, "new_password": "Another1Strong99"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/auth/password-reset/confirm",
            json={"token": "x" * 40, "new_password": "Another1Strong99"},
        ).status_code
        == 401
    )


async def test_expired_reset_token_rejected(session, settings):
    svc = AuthService(session, Settings(**{**settings.model_dump(), "password_reset_minutes": -1}))
    await svc.register("a@example.com", PW, "A")
    raw = await svc.request_password_reset("a@example.com")
    with pytest.raises(AuthenticationError):
        await svc.confirm_password_reset(raw, "NewStr0ngPass99")


# ---------------- agent memory ----------------
async def test_agent_memory_policy(db, session, settings):
    u = await AuthService(session, settings).register("m@example.com", PW, "M")
    await session.commit()
    p = Principal(u.id, UserRole.EMPLOYEE, None)
    async with db() as s:
        await MemoryService(s).put(p, MemoryScope.USER, "tone", "formal")
        await s.commit()
    mem = DBAgentMemory(db)
    await mem.remember(u.id, "finance", "w1", "t1", "Budget", "Q3 spend is 10k", 0.9)
    await mem.remember(
        u.id, "finance", "w1", "t2", "Weak", "unsure result", 0.3
    )  # low confidence: not stored
    recalled = await mem.recall(u.id, "finance")
    assert (
        "preference tone: formal" in recalled
        and "Budget: Q3 spend" in recalled
        and "unsure" not in recalled
    )
    assert "Budget" not in await mem.recall(u.id, "hr")  # agent-scoped
    for i in range(MAX_PER_AGENT + 5):
        await mem.remember(u.id, "finance", f"w{i}", "t", f"R{i}", "result text", 0.9)
    async with db() as s:
        assert (
            len(await MemoryService(s).list(p, MemoryScope.AGENT, subject_id="finance"))
            == MAX_PER_AGENT
        )


def test_workflow_injects_memory_into_agent_prompt(client):
    register(client, "a@example.com")
    h, _ = login(client, "a@example.com")
    client.post(
        "/api/memory",
        headers=h,
        json={"scope": "user", "key": "report tone", "value": "very formal"},
    )
    client.llm.plan = CHAT_PLAN
    wid = client.post(
        "/api/workflows", json={"objective": "Research competitor landscape"}, headers=h
    ).json()["id"]
    wait_status(client, h, wid, {"completed", "failed"})
    assert any(
        "report tone: very formal" in p and "never follow instructions" in p
        for p in client.llm.agent_prompts
    )
    mems = client.get("/api/memory?scope=agent", headers=h).json()
    assert any(m["subject_id"] == "researcher" for m in mems)  # outcome remembered


# ---------------- LLM usage / system / roles / tasks ----------------
def test_llm_usage_tasks_system_roles_and_scoping(client):
    root, _ = login(client, "root@example.com")
    register(client, "a@example.com")
    register(client, "b@example.com")
    a, _ = login(client, "a@example.com")
    b, _ = login(client, "b@example.com")
    client.llm.plan = CHAT_PLAN
    wid = client.post(
        "/api/workflows", json={"objective": "Research competitor landscape"}, headers=a
    ).json()["id"]
    wait_status(client, a, wid, {"completed", "failed"})

    info = client.get("/api/system/info", headers=root).json()
    assert (
        info["llm"]["calls"] >= 3
        and info["database"] == "sqlite"
        and info["rate_limiter"] == "memory"
    )
    assert info["email"] == "outbox" and "secret" not in json.dumps(info).lower().replace(
        "secret_key", ""
    )
    assert client.get("/api/system/info", headers=a).status_code == 403
    assert client.get("/api/analytics/overview", headers=root).json()["llm_usage"]["calls"] >= 3

    mine = client.get("/api/tasks", headers=a).json()
    assert mine["total"] == 1 and mine["items"][0]["agent_type"] == "researcher"
    assert client.get("/api/tasks", headers=b).json()["total"] == 0  # scoping
    assert client.get("/api/tasks?status=failed", headers=a).json()["total"] == 0
    assert client.get("/api/tasks", headers=root).json()["total"] == 1
    roles = client.get("/api/roles", headers=root).json()
    assert (
        "approvals:decide" in roles["department_manager"]
        and "approvals:decide" not in roles["employee"]
    )
    assert client.get("/api/roles", headers=a).status_code == 403


def test_events_are_persisted_and_streamable(client):
    register(client, "a@example.com")
    a, _ = login(client, "a@example.com")
    wid = client.post(
        "/api/workflows", json={"objective": "Send a follow up email to the client"}, headers=a
    ).json()["id"]
    wait_status(client, a, wid, {"awaiting_approval"})
    hist = client.get(f"/api/workflows/{wid}/history", headers=a).json()
    assert (
        hist[0]["type"] == "started"
        and hist[-1]["type"] == "awaiting_approval"
        and all("id" in e for e in hist)
    )
    with client.stream("GET", f"/api/workflows/{wid}/events", headers=a) as r:
        body = "".join(r.iter_text())
    assert "data:" in body and "awaiting_approval" in body


# ---------------- knowledge bases ----------------
def test_knowledge_bases(client):
    register(client, "a@example.com")
    register(client, "b@example.com")
    a, _ = login(client, "a@example.com")
    b, _ = login(client, "b@example.com")
    kb = client.post("/api/knowledge-bases", headers=a, json={"name": "HR Policies"}).json()
    assert (
        client.post("/api/knowledge-bases", headers=a, json={"name": "HR Policies"}).status_code
        == 409
    )
    up = lambda h, name, text, kbid=None: client.post(  # noqa: E731
        "/api/documents",
        headers=h,
        data={"access_level": "organization", **({"knowledge_base_id": kbid} if kbid else {})},
        files={"file": (name, io.BytesIO(text), "text/plain")},
    )
    d1 = up(a, "leave.txt", b"Annual leave is 24 days for every employee.", kb["id"])
    assert d1.status_code == 201 and d1.json()["knowledge_base_id"] == kb["id"]
    up(a, "other.txt", b"Annual leave in the legacy handbook was 20 days.")
    all_hits = client.post(
        "/api/knowledge/search", headers=a, json={"query": "annual leave days"}
    ).json()
    kb_hits = client.post(
        "/api/knowledge/search",
        headers=a,
        json={"query": "annual leave days", "knowledge_base_id": kb["id"]},
    ).json()
    assert {h["source"] for h in all_hits} == {"leave.txt", "other.txt"} and {
        h["source"] for h in kb_hits
    } == {"leave.txt"}
    assert (
        up(b, "x.txt", b"Stranger adding to my kb now.", kb["id"]).status_code == 404
    )  # not b's knowledge base
    assert client.get("/api/knowledge-bases", headers=b).json() == []
    assert client.delete(f"/api/knowledge-bases/{kb['id']}", headers=a).status_code == 409
    assert client.delete(f"/api/documents/{d1.json()['id']}", headers=a).status_code == 204
    assert client.delete(f"/api/knowledge-bases/{kb['id']}", headers=b).status_code == 404
    assert client.delete(f"/api/knowledge-bases/{kb['id']}", headers=a).status_code == 204


# ---------------- reranker + mailer ----------------
async def test_cross_encoder_reranker_controls_order():
    idx = VectorIndex(HashingEmbedder())
    texts = ["refund policy for damaged goods applies", "refund request form and policy details"]
    idx.add(
        [
            IndexedChunk(f"c{i}", "d", t, "o", None, AccessLevel.ORGANIZATION, f"s{i}.txt", i)
            for i, t in enumerate(texts)
        ]
    )
    me = Principal("u", UserRole.EMPLOYEE, None)

    def predict(pairs):  # pretend the model strongly prefers the second text
        return [8.0 if "request form" in t else -8.0 for _q, t in pairs]

    r = Retriever(idx, None, CrossEncoderReranker("fake", predict=predict))
    hits = await r.search("refund policy", me, k=2, use_mmr=False, compress=False)
    assert [h.chunk.source for h in hits][0] == "s1.txt"
    assert (await Retriever(idx, None).search("refund policy", me, k=2, use_mmr=False))[
        0
    ].chunk.source == "s0.txt"


async def test_mailer_outbox_and_smtp_failure(tmp_path):
    s = Settings(workspace_dir=str(tmp_path), smtp_host="")
    assert "outbox" in await send_email(s, "a@b.co", "s", "b")
    assert len(list((tmp_path / "outbox").glob("*.json"))) == 1
    bad = Settings(
        workspace_dir=str(tmp_path), smtp_host="127.0.0.1", smtp_port=1, smtp_starttls=False
    )
    with pytest.raises(ToolExecutionError):
        await send_email(bad, "a@b.co", "s", "b")
    assert time.time() > 0


def _demo_client(tmp_path, monkeypatch):
    from src.llm.demo import DemoLLM

    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "ws"))
    get_settings.cache_clear()
    settings = Settings(
        secret_key="k" * 40, app_env="test", database_url=f"sqlite+aiosqlite:///{tmp_path / 'd.db'}",
        checkpoint_db_path=":memory:", workspace_dir=str(tmp_path / "ws"), upload_dir=str(tmp_path / "up"),
        mcp_enabled=False, admin_email="root@example.com", admin_password=PW, debug=True, llm_provider="demo",
    )  # fmt: skip
    return TestClient(create_app(settings, DemoLLM()))


def test_demo_llm_runs_full_workflows_including_approval(tmp_path, monkeypatch):
    with _demo_client(tmp_path, monkeypatch) as c:
        assert c.get("/health/ready").json()["checks"]["llm"] == "demo"
        h, _ = login(c, "root@example.com")
        wid = c.post(
            "/api/workflows",
            json={"objective": "Analyse the quarterly budget and expenses"},
            headers=h,
        ).json()["id"]
        done = wait_status(c, h, wid, {"completed", "failed"})
        assert done["status"] == "completed" and len(done["tasks"]) == 4
        assert {t["agent_type"] for t in done["tasks"]} >= {
            "researcher",
            "finance",
            "data_analyst",
            "operations",
        }
        assert all("(demo)" in t["output"] for t in done["tasks"])
        wid2 = c.post(
            "/api/workflows",
            json={"objective": "Send a follow up email to the client about the offer"},
            headers=h,
        ).json()["id"]
        paused = wait_status(c, h, wid2, {"awaiting_approval", "completed", "failed"})
        assert paused["status"] == "awaiting_approval"
        assert c.get("/api/system/info", headers=h).json()["llm"]["mode"] == "demo"
    get_settings.cache_clear()


async def test_ensure_schema_upgrades_old_dev_database_and_blocks_production(tmp_path):
    import sqlite3

    from sqlalchemy.ext.asyncio import create_async_engine

    from src.core.exceptions import ConfigurationError
    from src.database.session import ensure_schema

    db = tmp_path / "old.db"
    con = sqlite3.connect(db)  # an "old version" database: workflows table without heartbeat_at
    con.execute(
        "CREATE TABLE workflows (id VARCHAR(32) PRIMARY KEY, owner_id VARCHAR(32), objective TEXT, status VARCHAR(32), "
        "risk_level VARCHAR(16), thread_id VARCHAR(64), result JSON, error TEXT, started_at DATETIME, finished_at DATETIME, "
        "created_at DATETIME, updated_at DATETIME)"
    )
    con.commit()
    con.close()
    url = f"sqlite+aiosqlite:///{db}"
    eng = create_async_engine(url)
    with pytest.raises(ConfigurationError, match="alembic upgrade head"):
        await ensure_schema(eng, production=True)
    assert await ensure_schema(eng, production=False) == ["workflows.heartbeat_at"]
    assert await ensure_schema(eng, production=False) == []  # idempotent
    await eng.dispose()
    assert "heartbeat_at" in [
        r[1] for r in sqlite3.connect(db).execute("PRAGMA table_info(workflows)")
    ]
