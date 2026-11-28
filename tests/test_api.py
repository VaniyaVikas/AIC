import io
import time

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.core.config import Settings, get_settings
from tests.helpers import ScriptedLLM

PW = "Str0ngPassword1"
PLAN = [{"key": "t1", "title": "Follow up", "description": "email client", "agent_type": "sales"}]
EMAIL = {"action": "tool", "tool": "send_email",
         "arguments": {"to": "c@example.com", "subject": "Hi", "body": "Hello there"}}  # fmt: skip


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
    app = create_app(settings, llm)
    with TestClient(app) as c:
        c.app_llm = llm
        yield c
    get_settings.cache_clear()


def register(c, email, role=None, root=None):
    r = c.post("/api/auth/register", json={"email": email, "password": PW, "full_name": email})
    assert r.status_code == 201, r.text
    if role:
        c.patch(f"/api/users/{r.json()['id']}", json={"role": role}, headers=root)
    return r.json()


def login(c, email):
    r = c.post("/api/auth/login", json={"email": email, "password": PW})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()


def wait_status(c, h, wid, wanted, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        st = c.get(f"/api/workflows/{wid}", headers=h).json()
        if st["status"] in wanted:
            return st
        time.sleep(0.1)
    raise AssertionError(f"timeout, last status {st['status']}")


def test_health_and_security_headers(client):
    r = client.get("/health")
    assert (
        r.status_code == 200
        and r.headers["X-Content-Type-Options"] == "nosniff"
        and r.headers["X-Request-ID"]
    )
    ready = client.get("/health/ready").json()
    assert ready["checks"]["database"] == "ok" and ready["checks"]["llm"] == "configured"


def test_auth_flow_and_protection(client):
    assert client.get("/api/users").status_code == 401
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer junk"}).status_code == 401
    register(client, "a@example.com")
    h, tokens = login(client, "a@example.com")
    me = client.get("/api/auth/me", headers=h).json()
    assert me["email"] == "a@example.com" and me["role"] == "employee" and "password" not in str(me)
    assert client.get("/api/users", headers=h).status_code == 403  # employee lacks users:read
    assert (
        client.post(
            "/api/auth/login", json={"email": "a@example.com", "password": "bad"}
        ).status_code
        == 401
    )
    # refresh token cannot be used as bearer
    assert (
        client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {tokens['refresh_token']}"}
        ).status_code
        == 401
    )
    r2 = client.post("/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]})
    assert r2.status_code == 200
    assert (
        client.post(
            "/api/auth/refresh", json={"refresh_token": tokens["refresh_token"]}
        ).status_code
        == 401
    )
    weak = client.post(
        "/api/auth/register", json={"email": "w@example.com", "password": "weak", "full_name": "w"}
    )
    assert weak.status_code == 422 and "Weak password" in weak.json()["error"]["message"]
    bad = client.post(
        "/api/auth/register", json={"email": "nope", "password": PW, "full_name": "x"}
    )
    assert bad.status_code == 422 and bad.json()["error"]["code"] == "validation_failed"


def test_self_registration_cannot_escalate_and_admin_manages_roles(client):
    r = client.post(
        "/api/auth/register",
        json={"email": "x@example.com", "password": PW, "full_name": "x", "role": "super_admin"},
    )  # extra field ignored
    assert r.json()["role"] == "employee"
    root, _ = login(client, "root@example.com")
    uid = r.json()["id"]
    emp, _ = login(client, "x@example.com")
    assert client.patch(f"/api/users/{uid}", json={"role": "admin"}, headers=emp).status_code == 403
    assert (
        client.patch(f"/api/users/{uid}", json={"role": "admin"}, headers=root).json()["role"]
        == "admin"
    )
    audit = client.get("/api/audit?action=user.update", headers=root).json()
    assert audit["total"] >= 1


def test_full_workflow_with_human_approval_over_http(client, tmp_path):
    root, _ = login(client, "root@example.com")
    register(client, "emp@example.com")
    register(client, "mgr@example.com", "department_manager", root)
    emp, _ = login(client, "emp@example.com")
    mgr, _ = login(client, "mgr@example.com")

    r = client.post(
        "/api/workflows", json={"objective": "Send a follow up email to the client"}, headers=emp
    )
    assert r.status_code == 202
    wid = r.json()["id"]
    st = wait_status(client, emp, wid, {"awaiting_approval", "failed", "completed"})
    assert st["status"] == "awaiting_approval" and st["tasks"][0]["agent_type"] == "sales"

    # outsiders cannot see it; requester sees own approval, cannot decide it
    other = register(client, "other@example.com")
    oth, _ = login(client, "other@example.com")
    assert client.get(f"/api/workflows/{wid}", headers=oth).status_code == 404
    approvals = client.get("/api/approvals?status=pending", headers=emp).json()
    assert approvals["total"] == 1
    aid = approvals["items"][0]["id"]
    assert (
        client.post(
            f"/api/approvals/{aid}/decision", json={"approve": True}, headers=emp
        ).status_code
        == 403
    )
    assert not (tmp_path / "ws" / "outbox").exists()

    d = client.post(
        f"/api/approvals/{aid}/decision", json={"approve": True, "comment": "ok"}, headers=mgr
    )
    assert d.status_code == 200 and d.json()["status"] == "approved"
    assert (
        client.post(
            f"/api/approvals/{aid}/decision", json={"approve": True}, headers=mgr
        ).status_code
        == 409
    )
    done = wait_status(client, emp, wid, {"completed", "failed"})
    assert done["status"] == "completed"
    assert list((tmp_path / "ws" / "outbox").glob("*.json"))
    assert (
        "Workflow report"
        in client.get(f"/api/workflows/{wid}/report", headers=emp).json()["report"]
    )
    assert other["id"]
    ov = client.get("/api/analytics/overview", headers=emp).json()
    assert ov["workflows"]["completed"] == 1 and ov["pending_approvals"] == 0
    assert client.get("/api/reports", headers=emp).json()[0]["workflow_id"] == wid
    events = client.get(f"/api/workflows/{wid}/history", headers=emp).json()
    assert any(e["type"] == "awaiting_approval" for e in events)
    assert client.get("/api/notifications", headers=emp).json()


def test_dangerous_tool_cannot_be_executed_directly(client):
    register(client, "emp@example.com")
    emp, _ = login(client, "emp@example.com")
    r = client.post(
        "/api/tools/send_email/execute",
        headers=emp,
        json={"arguments": {"to": "a@b.co", "subject": "s", "body": "b"}},
    )
    assert r.status_code == 409 and r.json()["error"]["code"] == "approval_required"
    ok = client.post(
        "/api/tools/calculator/execute", headers=emp, json={"arguments": {"expression": "3*3"}}
    )
    assert ok.json()["output"] == "9"


def test_documents_upload_scoping_and_ask(client):
    root, _ = login(client, "root@example.com")
    register(client, "a@example.com")
    register(client, "b@example.com")
    a, _ = login(client, "a@example.com")
    b, _ = login(client, "b@example.com")
    up = client.post(
        "/api/documents",
        headers=a,
        data={"access_level": "private"},
        files={
            "file": (
                "../../policy.txt",
                io.BytesIO(b"Employees get 24 days of annual leave."),
                "text/plain",
            )
        },
    )
    assert up.status_code == 201 and up.json()["filename"] == "policy.txt"
    assert client.get("/api/documents", headers=b).json()["total"] == 0
    assert (
        client.post("/api/knowledge/search", headers=b, json={"query": "annual leave"}).json() == []
    )
    hits = client.post("/api/knowledge/search", headers=a, json={"query": "annual leave"}).json()
    assert hits and hits[0]["source"] == "policy.txt"
    assert client.delete(f"/api/documents/{up.json()['id']}", headers=b).status_code == 403
    exe = client.post(
        "/api/documents", headers=a, files={"file": ("evil.exe", io.BytesIO(b"MZ"), "x")}
    )
    assert exe.status_code == 422
    assert (
        client.post(
            "/api/documents", headers=a, files={"file": ("e.txt", io.BytesIO(b""), "x")}
        ).status_code
        == 422
    )
    assert client.get("/api/documents", headers=root).json()["total"] == 1


def test_conversation_privacy_and_workflow_mode(client):
    register(client, "a@example.com")
    register(client, "b@example.com")
    a, _ = login(client, "a@example.com")
    b, _ = login(client, "b@example.com")
    cid = client.post("/api/conversations", headers=a).json()["id"]
    assert client.get(f"/api/conversations/{cid}/messages", headers=b).status_code == 404
    r = client.post(
        f"/api/conversations/{cid}/messages",
        headers=a,
        json={"content": "Send a follow up email to the client", "mode": "workflow"},
    )
    assert r.status_code == 200 and r.json()["meta"]["workflow_id"]
    assert len(client.get(f"/api/conversations/{cid}/messages", headers=a).json()) == 2


def test_memory_is_private(client):
    register(client, "a@example.com")
    register(client, "b@example.com")
    a, _ = login(client, "a@example.com")
    b, _ = login(client, "b@example.com")
    m = client.post(
        "/api/memory", headers=a, json={"scope": "user", "key": "tone", "value": "formal"}
    )
    assert m.status_code == 201
    assert client.get("/api/memory?scope=user", headers=a).json()[0]["value"] == "formal"
    assert client.get("/api/memory?scope=user", headers=b).json() == []
    assert client.delete(f"/api/memory/{m.json()['id']}", headers=b).status_code == 403
    assert client.delete(f"/api/memory/{m.json()['id']}", headers=a).status_code == 204


def test_agents_and_pagination_and_metrics(client):
    root, _ = login(client, "root@example.com")
    agents = client.get("/api/agents", headers=root).json()
    assert len(agents) == 14 and {a["agent_type"] for a in agents} >= {
        "supervisor",
        "finance",
        "hr",
    }
    assert client.get("/api/agents/finance", headers=root).json()["executable"] is True
    assert client.get("/api/agents/nope", headers=root).status_code == 404
    assert client.get("/api/users?page=1&size=1", headers=root).json()["size"] == 1
    assert client.get("/api/monitoring/metrics", headers=root).json()["requests"] > 0
    assert client.get("/api/departments", headers=root).json()


def test_rate_limit_on_auth(tmp_path):
    settings = Settings(secret_key="k" * 40, app_env="test", database_url=f"sqlite+aiosqlite:///{tmp_path/'r.db'}",
                        checkpoint_db_path=":memory:", mcp_enabled=False, auth_rate_limit_per_minute=3, debug=True)  # fmt: skip
    with TestClient(create_app(settings, ScriptedLLM())) as c:
        codes = [
            c.post("/api/auth/login", json={"email": "a@example.com", "password": "x"}).status_code
            for _ in range(5)
        ]
    assert codes[:3] == [401, 401, 401] and codes[3:] == [429, 429]


def test_unhandled_errors_do_not_leak_internals(client):
    root, _ = login(client, "root@example.com")
    r = client.get("/api/workflows/does-not-exist", headers=root)
    assert r.status_code == 404 and "Traceback" not in r.text


def test_mcp_servers_connect_and_tools_listed(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "ws"))
    get_settings.cache_clear()
    settings = Settings(secret_key="k" * 40, app_env="test", database_url=f"sqlite+aiosqlite:///{tmp_path/'m.db'}",
                        checkpoint_db_path=":memory:", workspace_dir=str(tmp_path / "ws"), mcp_enabled=True,
                        admin_email="root@example.com", admin_password=PW, debug=True)  # fmt: skip
    with TestClient(create_app(settings, ScriptedLLM())) as c:
        root, _ = login(c, "root@example.com")
        servers = {s["name"]: s for s in c.get("/api/mcp/servers", headers=root).json()}
        assert set(servers) == {"files", "database", "business", "utility"}
        assert all(s["status"] == "connected" for s in servers.values()), servers
        tools = {t["name"] for t in c.get("/api/tools", headers=root).json()}
        assert {"utility.calculate", "files.read_file", "database.query", "send_email"} <= tools
        ok = c.post(
            "/api/tools/utility.calculate/execute",
            headers=root,
            json={"arguments": {"expression": "6*7"}},
        )
        assert ok.json()["ok"] and "42" in ok.json()["output"]
        bad = c.post(
            "/api/tools/files.read_file/execute",
            headers=root,
            json={"arguments": {"path": "../../etc/passwd"}},
        )
        assert bad.json()["ok"] is False
        wr = c.post(
            "/api/tools/database.query/execute",
            headers=root,
            json={"arguments": {"sql": "DROP TABLE users"}},
        )
        assert wr.json()["ok"] is False
        assert c.get("/health/ready").json()["checks"]["mcp"].count("connected") == 4
    get_settings.cache_clear()


def test_readiness_reports_unconfigured_llm(tmp_path):
    settings = Settings(secret_key="k" * 40, app_env="test", database_url=f"sqlite+aiosqlite:///{tmp_path/'u.db'}",
                        checkpoint_db_path=":memory:", mcp_enabled=False, groq_api_key="", debug=True)  # fmt: skip
    with TestClient(create_app(settings)) as c:  # no llm injected -> placeholder provider
        assert c.get("/health/ready").json()["checks"]["llm"] == "unconfigured"
        root_info = c.post("/api/workflows", json={"objective": "Research competitor pricing"})
        assert root_info.status_code == 401
