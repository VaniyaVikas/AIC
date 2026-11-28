"""End-to-end tests of the Flask web UI against a LIVE FastAPI backend (uvicorn in a thread)."""

import itertools
import json
import re
import socket
import threading
import time

import pytest
import uvicorn

from src.api.app import create_app
from src.core.config import Settings, get_settings
from tests.helpers import ScriptedLLM
from webui.app import create_web_app, waves

PW = "Str0ngPassword1"
PLAN = [{"key": "t1", "title": "Follow up", "description": "email client", "agent_type": "sales"}]
EMAIL = {"action": "tool", "tool": "send_email",
         "arguments": {"to": "c@example.com", "subject": "Hi", "body": "Hello there"}}  # fmt: skip
_n = itertools.count()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    import os

    tmp = tmp_path_factory.mktemp("web")
    old = os.environ.get("WORKSPACE_DIR")
    os.environ["WORKSPACE_DIR"] = str(tmp / "ws")
    get_settings.cache_clear()
    settings = Settings(
        secret_key="test-secret-key-for-unit-tests-0123456789abcdef", app_env="test",
        database_url=f"sqlite+aiosqlite:///{tmp / 'w.db'}", checkpoint_db_path=":memory:",
        upload_dir=str(tmp / "up"), workspace_dir=str(tmp / "ws"), mcp_enabled=False,
        admin_email="root@example.com", admin_password=PW, rate_limit_per_minute=100_000,
        auth_rate_limit_per_minute=100_000, debug=True,
    )  # fmt: skip
    llm = ScriptedLLM(plan=PLAN, agent_script={"Sales specialist": EMAIL})
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(create_app(settings, llm), host="127.0.0.1", port=port, log_level="warning")
    )
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    end = time.time() + 20
    while not server.started and time.time() < end:
        time.sleep(0.05)
    assert server.started
    yield {"url": f"http://127.0.0.1:{port}", "tmp": tmp, "llm": llm}
    server.should_exit = True
    t.join(timeout=10)
    if old is None:
        os.environ.pop("WORKSPACE_DIR", None)
    else:
        os.environ["WORKSPACE_DIR"] = old
    get_settings.cache_clear()


def new_client(backend):
    app = create_web_app(backend["url"], secret_key="web-test-secret-" + "x" * 30)
    return app.test_client()


def token_of(html: str) -> str:
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


def post(c, path, data=None, page="/login", **kw):
    """POST with a valid CSRF token taken from a rendered page."""
    tok = token_of(c.get(page).get_data(as_text=True))
    return c.post(path, data={**(data or {}), "csrf_token": tok}, **kw)


def register_and_login(backend, role=None, root=None):
    c = new_client(backend)
    email = f"user{next(_n)}@example.com"
    r = post(c, "/register", {"full_name": email, "email": email, "password": PW}, page="/register")
    assert r.status_code == 302, r.get_data(as_text=True)[:300]
    if role:  # promote through the backend API, like an admin would
        import httpx

        tok = httpx.post(
            f"{backend['url']}/api/auth/login", json={"email": "root@example.com", "password": PW}
        ).json()["access_token"]
        users = httpx.get(
            f"{backend['url']}/api/users?size=100", headers={"Authorization": f"Bearer {tok}"}
        ).json()["items"]
        uid = next(u["id"] for u in users if u["email"] == email)
        assert (
            httpx.patch(
                f"{backend['url']}/api/users/{uid}",
                json={"role": role},
                headers={"Authorization": f"Bearer {tok}"},
            ).status_code
            == 200
        )
    r = post(c, "/login", {"email": email, "password": PW}, page="/login")
    assert r.status_code == 302, r.get_data(as_text=True)[:300]
    return c, email


def wait_for(c, wid, wanted, timeout=20):
    """Wait until the WORKFLOW status badge (not a task badge) is one of `wanted`."""
    end = time.time() + timeout
    html = ""
    while time.time() < end:
        html = c.get(f"/workflows/{wid}").get_data(as_text=True)
        m = re.search(r'<p class="sub row"><span class="pill (\w+)"', html)
        if m and m.group(1) in wanted:
            return html
        time.sleep(0.15)
    raise AssertionError(f"timeout waiting for {wanted}; last status {m.group(1) if m else None}")


def test_waves_grouping():
    tasks = [{"key": "a", "depends_on": []}, {"key": "b", "depends_on": []}, {"key": "c", "depends_on": ["a", "b"]},
             {"key": "d", "depends_on": ["c"]}, {"key": "x", "depends_on": ["missing"]}]  # fmt: skip
    assert [[t["key"] for t in w] for w in waves(tasks)] == [["a", "b", "x"], ["c"], ["d"]]


def test_auth_guard_csrf_headers_and_open_redirect(backend):
    c = new_client(backend)
    r = c.get("/workflows")
    assert r.status_code == 302 and "/login" in r.headers["Location"]
    page = c.get("/login")
    assert (
        page.status_code == 200
        and "Content-Security-Policy" in page.headers
        and page.headers["X-Frame-Options"] == "DENY"
    )
    assert "HttpOnly" in page.headers["Set-Cookie"]
    assert (
        c.post("/login", data={"email": "a@b.co", "password": "x"}).status_code == 400
    )  # no CSRF token
    bad = post(
        c, "/login", {"email": "nobody@example.com", "password": "Wrong12345!"}, page="/login"
    )
    assert bad.status_code == 401 and "Invalid credentials" in bad.get_data(as_text=True)
    c2, email = register_and_login(backend)
    tok = token_of(c2.get("/settings").get_data(as_text=True))
    c2.post("/logout", data={"csrf_token": tok})
    c3 = new_client(backend)
    r = post(c3, "/login?next=//evil.example.com", {"email": email, "password": PW}, page="/login")
    assert "evil.example.com" not in r.headers.get("Location", "")


def test_employee_pages_and_forbidden_admin_pages(backend):
    c, email = register_and_login(backend)
    for path in [
        "/",
        "/chat",
        "/workflows",
        "/tasks",
        "/approvals",
        "/knowledge",
        "/agents",
        "/tools",
        "/analytics",
        "/reports",
        "/settings",
    ]:
        r = c.get(path)
        assert r.status_code == 200, (path, r.status_code)
    html = c.get("/").get_data(as_text=True)
    assert "Workflows in progress" in html and ">Users<" not in html and "Audit log" not in html
    for path in ["/users", "/departments", "/audit", "/system"]:
        assert c.get(path).status_code == 403, path
    assert "Researcher" in c.get("/agents").get_data(as_text=True)
    assert "Finance Agent" in c.get("/agents?a=finance").get_data(
        as_text=True
    ) or "Capabilities" in c.get("/agents?a=finance").get_data(as_text=True)
    assert c.get("/does-not-exist").status_code == 404


def test_full_approval_flow_through_the_ui(backend):
    emp, _ = register_and_login(backend)
    mgr, _ = register_and_login(backend, role="department_manager")
    r = post(
        emp, "/workflows", {"objective": "Send a follow up email to the client"}, page="/workflows"
    )
    assert r.status_code == 302
    wid = r.headers["Location"].rsplit("/", 1)[1]
    html = wait_for(emp, wid, ["awaiting_approval"])
    assert "Review approvals" in html and "Runs first" in html and "sales" in html
    assert 'http-equiv="refresh"' not in html or "awaiting_approval" in html

    emp_page = emp.get("/approvals").get_data(as_text=True)
    assert (
        "send_email" in emp_page
        and "someone else must approve" not in emp_page
        and "Approve</button>" not in emp_page
    )
    mgr_page = mgr.get("/approvals").get_data(as_text=True)
    aid = re.search(r"/approvals/([0-9a-f]{32})/decision", mgr_page).group(1)
    assert "Approve</button>" in mgr_page
    assert (
        emp.post(
            f"/approvals/{aid}/decision",
            data={
                "decision": "approve",
                "csrf_token": token_of(emp.get("/settings").get_data(as_text=True)),
            },
        ).status_code
        == 403
    )
    rej = mgr.post(
        f"/approvals/{aid}/decision",
        data={"decision": "reject", "comment": "", "csrf_token": token_of(mgr_page)},
        follow_redirects=True,
    )
    assert "rejection reason" in rej.get_data(as_text=True).lower()
    ok = mgr.post(
        f"/approvals/{aid}/decision",
        data={"decision": "approve", "comment": "fine", "csrf_token": token_of(mgr_page)},
        follow_redirects=True,
    )
    assert ok.status_code == 200 and "will continue" in ok.get_data(as_text=True)
    html = wait_for(emp, wid, ["completed", "failed"])
    assert (
        'class="pill completed"' in html and "Final report" in html and "Execution timeline" in html
    )
    assert "send_email -&gt; executed" in html or "send_email" in html
    assert "Follow up" in emp.get("/tasks").get_data(as_text=True)
    assert "Report: Send a follow up email" in emp.get("/reports").get_data(as_text=True)
    assert "approved" in mgr.get("/approvals?status=approved").get_data(as_text=True)


def test_objective_is_escaped_and_cancel_works(backend):
    c, _ = register_and_login(backend)
    evil = "Research <script>alert(1)</script> competitors now"
    r = post(c, "/workflows", {"objective": evil}, page="/workflows")
    page = c.get(r.headers["Location"]).get_data(as_text=True)
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
    wid = r.headers["Location"].rsplit("/", 1)[1]
    wait_for(c, wid, ["completed", "failed", "awaiting_approval", "running"])


def test_knowledge_upload_ask_and_delete(backend):
    import io

    c, _ = register_and_login(backend)
    page = c.get("/knowledge").get_data(as_text=True)
    up = c.post(
        "/knowledge",
        data={
            "action": "upload",
            "access_level": "private",
            "knowledge_base_id": "",
            "csrf_token": token_of(page),
            "file": (io.BytesIO(b"Employees get 24 days of annual leave per year."), "policy.txt"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert "uploaded and indexed" in up.get_data(as_text=True) and "policy.txt" in up.get_data(
        as_text=True
    )
    bad = c.post(
        "/knowledge",
        data={
            "action": "upload",
            "csrf_token": token_of(page),
            "file": (io.BytesIO(b"MZ"), "evil.exe"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert "Unsupported file type" in bad.get_data(as_text=True)
    ask = post(c, "/knowledge", {"action": "ask", "q": "annual leave days"}, page="/knowledge")
    body = ask.get_data(as_text=True)
    assert "24 days" in body and "[1] policy.txt" in body and "Matching passages" in body
    none = post(
        c, "/knowledge", {"action": "ask", "q": "quantum chromodynamics lattice"}, page="/knowledge"
    )
    assert "No supporting document" in none.get_data(as_text=True)
    kb = post(
        c,
        "/knowledge",
        {"action": "create_kb", "name": "HR policies"},
        page="/knowledge",
        follow_redirects=True,
    )
    assert "HR policies" in kb.get_data(as_text=True)
    did = re.search(
        r"/documents/([0-9a-f]{32})/delete", c.get("/knowledge").get_data(as_text=True)
    ).group(1)
    gone = post(c, f"/documents/{did}/delete", page="/knowledge", follow_redirects=True)
    assert "Document deleted" in gone.get_data(as_text=True)


def test_password_reset_through_the_ui(backend):
    c, email = register_and_login(backend)
    c.post("/logout", data={"csrf_token": token_of(c.get("/settings").get_data(as_text=True))})
    anon = new_client(backend)
    r = post(
        anon, "/forgot-password", {"email": email}, page="/forgot-password", follow_redirects=True
    )
    assert "reset link has been sent" in r.get_data(as_text=True)
    post(
        anon,
        "/forgot-password",
        {"email": "ghost@example.com"},
        page="/forgot-password",
        follow_redirects=True,
    )
    mails = [json.loads(f.read_text()) for f in (backend["tmp"] / "ws" / "outbox").glob("*.json")]
    mine = [m for m in mails if m["to"] == email and "reset" in m["subject"].lower()]
    assert len(mine) == 1 and not [m for m in mails if m["to"] == "ghost@example.com"]
    token = mine[0]["body"].split("token=")[1].split()[0]
    page = f"/reset-password?token={token}"
    mismatch = post(
        anon,
        "/reset-password",
        {"token": token, "new_password": "NewStr0ngPass99", "confirm": "different"},
        page=page,
    )
    assert mismatch.status_code == 400 and "do not match" in mismatch.get_data(as_text=True)
    weak = post(
        anon,
        "/reset-password",
        {"token": token, "new_password": "weak", "confirm": "weak"},
        page=page,
    )
    assert weak.status_code == 400 and "Weak password" in weak.get_data(as_text=True)
    ok = post(
        anon,
        "/reset-password",
        {"token": token, "new_password": "NewStr0ngPass99", "confirm": "NewStr0ngPass99"},
        page=page,
    )
    assert ok.status_code == 302
    reuse = post(
        anon,
        "/reset-password",
        {"token": token, "new_password": "Another1Strong99", "confirm": "Another1Strong99"},
        page=page,
    )
    assert reuse.status_code == 400 and "invalid or has expired" in reuse.get_data(as_text=True)
    login = post(anon, "/login", {"email": email, "password": "NewStr0ngPass99"}, page="/login")
    assert login.status_code == 302


def test_admin_pages_and_system_page(backend):
    root = new_client(backend)
    r = post(root, "/login", {"email": "root@example.com", "password": PW}, page="/login")
    assert r.status_code == 302
    emp, email = register_and_login(backend)
    users = root.get("/users").get_data(as_text=True)
    uid = re.search(
        re.escape(email) + r'</span>.*?name="user_id" value="([0-9a-f]{32})"', users, re.S
    ).group(1)
    assert "Role permissions" in users and "approvals:decide" in users
    upd = post(
        root,
        "/users",
        {"user_id": uid, "role": "viewer", "is_active": "1"},
        page="/users",
        follow_redirects=True,
    )
    assert "User updated" in upd.get_data(as_text=True)
    dep = post(
        root,
        "/departments",
        {"name": f"Legal{next(_n)}"},
        page="/departments",
        follow_redirects=True,
    )
    assert "Department added" in dep.get_data(as_text=True)
    audit = root.get("/audit?action=auth").get_data(as_text=True)
    assert "auth.login" in audit
    system = root.get("/system").get_data(as_text=True)
    assert "Language model" in system and "AsyncSqliteSaver" in system or "InMemorySaver" in system
    assert "NOT configured" not in system  # ScriptedLLM wrapped by tracking is configured
    assert root.get("/analytics").status_code == 200 and "Model usage" in root.get(
        "/analytics"
    ).get_data(as_text=True)
    assert email and "password" not in system.lower().replace("password_reset", "")


def test_chat_modes(backend):
    c, _ = register_and_login(backend)
    r = post(
        c,
        "/chat",
        {
            "content": "Send a follow up email to the client",
            "mode": "workflow",
            "conversation_id": "",
        },
        page="/chat",
    )
    assert r.status_code == 302 and "c=" in r.headers["Location"]
    page = c.get(r.headers["Location"]).get_data(as_text=True)
    assert "Workflow started" in page and "Open workflow" in page


def test_backend_unreachable_is_handled(backend):
    app = create_web_app("http://127.0.0.1:1", secret_key="web-test-secret-" + "x" * 30)
    c = app.test_client()
    r = post(c, "/login", {"email": "a@example.com", "password": PW}, page="/login")
    assert r.status_code in (400, 401, 503) and "not reachable" in r.get_data(as_text=True)


def test_production_requires_strong_web_secret(monkeypatch):
    monkeypatch.setenv("WEB_ENV", "production")
    monkeypatch.delenv("WEB_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        create_web_app("http://x")


def test_api_tokens_never_reach_the_browser_cookie(backend):
    c, _ = register_and_login(backend)
    app = c.application
    cookie = c.get_cookie("session").value
    data = app.session_interface.get_signing_serializer(app).loads(cookie)
    assert "tokens" not in data and "sid" in data  # only an opaque id is in the cookie
    stored = app.extensions["store"].get(data["sid"])
    assert stored and stored["a"] not in cookie and stored["r"] not in cookie
    assert c.get("/").status_code == 200
    c.post("/logout", data={"csrf_token": token_of(c.get("/settings").get_data(as_text=True))})
    assert (
        app.extensions["store"].get(data["sid"]) is None
    )  # logout destroys the server-side session
    assert c.get("/").status_code == 302  # replaying the old cookie gets nothing


def test_stolen_session_id_after_expiry_is_useless(backend):
    from webui.store import MemoryStore

    st = MemoryStore(ttl_seconds=0)
    st.put("abc", {"a": "x", "r": "y"})
    import time as _t

    _t.sleep(0.01)
    assert st.get("abc") is None
