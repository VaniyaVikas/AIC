"""Flask web UI for AIC Enterprise. It is a thin, server-rendered client of the FastAPI backend:
all authorization decisions are made by the backend; the UI only hides what a role cannot use."""

from __future__ import annotations

import hmac
import os
import re
import secrets
import time
from datetime import datetime, timedelta
from functools import wraps
from typing import Any

from flask import (
    Flask,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)  # fmt: skip
from markupsafe import Markup, escape

from webui.client import Backend, BackendError
from webui.icons import AGENT_ICONS, ICONS
from webui.store import build_store

ADMIN = {"admin", "super_admin"}
MANAGER = {"department_manager"} | ADMIN
ROLES = ["viewer", "employee", "department_manager", "admin", "super_admin"]
ACTIVE_STATUSES = {"pending", "running", "awaiting_approval"}
CONTROL_AGENTS = {"supervisor", "planner", "critic", "verifier", "risk_compliance"}
STAGES = [
    ("validate_input", "Validate"), ("plan", "Plan"), ("assess_risk", "Risk check"),
    ("execute_tasks", "Execute"), ("review", "Review"), ("request_approval", "Approval"),
    ("final_report", "Report"),
]  # fmt: skip


def pipeline(hist: list[dict], status: str) -> list[dict]:
    """Progress stepper derived from the persisted execution events."""
    seen = {e.get("node") for e in hist if e.get("type") == "node"}
    stages = []
    for node, label in STAGES:
        if node == "request_approval" and not (node in seen or status == "awaiting_approval"):
            continue
        stages.append({"node": node, "label": label, "state": "done" if node in seen else "todo"})
    if status == "awaiting_approval":
        for st in stages:
            if st["node"] == "request_approval":
                st["state"] = "wait"
    elif status in ("failed", "timed_out", "cancelled"):
        nxt = next((st for st in stages if st["state"] == "todo"), None)
        if nxt:
            nxt["state"] = "fail"
    elif status in ("running", "pending"):
        nxt = next((st for st in stages if st["state"] == "todo"), None)
        if nxt:
            nxt["state"] = "now"
    if status == "completed":
        for st in stages:
            st["state"] = "done"
    return stages


def waves(tasks: list[dict]) -> list[list[dict]]:
    """Group tasks into dependency waves (wave N only depends on earlier waves)."""
    by_key = {t["key"]: t for t in tasks}
    level: dict[str, int] = {}

    def lv(key: str, seen: frozenset[str] = frozenset()) -> int:
        if key in level:
            return level[key]
        if key in seen:
            return 0
        deps = [d for d in by_key[key]["depends_on"] if d in by_key]
        level[key] = 1 + max(lv(d, seen | {key}) for d in deps) if deps else 0
        return level[key]

    for t in tasks:
        lv(t["key"])
    out: dict[int, list[dict]] = {}
    for t in tasks:
        out.setdefault(level[t["key"]], []).append(t)
    return [out[k] for k in sorted(out)]


def create_web_app(backend_url: str | None = None, secret_key: str | None = None) -> Flask:
    app = Flask(__name__)
    production = os.environ.get("WEB_ENV", "development") == "production"
    key = secret_key or os.environ.get("WEB_SECRET_KEY", "")
    if production and len(key) < 32:
        raise RuntimeError("WEB_SECRET_KEY (>=32 chars) is required in production")
    app.config.update(
        SECRET_KEY=key or secrets.token_hex(32),  # dev: random per process (sessions reset on restart)
        SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("WEB_COOKIE_SECURE", "1" if production else "0") == "1",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8), MAX_CONTENT_LENGTH=25 * 1024 * 1024,
    )  # fmt: skip
    store = build_store(os.environ.get("WEB_REDIS_URL", ""))
    backend = Backend(
        backend_url or os.environ.get("WEB_BACKEND_URL", "http://localhost:8000"), store=store
    )
    app.extensions["backend"] = backend
    app.extensions["store"] = store

    # ---------- helpers ----------
    @app.template_filter("dt")
    def fmt_dt(value: str | None) -> str:
        if not value:
            return "-"
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M")
        except ValueError:
            return value

    @app.template_filter("tm")
    def fmt_time(value: str | None) -> str:
        try:
            return datetime.fromisoformat((value or "").replace("Z", "+00:00")).strftime("%H:%M:%S")
        except ValueError:
            return value or "-"

    @app.template_filter("md")
    def markdown_lite(text: str | None) -> Markup:
        """Tiny, safe markdown subset (headings, bold, bullet lists). Input is escaped first."""
        out: list[str] = []
        in_list = False
        for raw in (text or "").splitlines():
            line = str(escape(raw))
            line = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", line)
            if line.startswith("- "):
                if not in_list:
                    out.append("<ul>")
                    in_list = True
                out.append(f"<li>{line[2:]}</li>")
                continue
            if in_list:
                out.append("</ul>")
                in_list = False
            if line.startswith("## "):
                out.append(f"<h3>{line[3:]}</h3>")
            elif line.startswith("# "):
                out.append(f"<h2>{line[2:]}</h2>")
            elif line.strip():
                out.append(f"<p>{line}</p>")
        if in_list:
            out.append("</ul>")
        return Markup("".join(out))  # noqa: S704  (every text node was escaped above)

    def csrf_token() -> str:
        if "csrf" not in session:
            session["csrf"] = secrets.token_urlsafe(32)
        return session["csrf"]

    app.jinja_env.globals.update(
        csrf_token=csrf_token, ADMIN=ADMIN, MANAGER=MANAGER, ROLES=ROLES, ICONS=ICONS, AGENT_ICONS=AGENT_ICONS,
        CONTROL_AGENTS=CONTROL_AGENTS,
    )  # fmt: skip
    mode_cache: dict[str, Any] = {"at": 0.0, "llm": ""}

    @app.template_filter("initials")
    def initials(name: str) -> str:
        parts = [p for p in (name or "?").replace("@", " ").split() if p]
        return (parts[0][0] + (parts[1][0] if len(parts) > 1 else "")).upper()

    @app.context_processor
    def _inject() -> dict[str, Any]:
        ctx: dict[str, Any] = {"demo": False, "pending_count": 0}
        if not g.get("user"):
            return ctx
        now = time.monotonic()
        if now - mode_cache["at"] > 60:  # cheap, cached once a minute
            try:
                mode_cache["llm"] = backend.get("/health/ready")["checks"]["llm"]
            except Exception:
                mode_cache["llm"] = ""
            mode_cache["at"] = now
        ctx["demo"] = mode_cache["llm"] == "demo"
        ctx["llm_unconfigured"] = mode_cache["llm"] == "unconfigured"
        if store.get(session.get("sid")) and request.endpoint not in ("static", "logout"):
            try:
                ctx["pending_count"] = backend.get(
                    "/api/approvals", params={"status": "pending", "size": 1}
                )["total"]
            except Exception:  # badge is cosmetic; never break a page because of it
                ctx["pending_count"] = 0
        return ctx

    @app.before_request
    def _guard() -> Any:
        g.user = session.get("user")
        if request.method == "POST":
            sent = request.form.get("csrf_token", "")
            if not sent or not hmac.compare_digest(sent, session.get("csrf", "")):
                abort(
                    400,
                    "Your session expired or the form was invalid. Please go back and try again.",
                )

    @app.after_request
    def _headers(resp):  # type: ignore[no-untyped-def]
        resp.headers.update({
            "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'self'; style-src 'self'; script-src 'self'; form-action 'self'; frame-ancestors 'none'",
        })  # fmt: skip
        return resp

    def login_required(view):  # type: ignore[no-untyped-def]
        @wraps(view)
        def wrapped(*a, **kw):  # type: ignore[no-untyped-def]
            if not store.get(session.get("sid")) or not g.user:
                return redirect(url_for("login", next=request.path))
            return view(*a, **kw)

        return wrapped

    def role_required(roles: set[str]):  # type: ignore[no-untyped-def]
        def deco(view):  # type: ignore[no-untyped-def]
            @wraps(view)
            @login_required
            def wrapped(*a, **kw):  # type: ignore[no-untyped-def]
                if g.user["role"] not in roles:
                    abort(403)
                return view(*a, **kw)

            return wrapped

        return deco

    def safe_next(target: str | None) -> str:
        return (
            target
            if target and target.startswith("/") and not target.startswith("//")
            else url_for("dashboard")
        )

    @app.errorhandler(BackendError)
    def _backend_error(e: BackendError):  # type: ignore[no-untyped-def]
        if e.status == 401:
            store.delete(session.get("sid"))
            session.pop("sid", None)
            session.pop("user", None)
            flash("Please sign in again.", "info")
            return redirect(url_for("login", next=request.path))
        if e.status in (403, 404):
            return render_template("error.html", code=e.status, message=e.message), e.status
        if e.status == 503:
            return render_template("error.html", code=503, message=e.message), 503
        flash(e.message, "error")
        return redirect(request.referrer or url_for("dashboard"))

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    def _http_error(e):  # type: ignore[no-untyped-def]
        msg = {403: "You do not have access to this page.", 404: "Page not found."}.get(
            e.code, e.description
        )
        return render_template("error.html", code=e.code, message=msg), e.code

    def back(endpoint: str, **kw: Any):  # type: ignore[no-untyped-def]
        return redirect(url_for(endpoint, **kw))

    # ---------- auth ----------
    @app.route("/login", methods=["GET", "POST"])
    def login():  # type: ignore[no-untyped-def]
        if store.get(session.get("sid")) and session.get("user"):
            return back("dashboard")
        if request.method == "POST":
            try:
                t = backend.post(
                    "/api/auth/login",
                    json={"email": request.form["email"], "password": request.form["password"]},
                )
            except BackendError as e:
                flash(e.message, "error")
                return render_template("login.html"), 401 if e.status == 401 else 400
            nxt = safe_next(request.args.get("next"))
            csrf = session.get("csrf")
            store.delete(session.get("sid"))
            session.clear()  # new session on login (prevents fixation)
            session["csrf"] = csrf or secrets.token_urlsafe(32)
            session["sid"] = secrets.token_urlsafe(32)
            store.put(
                session["sid"], {"a": t["access_token"], "r": t["refresh_token"]}
            )  # tokens stay server-side
            session["user"] = backend.get("/api/auth/me")
            session.permanent = True
            return redirect(nxt)
        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():  # type: ignore[no-untyped-def]
        if request.method == "POST":
            try:
                backend.post("/api/auth/register", json={
                    "email": request.form["email"], "password": request.form["password"],
                    "full_name": request.form["full_name"]})  # fmt: skip
            except BackendError as e:
                flash(e.message, "error")
                return render_template("register.html"), 400
            flash("Account created. You can sign in now.", "success")
            return back("login")
        return render_template("register.html")

    @app.post("/logout")
    def logout():  # type: ignore[no-untyped-def]
        if t := store.get(session.get("sid")):
            try:
                backend.post("/api/auth/logout", json={"refresh_token": t["r"]})
            except BackendError:
                pass
        store.delete(session.get("sid"))
        session.clear()
        flash("You have been signed out.", "info")
        return back("login")

    @app.route("/forgot-password", methods=["GET", "POST"])
    def forgot_password():  # type: ignore[no-untyped-def]
        if request.method == "POST":
            try:
                backend.post(
                    "/api/auth/password-reset/request", json={"email": request.form["email"]}
                )
            except BackendError as e:
                if e.status != 422:
                    raise
            flash("If that email is registered, a reset link has been sent.", "info")
            return back("login")
        return render_template("forgot.html")

    @app.route("/reset-password", methods=["GET", "POST"])
    def reset_password():  # type: ignore[no-untyped-def]
        token = request.values.get("token", "")
        if request.method == "POST":
            if request.form["new_password"] != request.form["confirm"]:
                flash("The two passwords do not match.", "error")
                return render_template("reset.html", token=token), 400
            try:
                backend.post(
                    "/api/auth/password-reset/confirm",
                    json={"token": token, "new_password": request.form["new_password"]},
                )
            except BackendError as e:
                flash(e.message, "error")
                return render_template("reset.html", token=token), 400
            flash("Password updated. Please sign in.", "success")
            return back("login")
        return render_template("reset.html", token=token)

    # ---------- pages ----------
    @app.get("/")
    @login_required
    def dashboard():  # type: ignore[no-untyped-def]
        d = backend.get("/api/analytics/overview")
        agents_ = [a for a in backend.get("/api/agents") if a["agent_type"] not in CONTROL_AGENTS]
        perf = {p["agent_type"]: p for p in d["agent_performance"]}
        hour = datetime.now().hour
        greeting = (
            "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
        )
        wf = d["workflows"]
        done, bad = wf.get("completed", 0), wf.get("failed", 0) + wf.get("timed_out", 0)
        rate = round(done / (done + bad) * 100) if (done + bad) else None
        return render_template("dashboard.html", d=d, agents=agents_, perf=perf, greeting=greeting, rate=rate,
                               first=(g.user["full_name"] or "there").split()[0])  # fmt: skip

    @app.get("/analytics")
    @login_required
    def analytics():  # type: ignore[no-untyped-def]
        return render_template("analytics.html", d=backend.get("/api/analytics/overview"))

    @app.route("/chat", methods=["GET", "POST"])
    @login_required
    def chat():  # type: ignore[no-untyped-def]
        cid = request.args.get("c")
        if request.method == "POST":
            cid = request.form.get("conversation_id") or backend.post("/api/conversations")["id"]
            backend.post(
                f"/api/conversations/{cid}/messages",
                json={"content": request.form["content"], "mode": request.form.get("mode", "chat")},
            )
            return back("chat", c=cid)
        convs = backend.get("/api/conversations")
        msgs = backend.get(f"/api/conversations/{cid}/messages") if cid else []
        return render_template("chat.html", convs=convs, msgs=msgs, cid=cid)

    @app.route("/workflows", methods=["GET", "POST"])
    @login_required
    def workflows():  # type: ignore[no-untyped-def]
        if request.method == "POST":
            w = backend.post("/api/workflows", json={"objective": request.form["objective"]})
            return back("workflow_detail", wid=w["id"])
        page = request.args.get("page", 1, type=int)
        return render_template(
            "workflows.html",
            d=backend.get("/api/workflows", params={"page": page, "size": 20}),
            page=page,
        )

    @app.get("/workflows/<wid>")
    @login_required
    def workflow_detail(wid: str):  # type: ignore[no-untyped-def]
        w = backend.get(f"/api/workflows/{wid}")
        hist = backend.get(f"/api/workflows/{wid}/history")
        return render_template(
            "workflow.html",
            w=w,
            hist=hist,
            lanes=waves(w["tasks"]),
            active=w["status"] in ACTIVE_STATUSES,
            stages=pipeline(hist, w["status"]),
        )

    @app.post("/workflows/<wid>/cancel")
    @login_required
    def workflow_cancel(wid: str):  # type: ignore[no-untyped-def]
        backend.post(f"/api/workflows/{wid}/cancel")
        flash("Workflow cancelled.", "info")
        return back("workflow_detail", wid=wid)

    @app.get("/tasks")
    @login_required
    def tasks():  # type: ignore[no-untyped-def]
        page = request.args.get("page", 1, type=int)
        params = {
            "page": page,
            "size": 30,
            **{k: v for k in ("status", "agent_type") if (v := request.args.get(k))},
        }
        return render_template("tasks.html", d=backend.get("/api/tasks", params=params), page=page,
                               status=request.args.get("status", ""))  # fmt: skip

    @app.get("/approvals")
    @login_required
    def approvals():  # type: ignore[no-untyped-def]
        status = request.args.get("status", "pending")
        return render_template(
            "approvals.html",
            d=backend.get("/api/approvals", params={"status": status, "size": 50}),
            status=status,
        )

    @app.post("/approvals/<aid>/decision")
    @role_required(MANAGER)
    def approval_decide(aid: str):  # type: ignore[no-untyped-def]
        approve = request.form["decision"] == "approve"
        backend.post(
            f"/api/approvals/{aid}/decision",
            json={"approve": approve, "comment": request.form.get("comment") or None},
        )
        flash("Approved - the workflow will continue." if approve else "Rejected.", "success")
        return back("approvals")

    @app.route("/knowledge", methods=["GET", "POST"])
    @login_required
    def knowledge():  # type: ignore[no-untyped-def]
        answer = hits = None
        q = request.form.get("q", "")
        if request.method == "POST":
            action = request.form.get("action")
            if action == "upload":
                f = request.files.get("file")
                if not f or not f.filename:
                    flash("Choose a file first (PDF, DOCX, TXT, CSV, MD or HTML).", "error")
                    return back("knowledge")
                backend.post("/api/documents", data={"access_level": request.form.get("access_level", "private"),
                             "knowledge_base_id": request.form.get("knowledge_base_id", "")},
                             files={"file": (f.filename, f.stream.read(), f.mimetype or "application/octet-stream")})  # fmt: skip
                flash(f"'{f.filename}' uploaded and indexed.", "success")
                return back("knowledge")
            if action == "create_kb":
                backend.post(
                    "/api/knowledge-bases",
                    json={
                        "name": request.form["name"],
                        "description": request.form.get("description", ""),
                    },
                )
                flash("Knowledge base created.", "success")
                return back("knowledge")
            if action == "ask":
                body = {
                    "query": q,
                    **({"knowledge_base_id": kb} if (kb := request.form.get("kb_filter")) else {}),
                }
                answer = backend.post("/api/knowledge/ask", json={"query": q})
                hits = backend.post("/api/knowledge/search", json=body)
        return render_template("knowledge.html", docs=backend.get("/api/documents", params={"size": 100}),
                               kbs=backend.get("/api/knowledge-bases"), answer=answer, hits=hits, q=q)  # fmt: skip

    @app.post("/documents/<did>/delete")
    @login_required
    def document_delete(did: str):  # type: ignore[no-untyped-def]
        backend.delete(f"/api/documents/{did}")
        flash("Document deleted.", "info")
        return back("knowledge")

    @app.post("/knowledge-bases/<kid>/delete")
    @login_required
    def kb_delete(kid: str):  # type: ignore[no-untyped-def]
        backend.delete(f"/api/knowledge-bases/{kid}")
        flash("Knowledge base deleted.", "info")
        return back("knowledge")

    @app.get("/agents")
    @login_required
    def agents():  # type: ignore[no-untyped-def]
        sel = request.args.get("a")
        return render_template(
            "agents.html",
            agents=backend.get("/api/agents"),
            sel=backend.get(f"/api/agents/{sel}") if sel else None,
        )

    @app.get("/tools")
    @login_required
    def tools():  # type: ignore[no-untyped-def]
        return render_template(
            "tools.html", tools=backend.get("/api/tools"), mcp=backend.get("/api/mcp/servers")
        )

    @app.get("/reports")
    @login_required
    def reports():  # type: ignore[no-untyped-def]
        return render_template("reports.html", reports=backend.get("/api/reports"))

    @app.route("/users", methods=["GET", "POST"])
    @role_required(MANAGER)
    def users():  # type: ignore[no-untyped-def]
        if request.method == "POST":
            if g.user["role"] not in ADMIN:
                abort(403)
            body: dict[str, Any] = {}
            if request.form.get("role"):
                body["role"] = request.form["role"]
            if request.form.get("department_id"):
                body["department_id"] = request.form["department_id"]
            if "is_active" in request.form:
                body["is_active"] = request.form["is_active"] == "1"
            backend.patch(f"/api/users/{request.form['user_id']}", json=body)
            flash("User updated.", "success")
            return back("users")
        return render_template("users.html", d=backend.get("/api/users", params={"size": 100}), depts=backend.get("/api/departments"),
                               roles=backend.get("/api/roles"))  # fmt: skip

    @app.route("/departments", methods=["GET", "POST"])
    @role_required(ADMIN)
    def departments():  # type: ignore[no-untyped-def]
        if request.method == "POST":
            backend.post(
                "/api/departments",
                json={
                    "name": request.form["name"],
                    "description": request.form.get("description", ""),
                },
            )
            flash("Department added.", "success")
            return back("departments")
        return render_template("departments.html", depts=backend.get("/api/departments"))

    @app.get("/audit")
    @role_required(ADMIN)
    def audit():  # type: ignore[no-untyped-def]
        page = request.args.get("page", 1, type=int)
        action = request.args.get("action", "")
        params = {"page": page, "size": 50, **({"action": action} if action else {})}
        return render_template(
            "audit.html", d=backend.get("/api/audit", params=params), page=page, action=action
        )

    @app.route("/settings", methods=["GET", "POST"])
    @login_required
    def settings():  # type: ignore[no-untyped-def]
        if request.method == "POST":
            action = request.form.get("action")
            if action == "memory_add":
                backend.post(
                    "/api/memory",
                    json={
                        "scope": "user",
                        "key": request.form["key"],
                        "value": request.form["value"],
                    },
                )
                flash("Saved.", "success")
            elif action == "memory_delete":
                backend.delete(f"/api/memory/{request.form['id']}")
                flash("Forgotten.", "info")
            elif action == "notif_read":
                backend.post(f"/api/notifications/{request.form['id']}/read")
            return back("settings")
        return render_template(
            "settings.html",
            notes=backend.get("/api/notifications"),
            mem=backend.get("/api/memory", params={"scope": "user"}),
        )

    @app.get("/system")
    @role_required({"super_admin"})
    def system():  # type: ignore[no-untyped-def]
        return render_template(
            "system.html", info=backend.get("/api/system/info"), roles=backend.get("/api/roles")
        )

    @app.get("/healthz")
    def healthz():  # type: ignore[no-untyped-def]
        return {"status": "ok"}

    return app
