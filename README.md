# AIC Enterprise - Autonomous Enterprise Intelligence & Workforce Platform

Give the system a business objective in plain language. It plans the work, assigns it to specialist
AI agents, runs independent tasks in parallel, reviews and verifies the result, and pauses for a person
to approve any sensitive action before it is executed. Everything is audited.

- **Backend API:** FastAPI + async SQLAlchemy 2 + Alembic (SQLite for dev, PostgreSQL for production)
- **AI:** LangGraph orchestration, LangChain-Groq (`llama-3.3-70b-versatile` primary, `llama-3.1-8b-instant` fast),
  MCP SDK 2.x (4 servers), RAG with FAISS + BM25
- **Web UI:** Flask (server-rendered Jinja templates) that talks to the backend API
- **Optional infra:** Redis (shared rate limiting), SMTP (real email), PostgreSQL checkpointing

```
Browser --> Flask web UI (port 5000) --HTTP--> FastAPI backend (port 8000) --> PostgreSQL/SQLite
                                                       |--> LangGraph workflows --> Groq LLM
                                                       |--> MCP servers (stdio), RAG index, Redis, SMTP
```

## Screenshots
| | |
|---|---|
| ![Dashboard](docs/screenshots/s-dashboard.png) | ![Workflow](docs/screenshots/s-workflow-awaiting-approval.png) |
| ![Approvals](docs/screenshots/s-approvals.png) | ![Login](docs/screenshots/s-login.png) |

## Try it without a Groq key (demo mode)
Set `LLM_PROVIDER=demo` in `.env`. An offline, clearly labelled **simulated** model plans, runs agents in parallel, and
triggers an approval for email objectives, so you can explore every page. It does not reason - use `groq` for real work.

## Quick start on Windows (PowerShell, Python 3.11)
```powershell
cd AIC
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env        # set SECRET_KEY (>=32 chars), GROQ_API_KEY, ADMIN_EMAIL, ADMIN_PASSWORD
.\.venv\Scripts\python.exe -m alembic upgrade head
```
Start the two servers in two PowerShell windows:
```powershell
# window 1 - backend API
.\.venv\Scripts\python.exe -m uvicorn src.api.app:create_app --factory --port 8000
# window 2 - web UI
$env:WEB_BACKEND_URL = "http://localhost:8000"
.\.venv\Scripts\python.exe -m webui
```
Open http://localhost:5000 and sign in with ADMIN_EMAIL / ADMIN_PASSWORD (a super admin).
API docs: http://localhost:8000/docs. Without `GROQ_API_KEY` everything runs, but workflows and answers that
need the model fail with a clear message.

## Tests and quality
```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check src tests scripts webui
.\.venv\Scripts\python.exe -m scripts.run_evaluation
```
Tests never call the real Groq API (a scripted fake LLM and a local Groq-compatible mock server are used).
Integration tests that need real PostgreSQL / Redis are skipped unless you set
`AIC_TEST_PG_URL` (WARNING: that database is wiped) and `AIC_TEST_REDIS_URL`.

## Deploy with Docker (PostgreSQL + Redis + API + web UI)
`.env` must contain: `SECRET_KEY` (>=32 chars), `GROQ_API_KEY`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`,
`POSTGRES_PASSWORD`, `WEB_SECRET_KEY` (>=32 chars); optionally `SMTP_*`.
```powershell
docker compose up --build
```
Web UI on :5000, API on :8000. Put both behind HTTPS and set `WEB_COOKIE_SECURE=1`.
In `APP_ENV=production` the API refuses to start with a weak SECRET_KEY and hides /docs; the web UI refuses to
start without WEB_SECRET_KEY. Migrations run automatically on API start.
Backups: `pg_dump` the Postgres volume; back up the `appdata` volume (uploaded files, outbox).
Retention: agent/user memory has TTLs (`MemoryService.purge_expired`); approvals expire after `APPROVAL_EXPIRY_HOURS`.

## Roles
viewer < employee < department_manager < admin < super_admin (matrix in `src/core/policy.py`, shown on the Users page).
Self-registration creates `employee`. Managers/admins decide approvals; nobody except a super admin can approve their own request.

## Production notes
- Set `MCP_READONLY_DSN` to a PostgreSQL role that only has SELECT on approved tables; otherwise the database MCP server uses the app's own credentials (still read-only transactions, SELECT-only validation).
- `EMBEDDER=sentence-transformers` / `RERANKER=cross-encoder` need `pip install sentence-transformers` and model downloads.
- Workflows run inside the API process with a heartbeat. If the API dies or restarts mid-run, any instance resumes the run from its last checkpoint after ~45 s (exactly one instance wins the claim).
- Older development databases are upgraded automatically at startup (missing nullable columns are added). In production the API refuses to start on an outdated schema and tells you to run `alembic upgrade head`.
- The web UI keeps API tokens on the server (cookie = opaque session id). One web process: in-memory store; several: set `WEB_REDIS_URL`.

## More
Architecture: `docs/ARCHITECTURE.md` - Honest status: `docs/COMPLETION_REPORT.md` - Gujarati guide: `docs/GUJARATI_GUIDE.md`
