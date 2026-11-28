# AIC Enterprise - Gujarati Guide (module by module)

Aa guide project ne samajva mate che. Technical shabdo English ma rakhya che. Aa **line-by-line explanation nathi**;
darek module nu kaam, e kevi rite bija modules sathe jodayelu che, ane interview ma puchaay tevi vato aapi che.

## 1. Puro flow (user thi report sudhi)
1. User Flask web UI (`webui/`) ma login kare. Flask pote koi decision nathi leto; e FastAPI backend ne HTTP call kare che.
2. User "Workflow" ma business objective lakhe. Backend `WorkflowManager` (`src/services/workflow.py`) LangGraph graph chalu kare.
3. Graph: **validate -> understand -> plan -> risk -> execute tasks -> review -> (approval) -> report**.
4. Planner LLM tasks banave (JSON). Code e plan ne verify kare (agent exist che? dependency cycle to nathi?). Kharab hoy to keyword routing no fallback plan vape.
5. Je tasks ek bija par depend nathi karta e **parallel** (`asyncio.gather`) chale; dependent tasks pachhi.
6. Darek agent (`src/agents/runner.py`) LLM ne puche, ane jarur pade to tool vapre. Tool fakt agent ni allowlist ma hoy to j chale.
7. Critic ane Verifier (review subgraph) result tapase. Kharab hoy to limit sudhi retry (`workflow_max_iterations`), pachhi stop.
8. Jo koi tool **HIGH risk** hoy (jem `send_email`), agent e execute nathi kari shakto. Action "pending" ma jay, workflow `awaiting_approval` thay (LangGraph `interrupt`).
9. Manager/admin Approvals page par approve/reject kare. Decision DB ma save thay, pachhi workflow resume thay. Resume vakhte graph **DB mathi** decision vanche, resume payload par bharosho nathi.
10. Final report, audit log, notification save thay.

## 2. Folder / module guide
| Path | Kaam | Mukhya vato |
|---|---|---|
| `src/core/config.py` | Settings (.env) | `pydantic-settings`; production ma weak SECRET_KEY hoy to app start j na thay |
| `src/core/security.py` | Password hash + JWT | PBKDF2-SHA256 600k iterations, constant-time compare; access ane refresh token alag `type` |
| `src/core/policy.py` | Permission engine | role -> permissions; `can_access_resource` (owner / department / organization) badhi jagya e same rule |
| `src/core/logging.py` | JSON logs | request_id / workflow_id; password, token jevi keys automatically `***REDACTED***` |
| `src/core/rate_limit.py` | Rate limit | in-memory ane Redis (sorted set sliding window); Redis down thay to in-memory fallback |
| `src/database/models.py` | 24 tables | UUID ids, timestamps, FK, indexes |
| `src/repositories/` | DB access | generic repository + pagination |
| `src/services/auth.py` | Register/login/refresh/reset | 5 wrong login pachhi lockout; refresh token single-use (rotation); reset token hash ma store, single-use, expiry |
| `src/services/approvals.py` | Human approval | self-approval block, reject mate reason compulsory, expiry |
| `src/services/rag.py` | Document ingest + answer | filename sanitize, hash thi duplicate block, citation verify |
| `src/services/agent_memory.py` | Agent memory | confidence >= 0.7 j save; TTL 90 day; agent dithi max 20 |
| `src/llm/` | LLM abstraction | `GroqProvider` (retry, timeout), `FakeLLM`, `TrackingLLM` (tokens/latency DB ma) |
| `src/tools/` | Tool registry | allowlist -> permission -> argument validation -> approval gate -> audit |
| `src/mcp/` | MCP servers + client | files (workspace jail), database (read-only SELECT), business, utility |
| `src/rag/` | Retrieval | BM25 + FAISS, RRF fusion, MMR, rerank, compression, HyDE/multi-query |
| `src/agents/registry.py` | 14 agents | deterministic registry; LLM agent fakt jya reasoning joiye |
| `src/graph/` | LangGraph | `state.py` (typed state), `nodes.py`, `builder.py` (conditional edges + subgraph), `checkpoint.py` |
| `src/api/` | FastAPI routes | dependencies (`require(Permission.X)`), error handlers, security headers |
| `webui/` | Flask frontend | server-side token store (`store.py`), CSRF token, Jinja templates + design system (`static/style.css`), `client.py` backend call + auto token refresh |
| `alembic/` | Migrations | SQLite ane PostgreSQL banne par chale |
| `tests/` | 98 tests | unit + API + live e2e + real Postgres/Redis/SMTP |

## 3. Security na mukhya niyam (yaad rakhvaa jevu)
- Password kyarey plain store nathi thato; reset token pan hash karine store thay.
- Login ma "email exist kare che ke nahi" te khabar na pade (same error, dummy hash check).
- Document na unauthorized access ma **404** aape (403 nahi), jethi existence leak na thay.
- RAG ma access filter **ranking pehla** lagu thay.
- MCP: allowlist vagar nu tool expose nathi thatu; file path traversal/symlink block; SQL ma ek j SELECT.
- Flask: darek POST par CSRF token, `HttpOnly` cookie, CSP, login pachhi new session (session fixation avoid).

## 4. Chalavvu ane test karvu
`README.md` ma PowerShell commands che. Test: `.\.venv\Scripts\python.exe -m pytest -q`.

## 5. Interview questions
1. **LangGraph ma human-in-the-loop kevi rite?** `interrupt()` node ma state checkpoint kare ane graph pause thay; `Command(resume=...)` thi continue. Aa project ma decision DB mathi vanchay che.
2. **Node jyare resume thay tyare shu re-run thay?** Interrupt vala node ni shuruat thi; etle side effects idempotent hovi joiye (approval request `action_id` thi idempotent che).
3. **Agent ne approval bypass karta kevi rite roke che?** Risky tool agent ni loop ma execute thatu j nathi; fakt approval node `approved=True` sathe execute kare, ane e approval DB ma record hoy to j.
4. **RAG ma hallucination kevi rite roke?** Answer ma valid `[n]` citation joiye; nahi to "not found" return thay (deterministic check).
5. **Hybrid retrieval shu che?** BM25 (lexical) + dense (FAISS) na ranking ne Reciprocal Rank Fusion thi bhegu kare; pachhi MMR diversity mate.
6. **Refresh token rotation kem?** Chori thayelo token ek j vaar vaprai; reuse thay to reject.
7. **Rate limit Redis ma kem?** Multiple server instance hoy to counter shared hovo joiye.
8. **JWT ane session cookie ma shu farak?** Backend stateless JWT vape; Flask potani signed session cookie ma tokens rakhe ane CSRF thi bachave.
9. **Async SQLAlchemy ma `greenlet` kem joiye?** Async API sync driver code ne greenlet par chalave; `sqlalchemy[asyncio]` install karvu.
10. **Workflow API restart/crash thay to shu?** Heartbeat band thay, ~45 sec pachhi koi pan instance checkpoint mathi resume kare; conditional UPDATE thi ek j instance claim kare.
11. **Demo mode shu che?** `LLM_PROVIDER=demo` offline simulated model che; key vagar UI explore karva mate. Real kaam mate nathi.
12. **Web UI ma tokens browser ma kem nathi?** Cookie ma fakt random session id; tokens server-side store (memory/Redis) ma; logout par delete.

## 6. Je verify nathi thayu
Real Groq models, Docker build, Windows par chalavvu, browser ma UI nu look - `docs/COMPLETION_REPORT.md` ma spasht lakhyu che.
