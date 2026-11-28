# AIC Enterprise - Architecture

## Layers
| Layer | Package | Responsibility |
|---|---|---|
| Web UI | `webui` | Flask + Jinja, session cookie (HttpOnly, SameSite=Lax), CSRF on every POST, strict CSP, all authorization delegated to the API |
| API | `src/api` | FastAPI routes, DI, middleware (request ID, rate limit, security headers), error mapping |
| Auth/Policy | `src/core/security.py`, `policy.py` | PBKDF2 hashing, JWT access/refresh, role->permission map, data-scope rules, approval rule |
| Services | `src/services` | auth (lockout, refresh rotation), approvals, RAG ingest/answer, memory, workflow manager, seed |
| Agents | `src/agents` | deterministic registry (14 agents), tool-using runner (JSON protocol, allowlisted tools) |
| Orchestration | `src/graph` | LangGraph StateGraph, review subgraph, interrupt/resume, checkpointing |
| Tools / MCP | `src/tools`, `src/mcp` | ToolRegistry (permission, validation, approval gate), 4 MCP servers, MCP client manager |
| RAG | `src/rag` | loaders, chunking, FAISS index, BM25 + dense RRF, MMR, rerank, compression, HyDE/multi-query/decomposition, citations |
| Data | `src/database`, `src/repositories` | async SQLAlchemy 2 models (24 tables), repositories, Alembic migrations (SQLite + PostgreSQL) |
| Observability | `src/core/logging.py`, `src/observability` | JSON logs with request/workflow IDs and redaction, request metrics, audit log |
| Evaluation | `src/evaluation` | deterministic routing / retrieval / citation / hallucination-guard suites |

## Workflow graph
```
validate_input -> understand -> plan -> assess_risk --blocked--> final_report
                                            | go
                                     execute_tasks <-----------+   (parallel per dependency wave)
                                            | (no more ready)  | retry (bounded by max iterations)
                                  [review subgraph: critic -> verifier -> decide]
                          approve (pending sensitive actions, verified) | report
                          request_approval  (interrupt: state checkpointed, status awaiting_approval)
                                  | resume after human decision (decision read from DB, never from resume payload)
                          execute_actions -> final_report -> END
```
Loops are bounded by `workflow_max_iterations`, per-task retries/timeouts, an overall timeout and LangGraph's recursion limit.

## Key security decisions
- Agents never execute HIGH/CRITICAL-risk tools directly: the runner queues them as pending actions; only the approval node executes them after a recorded human approval. Requesters cannot approve their own requests (except super admin); rejection requires a reason; approvals expire.
- Tool calls pass: agent allowlist -> role permission -> argument schema -> approval gate -> execution -> audit record.
- MCP: only allowlisted tools of each server are exposed; file server is workspace-jailed (traversal, absolute path, symlink checks); DB server accepts one SELECT and opens SQLite `mode=ro`.
- RAG access control is applied before ranking. Unauthorized document ids return 404, not 403.
- Answers without valid `[n]` citations are replaced by "not found" (deterministic hallucination guard).

## Infrastructure choices
- Checkpointing: AsyncPostgresSaver when the app database is PostgreSQL, AsyncSqliteSaver otherwise, InMemorySaver in tests.
- Workflow events are persisted in `workflow_events`; SSE and history read from the database, so any API instance can serve them.
- Rate limiting: Redis sorted-set sliding window shared across instances; falls back to per-process limiting if Redis is unreachable.
- Email: real SMTP when `SMTP_HOST` is set, otherwise a local outbox. Used by password reset and the approval-gated `send_email` tool.
- Every LLM call is recorded (model, tier, latency, tokens) through `TrackingLLM`.
- Agent memory: before a task, user preferences and the agent's past outcomes are recalled (as reference data, not instructions);
  after a task, results with confidence >= 0.7 are stored as short summaries with a 90-day TTL and a 20-item cap per agent.
- Design decisions (not gaps): role->permission mapping lives in code (`policy.py`) and is exposed at `/api/roles`;
  task dependencies are a JSON column on `tasks`; LangGraph owns the checkpoint tables.
- Crash recovery: running workflows write a heartbeat every 10 s; `recover_orphans` (every 15 s and at startup) resumes runs whose heartbeat is stale
  from the LangGraph checkpoint; a conditional UPDATE guarantees a single claimant across instances. Runs with no checkpoint are failed, not retried forever.
- Web sessions: Flask cookie holds only a random session id; tokens live in a server-side store (memory or Redis) and are destroyed on logout.
- Schema safety: `ensure_schema` creates missing tables, auto-adds missing nullable columns in development, and fails fast in production (use Alembic).
- Demo model: `LLM_PROVIDER=demo` swaps in a deterministic offline model for exploration; the UI shows a banner while it is active.
