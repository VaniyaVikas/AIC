# Completion report (measured, not claimed)

## What was actually run
| Check | Result |
|---|---|
| `pytest` (Python 3.12, with real PostgreSQL 16, Redis 7, SMTP server, live backend + web UI) | all tests pass (see the final count in the delivery message) |
| `pytest` in clean venvs built from `requirements.txt` on **Python 3.12 and 3.11** | pass (this found and fixed a missing `greenlet` dependency) |
| `ruff check src tests scripts webui` | clean |
| Alembic `upgrade` / `downgrade` / `check` (3 migrations) | works on SQLite and real PostgreSQL, no drift |
| Live run: API on PostgreSQL + Redis + 4 MCP servers + `python -m webui` | every UI page returns 200, no error log lines |
| UI in a real headless **Chromium** (desktop 1360 px and phone 390 px) | login, dashboard, workflow (completed and awaiting approval), approvals, chat, knowledge, agents, mobile dashboard were looked at and fixed (mobile overflow, markdown report, timeline); analytics, users, tools and the mobile workflow page were captured with no console errors but not individually inspected |
| Evaluation suites (tiny deterministic datasets) | routing 1.00, retrieval hit@1/recall@3/MRR 1.00, out-of-corpus rejection 1.00, citation checks 1.00 |

## Implemented and tested
Everything in the earlier report plus: crash recovery with heartbeat + single-claimant resume; server-side web sessions (tokens never
reach the browser cookie; Redis-shared option); automatic dev-schema upgrade / production fail-fast; redesigned Flask UI (design system,
dashboard with charts and agent workforce, workflow progress pipeline + dependency lanes, readable email-approval preview, demo banner,
responsive layout, no inline scripts/styles under a strict CSP); offline **demo model** so everything can be explored without an API key.

## NOT verified - please read
1. **The real hosted Groq models were never called** (no key, no network route from the build environment). Request/retry/usage handling
   is verified against a local Groq-compatible server; plan/JSON/answer *quality* with `llama-3.3-70b-versatile` is unknown until you run real
   objectives. Expect some prompt tuning. The demo model is NOT evidence of real model behaviour.
2. **Docker images were not built** (no Docker daemon). The Dockerfile repeats steps verified in clean venvs; compose was only parsed as YAML.
3. **Real embedding / cross-encoder models were not run** (Hugging Face is not reachable here). Default embedder is lexical hashing.
   The cross-encoder reranker is tested with an injected scorer only.
4. **Not run on Windows.** Verified on Linux (Python 3.12 and 3.11.15). MCP stdio subprocesses on Windows are untested.
5. **Only Chromium was used for visual checks** (no Edge/Firefox/Safari).
6. Known limits: the Postgres database MCP server uses the app DB credentials unless `MCP_READONLY_DSN` points to a SELECT-only role;
   in-process workflows mean a crashed instance's runs wait ~45 s before another instance resumes them; evaluation datasets are small
   regression guards, not benchmarks.
7. Gujarati documentation is a module-by-module guide (`docs/GUJARATI_GUIDE.md`), not a line-by-line explanation of every file.
