"""FastAPI application factory with lifespan, middleware and error handlers."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.agents.registry import AgentRegistry
from src.api.routes import (
    agents,
    approvals,
    auth,
    conversations,
    documents,
    health,
    misc,
    tools,
    users,
    workflows,
)  # fmt: skip
from src.core.config import Settings, get_settings
from src.core.exceptions import AICException
from src.core.logging import configure_logging, get_logger, request_id_var
from src.core.rate_limit import build_limiter
from src.database.models import ToolExecution
from src.database.session import create_engine, create_session_factory, ensure_schema
from src.graph.checkpoint import open_checkpointer
from src.llm.base import LLMProvider
from src.llm.factory import build_llm_or_placeholder
from src.llm.tracking import TrackingLLM
from src.mcp.client import MCPClientManager, default_server_configs
from src.observability.metrics import Metrics
from src.rag.embeddings import build_embedder
from src.rag.index import VectorIndex
from src.services.rag import RAGService
from src.services.rag_tool import register_rag_tool
from src.services.seed import seed
from src.services.workflow import WorkflowManager
from src.tools.base import ToolRegistry
from src.tools.builtin import register_builtin_tools

log = get_logger(__name__)


def create_app(settings: Settings | None = None, llm: LLMProvider | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, "logs" if not settings.debug else None)

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
        engine = create_engine(settings.database_url)
        factory = create_session_factory(engine)
        missing = await ensure_schema(engine, production=settings.is_production)
        if missing:
            log.warning("schema_columns_added", columns=missing)
        registry = AgentRegistry()
        async with factory() as s:
            await seed(s, settings, registry)
        provider = TrackingLLM(llm or build_llm_or_placeholder(settings), factory)
        index = VectorIndex(build_embedder(settings.embedder))
        async with factory() as s:
            await RAGService(s, index, settings, provider).rebuild_index()

        tools = ToolRegistry()
        register_builtin_tools(tools)
        register_rag_tool(tools, factory, index, settings, provider)

        async def record(name, args, result, principal):  # type: ignore[no-untyped-def]
            from src.core.logging import workflow_id_var

            async with factory() as s:
                s.add(ToolExecution(workflow_id=workflow_id_var.get(), user_id=principal.user_id,
                                    tool_name=name, arguments=args, status=result.status.value,
                                    result_preview=result.as_text(300), duration_ms=result.duration_ms))  # fmt: skip
                await s.commit()

        tools.recorder = record
        mcp = MCPClientManager()
        if settings.mcp_enabled:
            db_path = (
                settings.database_url.split("///")[-1] if "sqlite" in settings.database_url else ""
            )
            for cfg in default_server_configs(settings.workspace_dir, db_path):
                mcp.add_config(cfg)
            await mcp.connect_all()
            mcp.register_into(tools)
        async with open_checkpointer(settings) as saver:
            manager = WorkflowManager(factory, settings, provider, tools, saver, registry)
            app.state.engine, app.state.session_factory = engine, factory
            app.state.llm, app.state.rag_index, app.state.tools = provider, index, tools
            app.state.mcp, app.state.workflows, app.state.agent_registry = mcp, manager, registry
            await manager.start_background()
            log.info("app_started", env=settings.app_env)
            yield
            await manager.shutdown()
        await mcp.close()
        await engine.dispose()

    app = FastAPI(title=settings.app_name, version="0.1.0", lifespan=lifespan,
                  docs_url=None if settings.is_production else "/docs",
                  redoc_url=None, openapi_url=None if settings.is_production else "/openapi.json")  # fmt: skip
    app.state.settings = settings
    app.state.metrics = Metrics()
    app.state.limiter = build_limiter(settings.redis_url, settings.rate_limit_per_minute, "rl")
    app.state.auth_limiter = build_limiter(
        settings.redis_url, settings.auth_rate_limit_per_minute, "rlauth"
    )

    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PATCH", "DELETE"],
                       allow_headers=["Authorization", "Content-Type"])  # fmt: skip

    @app.middleware("http")
    async def request_pipeline(request: Request, call_next):  # type: ignore[no-untyped-def]
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        token = request_id_var.set(rid)
        start = time.perf_counter()
        ip = request.client.host if request.client else "unknown"
        try:
            await request.app.state.limiter.acheck(ip)
            if request.url.path.startswith("/api/auth/"):
                await request.app.state.auth_limiter.acheck(f"auth:{ip}")
            response = await call_next(request)
        except AICException as exc:
            response = _error(exc)
        except Exception:
            log.error("unhandled_error", path=request.url.path, exc_info=True)
            response = JSONResponse(
                {"error": {"code": "internal_error", "message": "Internal server error"}}, 500
            )
        ms = (time.perf_counter() - start) * 1000
        request.app.state.metrics.observe(request.url.path, response.status_code, ms)
        response.headers.update({
            "X-Request-ID": rid, "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'",
        })  # fmt: skip
        log.info(
            "request",
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            ms=round(ms, 1),
        )
        request_id_var.reset(token)
        return response

    @app.exception_handler(AICException)
    async def _aic(_r: Request, exc: AICException) -> JSONResponse:
        return _error(exc)

    @app.exception_handler(RequestValidationError)
    async def _val(_r: Request, exc: RequestValidationError) -> JSONResponse:
        errs = [
            {"field": ".".join(str(x) for x in e["loc"][1:]), "message": e["msg"]}
            for e in exc.errors()
        ]
        return JSONResponse(
            {"error": {"code": "validation_failed", "message": "Invalid request", "details": errs}},
            422,
        )

    for r in (health.router, auth.router, users.router, agents.router, workflows.router,
              approvals.router, documents.router, tools.router, conversations.router, misc.router):  # fmt: skip
        app.include_router(r)

    return app


def _error(exc: AICException) -> JSONResponse:
    msg = exc.message if exc.status_code < 500 else "Internal server error"
    body: dict = {"code": exc.code, "message": msg}
    if exc.status_code == 409 and exc.details:
        body["details"] = exc.details
    return JSONResponse({"error": body}, status_code=exc.status_code)
