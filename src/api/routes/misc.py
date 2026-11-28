"""Analytics, reports, audit logs, notifications, memory, monitoring."""

from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy import case, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_current_user, get_session, require
from src.api.schemas import AuditOut, MemoryIn, MemoryOut, NotificationOut, PageOut, ReportOut
from src.core.constants import MemoryScope, Permission
from src.core.policy import Principal
from src.database.models import (
    AgentExecution,
    Approval,
    AuditLog,
    Document,
    LLMUsage,
    Notification,
    Report,
    Task,
    ToolExecution,
    User,
    Workflow,
)  # fmt: skip
from src.repositories.repos import AuditLogRepository
from src.services.memory import MemoryService

router = APIRouter(prefix="/api", tags=["misc"])


async def _counts(session: AsyncSession, col, *where) -> dict:  # type: ignore[no-untyped-def]
    q = select(col, func.count()).group_by(col)
    for w in where:
        q = q.where(w)
    return {k: v for k, v in (await session.execute(q)).all()}


@router.get("/analytics/overview")
async def overview(p: Principal = Depends(require(Permission.WORKFLOWS_READ)),
                   session: AsyncSession = Depends(get_session)):  # fmt: skip
    own = [] if p.is_admin else [Workflow.owner_id == p.user_id]
    wf = await _counts(session, Workflow.status, *own)
    task_q = (
        select(Task.status, func.count())
        .join(Workflow, Workflow.id == Task.workflow_id)
        .group_by(Task.status)
    )
    for w in own:
        task_q = task_q.where(w)
    tasks = {k: v for k, v in (await session.execute(task_q)).all()}
    perf_q = (
        select(AgentExecution.agent_type, func.count(), func.avg(AgentExecution.duration_ms),
               func.sum(case((AgentExecution.status == "succeeded", 1), else_=0)))
        .join(Workflow, Workflow.id == AgentExecution.workflow_id)
        .group_by(AgentExecution.agent_type)
    )  # fmt: skip
    for w in own:
        perf_q = perf_q.where(w)
    perf = (await session.execute(perf_q)).all()
    pending = (
        await session.execute(
            select(func.count()).select_from(Approval).where(Approval.status == "pending")
        )
    ).scalar_one()
    recent = (
        (
            await session.execute(
                select(Workflow).where(*own).order_by(Workflow.created_at.desc()).limit(5)
            )
        )
        .scalars()
        .all()
    )
    return {
        "workflows": wf, "tasks": tasks, "pending_approvals": pending,
        "active_workflows": wf.get("running", 0) + wf.get("awaiting_approval", 0),
        "agent_performance": [{"agent_type": a, "executions": n, "avg_duration_ms": round(d or 0),
                               "success_rate": round((s or 0) / n, 2) if n else 0} for a, n, d, s in perf],
        "llm_usage": await _llm_usage(session) if p.is_admin else None,
        "tool_usage": await _counts(session, ToolExecution.tool_name, *([] if p.is_admin else [ToolExecution.user_id == p.user_id])),
        "documents": (await session.execute(select(func.count()).select_from(Document))).scalar_one() if p.is_admin else None,
        "recent": [{"id": w.id, "objective": w.objective[:100], "status": w.status} for w in recent],
    }  # fmt: skip


async def _llm_usage(session: AsyncSession) -> dict:
    r = (await session.execute(select(func.count(), func.coalesce(func.sum(LLMUsage.prompt_tokens), 0),
         func.coalesce(func.sum(LLMUsage.completion_tokens), 0), func.coalesce(func.avg(LLMUsage.latency_ms), 0)))).one()  # fmt: skip
    return {
        "calls": r[0],
        "prompt_tokens": int(r[1]),
        "completion_tokens": int(r[2]),
        "avg_latency_ms": round(float(r[3])),
    }


@router.get("/reports", response_model=list[ReportOut])
async def reports(p: Principal = Depends(require(Permission.REPORTS_READ)),
                  session: AsyncSession = Depends(get_session)):  # fmt: skip
    q = select(Report).order_by(Report.created_at.desc()).limit(50)
    if not p.is_admin:
        q = q.where(Report.owner_id == p.user_id)
    return list((await session.execute(q)).scalars())


@router.get("/audit", response_model=PageOut)
async def audit_logs(page: int = Query(1, ge=1), size: int = Query(50, ge=1, le=100), action: str | None = None,
                     _p: Principal = Depends(require(Permission.AUDIT_READ)),
                     session: AsyncSession = Depends(get_session)):  # fmt: skip
    filters = [AuditLog.action.like(f"{action}%")] if action else []
    res = await AuditLogRepository(session).paginate(
        *filters, page=page, size=size, order_by=AuditLog.created_at.desc()
    )
    return PageOut(
        items=[AuditOut.model_validate(a) for a in res.items],
        total=res.total,
        page=res.page,
        size=res.size,
    )


@router.get("/notifications", response_model=list[NotificationOut])
async def notifications(
    user: User = Depends(get_current_user), session: AsyncSession = Depends(get_session)
):
    q = (
        select(Notification)
        .where(Notification.user_id == user.id)
        .order_by(Notification.created_at.desc())
        .limit(50)
    )
    return list((await session.execute(q)).scalars())


@router.post("/notifications/{nid}/read", status_code=204)
async def mark_read(
    nid: str, user: User = Depends(get_current_user), session: AsyncSession = Depends(get_session)
):
    n = await session.get(Notification, nid)
    if n and n.user_id == user.id:
        n.is_read = True


@router.get("/memory", response_model=list[MemoryOut])
async def list_memory(scope: MemoryScope, subject_id: str | None = None,
                      p: Principal = Depends(require(Permission.CONVERSATIONS_READ)),
                      session: AsyncSession = Depends(get_session)):  # fmt: skip
    return await MemoryService(session).list(p, scope, subject_id=subject_id)


@router.post("/memory", response_model=MemoryOut, status_code=201)
async def put_memory(body: MemoryIn, p: Principal = Depends(require(Permission.CONVERSATIONS_WRITE)),
                     session: AsyncSession = Depends(get_session)):  # fmt: skip
    return await MemoryService(session).put(
        p, body.scope, body.key, body.value, subject_id=body.subject_id
    )


@router.delete("/memory/{item_id}", status_code=204)
async def delete_memory(item_id: str, p: Principal = Depends(require(Permission.CONVERSATIONS_WRITE)),
                        session: AsyncSession = Depends(get_session)):  # fmt: skip
    await MemoryService(session).delete(p, item_id)


@router.get("/monitoring/metrics")
async def metrics(request: Request, _p: Principal = Depends(require(Permission.SYSTEM_MANAGE))):
    return request.app.state.metrics.snapshot()


@router.get("/tasks", response_model=PageOut)
async def list_tasks(page: int = Query(1, ge=1), size: int = Query(30, ge=1, le=100),
                     status: str | None = None, agent_type: str | None = None,
                     p: Principal = Depends(require(Permission.TASKS_READ)),
                     session: AsyncSession = Depends(get_session)):  # fmt: skip
    """Tasks across the caller's workflows (all workflows for admins)."""
    q = select(Task, Workflow.objective).join(Workflow, Workflow.id == Task.workflow_id)
    cq = select(func.count()).select_from(Task).join(Workflow, Workflow.id == Task.workflow_id)
    for cond in ([] if p.is_admin else [Workflow.owner_id == p.user_id]) + (
        [Task.status == status] if status else []) + ([Task.agent_type == agent_type] if agent_type else []):  # fmt: skip
        q, cq = q.where(cond), cq.where(cond)
    total = (await session.execute(cq)).scalar_one()
    rows = (
        await session.execute(
            q.order_by(Task.created_at.desc()).offset((page - 1) * size).limit(size)
        )
    ).all()
    items = [{"id": t.id, "key": t.key, "title": t.title, "agent_type": t.agent_type, "status": t.status,
              "confidence": t.confidence, "workflow_id": t.workflow_id, "objective": obj[:120],
              "created_at": t.created_at.isoformat()} for t, obj in rows]  # fmt: skip
    return PageOut(items=items, total=total, page=page, size=size)


@router.get("/roles")
async def roles(_p: Principal = Depends(require(Permission.USERS_READ))):
    """Role -> permission matrix from the central policy (single source of truth)."""
    from src.core.policy import ROLE_PERMISSIONS

    return {r.value: sorted(p.value for p in perms) for r, perms in ROLE_PERMISSIONS.items()}


@router.get("/system/info")
async def system_info(request: Request, _p: Principal = Depends(require(Permission.SYSTEM_MANAGE)),
                      session: AsyncSession = Depends(get_session)):  # fmt: skip
    """Non-secret runtime configuration and health for administrators."""
    from sqlalchemy.engine import make_url

    from src.core.logging import redact

    st = request.app.state
    cfg = st.settings
    usage = (await session.execute(select(func.count(), func.coalesce(func.sum(LLMUsage.prompt_tokens), 0),
             func.coalesce(func.sum(LLMUsage.completion_tokens), 0), func.coalesce(func.avg(LLMUsage.latency_ms), 0)))).one()  # fmt: skip
    return redact({
        "environment": cfg.app_env,
        "database": make_url(cfg.database_url).get_backend_name(),
        "checkpointer": type(st.workflows.graph.checkpointer).__name__,
        "llm": {"provider": cfg.llm_provider, "primary_model": cfg.groq_primary_model,
                "fast_model": cfg.groq_fast_model,
                "configured": type(getattr(st.llm, "inner", st.llm)).__name__ != "UnconfiguredLLM",
                "mode": "demo" if type(getattr(st.llm, "inner", st.llm)).__name__ == "DemoLLM" else cfg.llm_provider,
                "calls": usage[0], "prompt_tokens": int(usage[1]), "completion_tokens": int(usage[2]),
                "avg_latency_ms": round(float(usage[3]))},
        "mcp": await st.mcp.health(),
        "rate_limiter": "redis" if cfg.redis_url else "memory",
        "email": "smtp" if cfg.smtp_host else "outbox",
        "embedder": cfg.embedder, "reranker": cfg.reranker,
        "limits": {"workflow_max_iterations": cfg.workflow_max_iterations,
                   "task_timeout_s": cfg.workflow_task_timeout_seconds,
                   "approval_expiry_hours": cfg.approval_expiry_hours, "max_upload_mb": cfg.max_upload_mb},
        "metrics": st.metrics.snapshot(),
    })  # fmt: skip
