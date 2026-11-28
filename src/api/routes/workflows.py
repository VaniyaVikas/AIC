import json

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.api.deps import get_session, require
from src.api.schemas import PageOut, WorkflowDetail, WorkflowIn, WorkflowOut
from src.core.constants import Permission
from src.core.exceptions import ResourceNotFoundError
from src.core.policy import Principal
from src.database.models import Workflow
from src.repositories.repos import WorkflowRepository

router = APIRouter(prefix="/api/workflows", tags=["workflows"])


@router.post("", response_model=WorkflowOut, status_code=202)
async def start_workflow(body: WorkflowIn, request: Request,
                         p: Principal = Depends(require(Permission.WORKFLOWS_EXECUTE))):  # fmt: skip
    return await request.app.state.workflows.start(p, body.objective)


@router.get("", response_model=PageOut)
async def list_workflows(page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100),
                         status: str | None = None,
                         p: Principal = Depends(require(Permission.WORKFLOWS_READ)),
                         session: AsyncSession = Depends(get_session)):  # fmt: skip
    filters = [] if p.is_admin else [Workflow.owner_id == p.user_id]
    if status:
        filters.append(Workflow.status == status)
    res = await WorkflowRepository(session).paginate(
        *filters, page=page, size=size, order_by=Workflow.created_at.desc()
    )
    return PageOut(
        items=[WorkflowOut.model_validate(w) for w in res.items],
        total=res.total,
        page=res.page,
        size=res.size,
    )


@router.get("/{workflow_id}", response_model=WorkflowDetail)
async def get_workflow(workflow_id: str, request: Request,
                       p: Principal = Depends(require(Permission.WORKFLOWS_READ)),
                       session: AsyncSession = Depends(get_session)):  # fmt: skip
    await request.app.state.workflows.get_authorized(session, p, workflow_id)
    wf = (await session.execute(select(Workflow).options(selectinload(Workflow.tasks))
                                .where(Workflow.id == workflow_id))).scalar_one()  # fmt: skip
    return wf


@router.post("/{workflow_id}/cancel", response_model=WorkflowOut)
async def cancel_workflow(workflow_id: str, request: Request,
                          p: Principal = Depends(require(Permission.WORKFLOWS_CANCEL))):  # fmt: skip
    return await request.app.state.workflows.cancel(p, workflow_id)


@router.get("/{workflow_id}/events")
async def workflow_events(workflow_id: str, request: Request,
                          p: Principal = Depends(require(Permission.WORKFLOWS_READ)),
                          session: AsyncSession = Depends(get_session)):  # fmt: skip
    """Server-Sent Events stream of execution progress."""
    await request.app.state.workflows.get_authorized(session, p, workflow_id)
    mgr = request.app.state.workflows

    async def gen():
        async for ev in mgr.events(workflow_id):
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@router.get("/{workflow_id}/history")
async def workflow_history(workflow_id: str, request: Request,
                           p: Principal = Depends(require(Permission.WORKFLOWS_READ)),
                           session: AsyncSession = Depends(get_session)):  # fmt: skip
    await request.app.state.workflows.get_authorized(session, p, workflow_id)
    return await request.app.state.workflows.history(workflow_id)


@router.get("/{workflow_id}/report")
async def workflow_report(workflow_id: str, request: Request,
                          p: Principal = Depends(require(Permission.REPORTS_READ)),
                          session: AsyncSession = Depends(get_session)):  # fmt: skip
    wf = await request.app.state.workflows.get_authorized(session, p, workflow_id)
    if not wf.result:
        raise ResourceNotFoundError("Report not available yet")
    return {"workflow_id": wf.id, "report": wf.result.get("report", "")}
