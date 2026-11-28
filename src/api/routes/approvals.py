from fastapi import APIRouter, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_session, require
from src.api.schemas import ApprovalDecisionIn, ApprovalOut, PageOut
from src.core.constants import Permission
from src.core.exceptions import ResourceNotFoundError
from src.core.policy import Principal
from src.database.models import Approval
from src.repositories.repos import ApprovalRepository
from src.services.approvals import ApprovalService
from src.services.audit import audit

router = APIRouter(prefix="/api/approvals", tags=["approvals"])


def _can_decide(p: Principal) -> bool:
    from src.core.policy import has_permission

    return has_permission(p.role, Permission.APPROVALS_DECIDE)


@router.get("", response_model=PageOut)
async def list_approvals(page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100),
                         status: str | None = None,
                         p: Principal = Depends(require(Permission.APPROVALS_READ)),
                         session: AsyncSession = Depends(get_session)):  # fmt: skip
    filters = [] if _can_decide(p) else [Approval.requested_by == p.user_id]
    if status:
        filters.append(Approval.status == status)
    res = await ApprovalRepository(session).paginate(
        *filters, page=page, size=size, order_by=Approval.created_at.desc()
    )
    return PageOut(
        items=[ApprovalOut.model_validate(a) for a in res.items],
        total=res.total,
        page=res.page,
        size=res.size,
    )


@router.get("/{approval_id}", response_model=ApprovalOut)
async def get_approval(approval_id: str, p: Principal = Depends(require(Permission.APPROVALS_READ)),
                       session: AsyncSession = Depends(get_session)):  # fmt: skip
    a = await ApprovalRepository(session).get_or_404(approval_id)
    if not _can_decide(p) and a.requested_by != p.user_id:
        raise ResourceNotFoundError("Approval not found")
    return a


@router.post("/{approval_id}/decision", response_model=ApprovalOut)
async def decide(approval_id: str, body: ApprovalDecisionIn, request: Request,
                 p: Principal = Depends(require(Permission.APPROVALS_DECIDE)),
                 session: AsyncSession = Depends(get_session)):  # fmt: skip
    svc = ApprovalService(session, request.app.state.settings)
    approval = await svc.decide(p, approval_id, body.approve, body.comment)
    await audit(session, "approval.decision_api", actor_id=p.user_id, resource_id=approval.id)
    await session.commit()  # decision must be durable before the workflow resumes
    await request.app.state.workflows.resume(approval.workflow_id)
    return approval
