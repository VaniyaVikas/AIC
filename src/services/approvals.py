"""Human approval workflow: create (idempotent), decide, expire. Also the graph's gateway."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import Settings
from src.core.constants import ApprovalStatus, Permission, UserRole
from src.core.exceptions import ConflictError, PermissionDeniedError, ValidationFailedError
from src.core.policy import Principal, require_permission
from src.database.models import Approval, Notification, Workflow
from src.repositories.repos import ApprovalRepository
from src.services.audit import audit


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


class ApprovalService:
    def __init__(self, session: AsyncSession, settings: Settings) -> None:
        self.session, self.s = session, settings
        self.repo = ApprovalRepository(session)

    async def request(
        self, workflow_id: str, requested_by: str, action_id: str, action: str,
        details: dict[str, Any], risk: str,
    ) -> str:  # fmt: skip
        """Idempotent per (workflow, action_id): resuming a node never duplicates approvals."""
        rows = await self.session.execute(
            select(Approval).where(Approval.workflow_id == workflow_id)
        )
        for a in rows.scalars():
            if (a.details or {}).get("action_id") == action_id:
                return a.id
        approval = await self.repo.add(
            Approval(
                workflow_id=workflow_id, requested_by=requested_by, action=action,
                details={**details, "action_id": action_id}, risk_level=risk,
                expires_at=datetime.now(UTC) + timedelta(hours=self.s.approval_expiry_hours),
            )
        )  # fmt: skip
        self.session.add(Notification(
            user_id=requested_by, kind="approval_requested",
            message=f"Approval requested for '{action}'"))  # fmt: skip
        await audit(self.session, "approval.requested", actor_id=requested_by,
                    resource_type="approval", resource_id=approval.id,
                    details={"action": action, "risk": risk})  # fmt: skip
        return approval.id

    async def expire_stale(self) -> int:
        now = datetime.now(UTC)
        stale = [a for a in await self.repo.pending_expired(now)]
        for a in stale:
            a.status = ApprovalStatus.EXPIRED.value
            await audit(
                self.session, "approval.expired", resource_type="approval", resource_id=a.id
            )
        return len(stale)

    async def decide(
        self, principal: Principal, approval_id: str, approve: bool, comment: str | None
    ) -> Approval:
        require_permission(principal.role, Permission.APPROVALS_DECIDE)
        approval = await self.repo.get_or_404(approval_id)
        if approval.status == ApprovalStatus.PENDING.value and _aware(
            approval.expires_at
        ) < datetime.now(UTC):
            approval.status = ApprovalStatus.EXPIRED.value
        if approval.status != ApprovalStatus.PENDING.value:
            raise ConflictError(f"Approval is already {approval.status}")
        if (
            approval.requested_by == principal.user_id
            and principal.role is not UserRole.SUPER_ADMIN
        ):
            raise PermissionDeniedError("You cannot decide your own approval request")
        if not approve and not (comment and comment.strip()):
            raise ValidationFailedError("A rejection reason is required")
        approval.status = (ApprovalStatus.APPROVED if approve else ApprovalStatus.REJECTED).value
        approval.decided_by, approval.decision_comment = principal.user_id, comment
        approval.decided_at = datetime.now(UTC)
        self.session.add(Notification(
            user_id=approval.requested_by, kind="approval_decided",
            message=f"'{approval.action}' was {approval.status}"))  # fmt: skip
        await audit(self.session, f"approval.{approval.status}", actor_id=principal.user_id,
                    resource_type="approval", resource_id=approval.id,
                    details={"comment": comment})  # fmt: skip
        await self.session.flush()
        return approval

    async def pending_for_workflow(self, workflow_id: str) -> int:
        rows = await self.session.execute(
            select(Approval).where(Approval.workflow_id == workflow_id,
                                   Approval.status == ApprovalStatus.PENDING.value))  # fmt: skip
        return len(rows.scalars().all())

    async def owner_of(self, workflow_id: str) -> str | None:
        wf = await self.session.get(Workflow, workflow_id)
        return wf.owner_id if wf else None


class DBApprovalGateway:
    """Adapter used by LangGraph nodes: each call uses its own short transaction."""

    def __init__(self, factory: async_sessionmaker[AsyncSession], settings: Settings) -> None:
        self.factory, self.settings = factory, settings

    async def request(self, workflow_id, requested_by, action_id, action, details, risk) -> str:  # type: ignore[no-untyped-def]
        async with self.factory() as s:
            aid = await ApprovalService(s, self.settings).request(
                workflow_id, requested_by, action_id, action, details, risk
            )
            await s.commit()
            return aid

    async def decision(self, approval_id: str) -> dict[str, Any]:
        async with self.factory() as s:
            a = await s.get(Approval, approval_id)
            if a is None:
                return {"status": ApprovalStatus.REJECTED.value, "comment": "approval missing"}
            status = a.status
            if status == ApprovalStatus.PENDING.value:  # resumed without a decision: never approve
                status = ApprovalStatus.REJECTED.value
            return {"status": status, "comment": a.decision_comment}
