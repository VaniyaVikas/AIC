"""Concrete repositories."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import func, select

from src.database import models as m
from src.repositories.base import BaseRepository


class UserRepository(BaseRepository[m.User]):
    model = m.User

    async def by_email(self, email: str) -> m.User | None:
        r = await self.session.execute(select(m.User).where(m.User.email == email.lower()))
        return r.scalar_one_or_none()


class DepartmentRepository(BaseRepository[m.Department]):
    model = m.Department

    async def by_name(self, name: str) -> m.Department | None:
        r = await self.session.execute(select(m.Department).where(m.Department.name == name))
        return r.scalar_one_or_none()


class RefreshTokenRepository(BaseRepository[m.RefreshToken]):
    model = m.RefreshToken

    async def by_hash(self, token_hash: str) -> m.RefreshToken | None:
        r = await self.session.execute(
            select(m.RefreshToken).where(m.RefreshToken.token_hash == token_hash)
        )
        return r.scalar_one_or_none()


class AgentRepository(BaseRepository[m.Agent]):
    model = m.Agent

    async def by_type(self, agent_type: str) -> m.Agent | None:
        r = await self.session.execute(select(m.Agent).where(m.Agent.agent_type == agent_type))
        return r.scalar_one_or_none()


class WorkflowRepository(BaseRepository[m.Workflow]):
    model = m.Workflow

    async def count_by_status(self, owner_id: str | None = None) -> dict[str, int]:
        q = select(m.Workflow.status, func.count()).group_by(m.Workflow.status)
        if owner_id:
            q = q.where(m.Workflow.owner_id == owner_id)
        return {s: c for s, c in (await self.session.execute(q)).all()}


class TaskRepository(BaseRepository[m.Task]):
    model = m.Task

    async def for_workflow(self, workflow_id: str) -> list[m.Task]:
        r = await self.session.execute(select(m.Task).where(m.Task.workflow_id == workflow_id))
        return list(r.scalars().all())


class ApprovalRepository(BaseRepository[m.Approval]):
    model = m.Approval

    async def pending_expired(self, now: datetime) -> list[m.Approval]:
        r = await self.session.execute(
            select(m.Approval).where(m.Approval.status == "pending", m.Approval.expires_at < now)
        )
        return list(r.scalars().all())


class AuditLogRepository(BaseRepository[m.AuditLog]):
    model = m.AuditLog


class DocumentRepository(BaseRepository[m.Document]):
    model = m.Document

    async def by_hash(self, owner_id: str, content_hash: str) -> m.Document | None:
        r = await self.session.execute(
            select(m.Document).where(
                m.Document.owner_id == owner_id, m.Document.content_hash == content_hash
            )
        )
        return r.scalar_one_or_none()


class ConversationRepository(BaseRepository[m.Conversation]):
    model = m.Conversation


class MemoryRepository(BaseRepository[m.MemoryItem]):
    model = m.MemoryItem


class NotificationRepository(BaseRepository[m.Notification]):
    model = m.Notification


class ReportRepository(BaseRepository[m.Report]):
    model = m.Report


class ToolExecutionRepository(BaseRepository[m.ToolExecution]):
    model = m.ToolExecution


class AgentExecutionRepository(BaseRepository[m.AgentExecution]):
    model = m.AgentExecution


class EvaluationRepository(BaseRepository[m.EvaluationResult]):
    model = m.EvaluationResult


class MCPServerRepository(BaseRepository[m.MCPServerConfig]):
    model = m.MCPServerConfig
