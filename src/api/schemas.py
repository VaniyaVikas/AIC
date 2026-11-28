"""Request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from src.core.constants import AccessLevel, MemoryScope, UserRole


class ORM(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)
    full_name: str = Field(min_length=1, max_length=200)
    department_id: str | None = None


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(max_length=128)


class RefreshIn(BaseModel):
    refresh_token: str


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"  # noqa: S105


class UserOut(ORM):
    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    department_id: str | None


class UserUpdate(BaseModel):
    role: UserRole | None = None
    is_active: bool | None = None
    department_id: str | None = None


class DepartmentIn(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    description: str = ""


class DepartmentOut(ORM):
    id: str
    name: str
    description: str


class AgentOut(ORM):
    agent_type: str
    name: str
    description: str
    capabilities: list[str]
    allowed_tools: list[str]
    is_active: bool


class WorkflowIn(BaseModel):
    objective: str = Field(min_length=5, max_length=4000)


class TaskOut(ORM):
    key: str
    title: str
    agent_type: str
    depends_on: list[str]
    status: str
    output: str | None
    confidence: float | None


class WorkflowOut(ORM):
    id: str
    objective: str
    status: str
    risk_level: str
    error: str | None
    result: dict[str, Any] | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class WorkflowDetail(WorkflowOut):
    tasks: list[TaskOut] = []


class ApprovalOut(ORM):
    id: str
    workflow_id: str
    action: str
    details: dict[str, Any]
    risk_level: str
    status: str
    requested_by: str
    decided_by: str | None
    decision_comment: str | None
    expires_at: datetime
    created_at: datetime


class ApprovalDecisionIn(BaseModel):
    approve: bool
    comment: str | None = Field(default=None, max_length=1000)


class DocumentOut(ORM):
    id: str
    filename: str
    file_type: str
    access_level: str
    status: str
    chunk_count: int
    owner_id: str
    knowledge_base_id: str | None = None
    created_at: datetime


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=5, ge=1, le=20)
    knowledge_base_id: str | None = None


class ToolExecuteIn(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)


class ConversationOut(ORM):
    id: str
    title: str
    created_at: datetime


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=4000)
    mode: str = Field(default="chat", pattern="^(chat|workflow)$")


class MessageOut(ORM):
    id: str
    role: str
    content: str
    meta: dict[str, Any]
    created_at: datetime


class MemoryIn(BaseModel):
    scope: MemoryScope
    key: str = Field(min_length=1, max_length=200)
    value: str = Field(min_length=1, max_length=2000)
    subject_id: str | None = None


class MemoryOut(ORM):
    id: str
    scope: str
    key: str
    value: str
    subject_id: str | None


class ReportOut(ORM):
    id: str
    workflow_id: str
    title: str
    body: str
    created_at: datetime


class NotificationOut(ORM):
    id: str
    kind: str
    message: str
    is_read: bool
    created_at: datetime


class AuditOut(ORM):
    id: str
    created_at: datetime
    actor_id: str | None
    action: str
    resource_type: str | None
    resource_id: str | None
    details: dict[str, Any]


class UploadMeta(BaseModel):
    access_level: AccessLevel = AccessLevel.PRIVATE


class PageOut(BaseModel):
    items: list[Any]
    total: int
    page: int
    size: int


class PasswordResetRequestIn(BaseModel):
    email: EmailStr


class PasswordResetConfirmIn(BaseModel):
    token: str = Field(min_length=10, max_length=200)
    new_password: str = Field(min_length=1, max_length=128)


class KnowledgeBaseIn(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    description: str = Field(default="", max_length=1000)


class KnowledgeBaseOut(ORM):
    id: str
    name: str
    description: str
    owner_id: str
    created_at: datetime
