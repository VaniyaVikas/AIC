"""Central enumerations and constants (single source of truth)."""

from __future__ import annotations

from enum import StrEnum


class UserRole(StrEnum):
    SUPER_ADMIN = "super_admin"
    ADMIN = "admin"
    DEPARTMENT_MANAGER = "department_manager"
    EMPLOYEE = "employee"
    VIEWER = "viewer"


class Permission(StrEnum):
    USERS_READ = "users:read"
    USERS_WRITE = "users:write"
    DEPARTMENTS_READ = "departments:read"
    DEPARTMENTS_WRITE = "departments:write"
    AGENTS_READ = "agents:read"
    AGENTS_MANAGE = "agents:manage"
    TASKS_READ = "tasks:read"
    WORKFLOWS_READ = "workflows:read"
    WORKFLOWS_EXECUTE = "workflows:execute"
    WORKFLOWS_CANCEL = "workflows:cancel"
    CONVERSATIONS_READ = "conversations:read"
    CONVERSATIONS_WRITE = "conversations:write"
    DOCUMENTS_READ = "documents:read"
    DOCUMENTS_WRITE = "documents:write"
    DOCUMENTS_DELETE = "documents:delete"
    TOOLS_READ = "tools:read"
    TOOLS_EXECUTE = "tools:execute"
    TOOLS_MANAGE = "tools:manage"
    MCP_READ = "mcp:read"
    MCP_MANAGE = "mcp:manage"
    APPROVALS_READ = "approvals:read"
    APPROVALS_DECIDE = "approvals:decide"
    ANALYTICS_READ = "analytics:read"
    REPORTS_READ = "reports:read"
    AUDIT_READ = "audit:read"
    SYSTEM_MANAGE = "system:manage"


class WorkflowStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"

    @property
    def is_terminal(self) -> bool:
        return self in {
            WorkflowStatus.COMPLETED,
            WorkflowStatus.FAILED,
            WorkflowStatus.CANCELLED,
            WorkflowStatus.TIMED_OUT,
        }


class TaskStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return ("low", "medium", "high", "critical").index(self.value)

    def at_least(self, other: RiskLevel) -> bool:
        return self.rank >= other.rank


class AgentType(StrEnum):
    SUPERVISOR = "supervisor"
    PLANNER = "planner"
    RESEARCHER = "researcher"
    CRITIC = "critic"
    VERIFIER = "verifier"
    RISK_COMPLIANCE = "risk_compliance"
    HR = "hr"
    SALES = "sales"
    FINANCE = "finance"
    MARKETING = "marketing"
    CUSTOMER_SUPPORT = "customer_support"
    OPERATIONS = "operations"
    DATA_ANALYST = "data_analyst"
    SECURITY_SPECIALIST = "security_specialist"


class AgentExecutionStatus(StrEnum):
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class MessageRole(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ToolExecutionStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"


class DocumentStatus(StrEnum):
    UPLOADED = "uploaded"
    INDEXED = "indexed"
    FAILED = "failed"


class AccessLevel(StrEnum):
    PRIVATE = "private"
    DEPARTMENT = "department"
    ORGANIZATION = "organization"


class MemoryScope(StrEnum):
    CONVERSATION = "conversation"
    USER = "user"
    WORKFLOW = "workflow"
    AGENT = "agent"


class TokenType(StrEnum):
    ACCESS = "access"
    REFRESH = "refresh"


class ModelTier(StrEnum):
    PRIMARY = "primary"
    FAST = "fast"


APPROVAL_REQUIRED_RISK_LEVEL = RiskLevel.HIGH
