"""Central authorization policy: role -> permissions, scope checks, approval rules."""

from __future__ import annotations

from dataclasses import dataclass

from src.core.constants import (
    APPROVAL_REQUIRED_RISK_LEVEL,
    AccessLevel,
    Permission,
    RiskLevel,
    UserRole,
)
from src.core.exceptions import PermissionDeniedError

P = Permission
_VIEW = {
    P.DEPARTMENTS_READ, P.AGENTS_READ, P.TASKS_READ, P.WORKFLOWS_READ, P.CONVERSATIONS_READ,
    P.DOCUMENTS_READ, P.TOOLS_READ, P.MCP_READ, P.REPORTS_READ,
}  # fmt: skip
_EMPLOYEE = _VIEW | {
    P.WORKFLOWS_EXECUTE, P.WORKFLOWS_CANCEL, P.CONVERSATIONS_WRITE, P.DOCUMENTS_WRITE,
    P.DOCUMENTS_DELETE, P.TOOLS_EXECUTE, P.APPROVALS_READ,
}  # fmt: skip
_MANAGER = _EMPLOYEE | {P.APPROVALS_DECIDE, P.ANALYTICS_READ, P.USERS_READ}
_ADMIN = _MANAGER | {
    P.USERS_WRITE, P.DEPARTMENTS_WRITE, P.AGENTS_MANAGE, P.TOOLS_MANAGE, P.MCP_MANAGE, P.AUDIT_READ,
}  # fmt: skip

ROLE_PERMISSIONS: dict[UserRole, frozenset[Permission]] = {
    UserRole.VIEWER: frozenset(_VIEW),
    UserRole.EMPLOYEE: frozenset(_EMPLOYEE),
    UserRole.DEPARTMENT_MANAGER: frozenset(_MANAGER),
    UserRole.ADMIN: frozenset(_ADMIN),
    UserRole.SUPER_ADMIN: frozenset(Permission),
}


def permissions_for(role: UserRole) -> frozenset[Permission]:
    return ROLE_PERMISSIONS[role]


def has_permission(role: UserRole, permission: Permission) -> bool:
    return permission in ROLE_PERMISSIONS[role]


def require_permission(role: UserRole, permission: Permission) -> None:
    if not has_permission(role, permission):
        raise PermissionDeniedError(f"Missing permission: {permission.value}")


@dataclass(frozen=True)
class Principal:
    """Who is acting: used for data-scope checks everywhere (API, RAG, memory, tools)."""

    user_id: str
    role: UserRole
    department_id: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role in (UserRole.ADMIN, UserRole.SUPER_ADMIN)


def can_access_resource(
    principal: Principal,
    *,
    owner_id: str | None,
    access_level: AccessLevel,
    department_id: str | None,
) -> bool:
    """Data-scope rule shared by documents, memory and conversations."""
    if principal.is_admin or (owner_id is not None and owner_id == principal.user_id):
        return True
    if access_level is AccessLevel.ORGANIZATION:
        return True
    return bool(
        access_level is AccessLevel.DEPARTMENT
        and department_id
        and department_id == principal.department_id
    )


def requires_approval(risk: RiskLevel) -> bool:
    return risk.at_least(APPROVAL_REQUIRED_RISK_LEVEL)
