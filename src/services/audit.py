"""Audit logging (append-only)."""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.core.logging import redact
from src.database.models import AuditLog


async def audit(
    session: AsyncSession, action: str, *, actor_id: str | None = None,
    resource_type: str | None = None, resource_id: str | None = None,
    details: dict[str, Any] | None = None, ip: str | None = None,
) -> None:  # fmt: skip
    session.add(
        AuditLog(
            actor_id=actor_id, action=action, resource_type=resource_type,
            resource_id=resource_id, details=redact(details or {}), ip_address=ip,
        )
    )  # fmt: skip
    await session.flush()
