"""Layered memory (conversation / user / workflow / agent) with ownership, TTL and deletion."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.constants import MemoryScope
from src.core.exceptions import PermissionDeniedError, ValidationFailedError
from src.core.policy import Principal
from src.database.models import MemoryItem

DEFAULT_TTL_DAYS = {
    MemoryScope.CONVERSATION: 30, MemoryScope.USER: 365,
    MemoryScope.WORKFLOW: 30, MemoryScope.AGENT: 90,
}  # fmt: skip
MAX_VALUE_CHARS = 2000


class MemoryService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def put(
        self, principal: Principal, scope: MemoryScope, key: str, value: str, *,
        subject_id: str | None = None, ttl_days: int | None = None,
    ) -> MemoryItem:  # fmt: skip
        if not key or not value.strip():
            raise ValidationFailedError("key and value are required")
        if len(value) > MAX_VALUE_CHARS:
            raise ValidationFailedError("Memory value too long")
        ttl = ttl_days if ttl_days is not None else DEFAULT_TTL_DAYS[scope]
        existing = await self._find(principal.user_id, scope, key, subject_id)
        expires = datetime.now(UTC) + timedelta(days=ttl)
        if existing:
            existing.value, existing.expires_at = value, expires
            return existing
        item = MemoryItem(
            scope=scope.value, owner_id=principal.user_id, subject_id=subject_id, key=key,
            value=value, expires_at=expires,
        )  # fmt: skip
        self.session.add(item)
        await self.session.flush()
        return item

    async def _find(self, owner_id, scope, key, subject_id) -> MemoryItem | None:  # type: ignore[no-untyped-def]
        q = select(MemoryItem).where(
            MemoryItem.owner_id == owner_id, MemoryItem.scope == scope.value,
            MemoryItem.key == key, MemoryItem.subject_id.is_(subject_id) if subject_id is None
            else MemoryItem.subject_id == subject_id,
        )  # fmt: skip
        return (await self.session.execute(q)).scalar_one_or_none()

    async def list(
        self, principal: Principal, scope: MemoryScope, *, subject_id: str | None = None
    ) -> list[MemoryItem]:
        """Only the caller's own, non-expired memories are ever returned."""
        q = select(MemoryItem).where(
            MemoryItem.owner_id == principal.user_id, MemoryItem.scope == scope.value
        )
        if subject_id is not None:
            q = q.where(MemoryItem.subject_id == subject_id)
        now = datetime.now(UTC)
        rows = (await self.session.execute(q.order_by(MemoryItem.created_at))).scalars().all()
        return [r for r in rows if r.expires_at is None or _aware(r.expires_at) > now]

    async def delete(self, principal: Principal, item_id: str) -> None:
        item = await self.session.get(MemoryItem, item_id)
        if item is None or (item.owner_id != principal.user_id and not principal.is_admin):
            raise PermissionDeniedError("Memory not found or not yours")
        await self.session.delete(item)

    async def purge_expired(self) -> int:
        res = await self.session.execute(
            delete(MemoryItem).where(MemoryItem.expires_at < datetime.now(UTC))
        )
        return res.rowcount or 0

    async def forget_user(self, user_id: str) -> int:
        """Right-to-erasure: delete everything stored for a user."""
        res = await self.session.execute(delete(MemoryItem).where(MemoryItem.owner_id == user_id))
        return res.rowcount or 0


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
