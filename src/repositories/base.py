"""Generic async repository with pagination."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Generic, TypeVar

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import ResourceNotFoundError

T = TypeVar("T")


@dataclass
class Page(Generic[T]):  # noqa: UP046
    items: list[T]
    total: int
    page: int
    size: int


class BaseRepository(Generic[T]):  # noqa: UP046
    model: type[T]

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add(self, obj: T) -> T:
        self.session.add(obj)
        await self.session.flush()
        return obj

    async def get(self, obj_id: str) -> T | None:
        return await self.session.get(self.model, obj_id)

    async def get_or_404(self, obj_id: str) -> T:
        obj = await self.get(obj_id)
        if obj is None:
            raise ResourceNotFoundError(f"{self.model.__name__} not found")
        return obj

    async def delete(self, obj: T) -> None:
        await self.session.delete(obj)
        await self.session.flush()

    async def paginate(
        self, *filters: Any, page: int = 1, size: int = 20, order_by: Any = None
    ) -> Page[T]:
        page, size = max(page, 1), min(max(size, 1), 100)
        base = select(self.model).where(*filters)
        total = (
            await self.session.execute(select(func.count()).select_from(base.subquery()))
        ).scalar_one()
        if order_by is not None:
            base = base.order_by(order_by)
        rows = await self.session.execute(base.offset((page - 1) * size).limit(size))
        return Page(items=list(rows.scalars().all()), total=total, page=page, size=size)
