"""Agent memory for workflows: recall user preferences + past agent outcomes; remember good results.

Policy (so memory is not an indiscriminate dump): only results with confidence >= 0.7 are stored,
as a short summary, scoped to the owning user and the agent, with a TTL and a cap per agent.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.constants import MemoryScope
from src.database.models import MemoryItem

MIN_CONFIDENCE = 0.7
MAX_PER_AGENT = 20
SUMMARY_CHARS = 300


class NullMemory:
    async def recall(self, user_id: str, agent_type: str) -> str:
        return ""

    async def remember(self, user_id: str, agent_type: str, workflow_id: str, task_key: str,
                       title: str, output: str, confidence: float | None) -> None:  # fmt: skip
        return None


class DBAgentMemory:
    def __init__(self, factory: async_sessionmaker[AsyncSession]) -> None:
        self.factory = factory

    async def recall(self, user_id: str, agent_type: str) -> str:
        now = datetime.now(UTC)
        async with self.factory() as s:

            def live(q):  # type: ignore[no-untyped-def]
                return q.where((MemoryItem.expires_at.is_(None)) | (MemoryItem.expires_at > now))

            prefs = (await s.execute(live(select(MemoryItem).where(
                MemoryItem.owner_id == user_id, MemoryItem.scope == MemoryScope.USER.value
            ).order_by(MemoryItem.created_at.desc()).limit(10)))).scalars().all()  # fmt: skip
            past = (await s.execute(live(select(MemoryItem).where(
                MemoryItem.owner_id == user_id, MemoryItem.scope == MemoryScope.AGENT.value,
                MemoryItem.subject_id == agent_type,
            ).order_by(MemoryItem.created_at.desc()).limit(3)))).scalars().all()  # fmt: skip
        lines = [f"- preference {m.key}: {m.value}" for m in prefs]
        lines += [f"- earlier result: {m.value}" for m in past]
        return "\n".join(lines)

    async def remember(self, user_id: str, agent_type: str, workflow_id: str, task_key: str,
                       title: str, output: str, confidence: float | None) -> None:  # fmt: skip
        if confidence is None or confidence < MIN_CONFIDENCE or not output.strip():
            return
        async with self.factory() as s:
            s.add(MemoryItem(
                scope=MemoryScope.AGENT.value, owner_id=user_id, subject_id=agent_type,
                key=f"{workflow_id}:{task_key}", value=f"{title}: {output.strip()[:SUMMARY_CHARS]}",
                expires_at=datetime.now(UTC) + timedelta(days=90),
            ))  # fmt: skip
            await s.flush()
            keep = (await s.execute(select(MemoryItem.id).where(
                MemoryItem.owner_id == user_id, MemoryItem.scope == MemoryScope.AGENT.value,
                MemoryItem.subject_id == agent_type,
            ).order_by(MemoryItem.created_at.desc()).limit(MAX_PER_AGENT))).scalars().all()  # fmt: skip
            await s.execute(delete(MemoryItem).where(
                MemoryItem.owner_id == user_id, MemoryItem.scope == MemoryScope.AGENT.value,
                MemoryItem.subject_id == agent_type, MemoryItem.id.not_in(keep),
            ))  # fmt: skip
            await s.commit()
