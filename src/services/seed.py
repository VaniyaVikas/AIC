"""Idempotent seeding: agents, default departments, optional bootstrap admin."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.registry import AgentRegistry
from src.core.config import Settings
from src.core.constants import UserRole
from src.database.models import Agent, Department
from src.repositories.repos import AgentRepository, DepartmentRepository, UserRepository
from src.services.auth import AuthService

DEFAULT_DEPARTMENTS = ["HR", "Sales", "Finance", "Marketing", "Customer Support", "Operations"]


async def seed(session: AsyncSession, settings: Settings, registry: AgentRegistry) -> None:
    agents = AgentRepository(session)
    for d in registry.all():
        row = await agents.by_type(d.agent_type.value)
        if row is None:
            await agents.add(Agent(agent_type=d.agent_type.value, name=d.name, description=d.description,
                                   capabilities=list(d.capabilities), allowed_tools=sorted(d.allowed_tools)))  # fmt: skip
    depts = DepartmentRepository(session)
    for name in DEFAULT_DEPARTMENTS:
        if await depts.by_name(name) is None:
            await depts.add(Department(name=name))
    if settings.admin_email and settings.admin_password:
        if await UserRepository(session).by_email(settings.admin_email) is None:
            await AuthService(session, settings).register(
                settings.admin_email,
                settings.admin_password,
                "Administrator",
                role=UserRole.SUPER_ADMIN,
            )
    await session.commit()
