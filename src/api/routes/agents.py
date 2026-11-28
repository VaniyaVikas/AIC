from fastapi import APIRouter, Depends, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_session, require
from src.api.schemas import AgentOut
from src.core.constants import Permission
from src.core.exceptions import ResourceNotFoundError
from src.core.policy import Principal
from src.database.models import Agent, AgentExecution

router = APIRouter(prefix="/api/agents", tags=["agents"])


@router.get("", response_model=list[AgentOut])
async def list_agents(_p: Principal = Depends(require(Permission.AGENTS_READ)),
                      session: AsyncSession = Depends(get_session)):  # fmt: skip
    return list((await session.execute(select(Agent).order_by(Agent.name))).scalars())


@router.get("/{agent_type}")
async def agent_detail(agent_type: str, request: Request, _p: Principal = Depends(require(Permission.AGENTS_READ)),
                       session: AsyncSession = Depends(get_session)):  # fmt: skip
    row = (
        await session.execute(select(Agent).where(Agent.agent_type == agent_type))
    ).scalar_one_or_none()
    if row is None:
        raise ResourceNotFoundError("Agent not found")
    stats = (await session.execute(
        select(AgentExecution.status, func.count(), func.avg(AgentExecution.duration_ms))
        .where(AgentExecution.agent_type == agent_type).group_by(AgentExecution.status))).all()  # fmt: skip
    definition = request.app.state.agent_registry.get(agent_type)
    return {**AgentOut.model_validate(row).model_dump(), "executable": definition.executable,
            "performance": [{"status": s, "count": c, "avg_duration_ms": round(a or 0)} for s, c, a in stats]}  # fmt: skip
