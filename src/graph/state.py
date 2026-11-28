"""Typed LangGraph workflow state and dependency container."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, TypedDict

from src.agents.registry import AgentRegistry
from src.agents.runner import AgentRunner
from src.core.config import Settings
from src.llm.base import LLMProvider
from src.tools.base import ToolRegistry


class WorkflowState(TypedDict, total=False):
    workflow_id: str
    user: dict[str, Any]  # {"user_id", "role", "department_id"}
    objective: str
    status: str  # running | completed | failed
    error: str | None
    complexity: str
    routing_hints: list[str]
    risk_level: str
    risk_flags: list[str]
    blocked: bool
    plan_source: str  # llm | fallback
    tasks: dict[str, dict[str, Any]]
    pending_actions: list[dict[str, Any]]
    review: dict[str, Any]
    verification: dict[str, Any]
    iteration: int
    route: str
    final_report: str
    confidence: float


class ApprovalGateway(Protocol):
    async def request(
        self, workflow_id: str, requested_by: str, action_id: str, action: str,
        details: dict[str, Any], risk: str,
    ) -> str: ...  # fmt: skip

    async def decision(self, approval_id: str) -> dict[str, Any]: ...


class Recorder(Protocol):
    async def save(self, state: dict[str, Any], node: str) -> None: ...

    async def agent_execution(
        self, workflow_id: str, agent_type: str, task_key: str, status: str, duration_ms: int,
        attempt: int, error: str | None,
    ) -> None: ...  # fmt: skip


class MemoryProvider(Protocol):
    async def recall(self, user_id: str, agent_type: str) -> str: ...

    async def remember(
        self, user_id: str, agent_type: str, workflow_id: str, task_key: str, title: str,
        output: str, confidence: float | None,
    ) -> None: ...  # fmt: skip


class NullRecorder:
    async def save(self, state: dict[str, Any], node: str) -> None:
        return None

    async def agent_execution(self, *a: Any, **k: Any) -> None:
        return None


@dataclass
class GraphDeps:
    llm: LLMProvider
    agents: AgentRegistry
    tools: ToolRegistry
    runner: AgentRunner
    settings: Settings
    approvals: ApprovalGateway
    recorder: Recorder
    memory: MemoryProvider | None = None
