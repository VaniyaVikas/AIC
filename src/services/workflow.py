"""WorkflowManager: starts/resumes/cancels LangGraph runs, streams events, persists results."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

from langgraph.types import Command
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.agents.registry import AgentRegistry
from src.agents.runner import AgentRunner
from src.core.config import Settings
from src.core.constants import ApprovalStatus, Permission, RiskLevel, WorkflowStatus
from src.core.exceptions import ConflictError, ResourceNotFoundError
from src.core.logging import get_logger, workflow_id_var
from src.core.policy import Principal, require_permission
from src.database.models import (
    AgentExecution,
    Approval,
    Notification,
    Report,
    Task,
    Workflow,
    WorkflowEvent,
)
from src.graph.builder import build_workflow_graph
from src.graph.state import GraphDeps
from src.llm.base import LLMProvider
from src.services.agent_memory import DBAgentMemory
from src.services.approvals import ApprovalService, DBApprovalGateway
from src.services.audit import audit
from src.tools.base import ToolRegistry

log = get_logger(__name__)
TERMINAL = {s.value for s in WorkflowStatus if s.is_terminal}


class DBRecorder:
    """Persists graph state snapshots (tasks, risk) and agent executions."""

    def __init__(self, factory: async_sessionmaker[AsyncSession]) -> None:
        self.factory = factory

    async def save(self, state: dict[str, Any], node: str) -> None:
        wid = state.get("workflow_id")
        if not wid:
            return
        async with self.factory() as s:
            wf = await s.get(Workflow, wid)
            if wf is None or wf.status in TERMINAL:
                return
            if state.get("risk_level"):
                wf.risk_level = state["risk_level"]
            existing = {
                t.key: t
                for t in (await s.execute(select(Task).where(Task.workflow_id == wid))).scalars()
            }
            for key, t in (state.get("tasks") or {}).items():
                row = existing.get(key)
                if row is None:
                    row = Task(workflow_id=wid, key=key, title=t["title"], description=t.get("description", ""),
                               agent_type=t["agent_type"], depends_on=t.get("depends_on", []))  # fmt: skip
                    s.add(row)
                row.status, row.output, row.confidence = (
                    t["status"],
                    t.get("output"),
                    t.get("confidence"),
                )
            await s.commit()

    async def agent_execution(
        self, workflow_id, agent_type, task_key, status, duration_ms, attempt, error
    ) -> None:  # type: ignore[no-untyped-def]
        async with self.factory() as s:
            s.add(AgentExecution(workflow_id=workflow_id, agent_type=agent_type, task_key=task_key,
                                 status=status, duration_ms=duration_ms, attempt=attempt, error=error))  # fmt: skip
            await s.commit()


class WorkflowManager:
    def __init__(
        self, factory: async_sessionmaker[AsyncSession], settings: Settings, llm: LLMProvider,
        tools: ToolRegistry, checkpointer: Any, agents: AgentRegistry | None = None,
    ) -> None:  # fmt: skip
        self.factory, self.s = factory, settings
        self.agents = agents or AgentRegistry()
        deps = GraphDeps(
            llm=llm, agents=self.agents, tools=tools, runner=AgentRunner(llm, tools),
            settings=settings, approvals=DBApprovalGateway(factory, settings),
            recorder=DBRecorder(factory), memory=DBAgentMemory(factory),
        )  # fmt: skip
        self.graph = build_workflow_graph(deps, checkpointer)
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self.total_timeout = settings.workflow_task_timeout_seconds * 5
        self.heartbeat_seconds = 10.0
        self._recovery: asyncio.Task[None] | None = None

    # ---------- public API ----------
    async def start(self, principal: Principal, objective: str) -> Workflow:
        require_permission(principal.role, Permission.WORKFLOWS_EXECUTE)
        async with self.factory() as s:
            wf = Workflow(owner_id=principal.user_id, objective=objective.strip(),
                          thread_id=uuid.uuid4().hex, status=WorkflowStatus.PENDING.value)  # fmt: skip
            s.add(wf)
            await audit(s, "workflow.start", actor_id=principal.user_id, resource_type="workflow",
                        resource_id=wf.id, details={"objective": objective[:200]})  # fmt: skip
            await s.commit()
        state = {"workflow_id": wf.id, "objective": objective,
                 "user": {"user_id": principal.user_id, "role": principal.role.value,
                          "department_id": principal.department_id}}  # fmt: skip
        self._launch(wf.id, wf.thread_id, state)
        return wf

    async def resume(self, workflow_id: str) -> bool:
        """Resume a paused workflow once no approvals remain pending."""
        async with self.factory() as s:
            await ApprovalService(s, self.s).expire_stale()
            await s.commit()
            wf = await s.get(Workflow, workflow_id)
            if wf is None:
                raise ResourceNotFoundError("Workflow not found")
            if wf.status != WorkflowStatus.AWAITING_APPROVAL.value:
                return False
            if await ApprovalService(s, self.s).pending_for_workflow(workflow_id) > 0:
                return False
            wf.status = WorkflowStatus.RUNNING.value
            thread_id = wf.thread_id
            await s.commit()
        self._launch(workflow_id, thread_id, Command(resume=True))
        return True

    async def cancel(self, principal: Principal, workflow_id: str) -> Workflow:
        require_permission(principal.role, Permission.WORKFLOWS_CANCEL)
        async with self.factory() as s:
            wf = await s.get(Workflow, workflow_id)
            if wf is None or not (principal.is_admin or wf.owner_id == principal.user_id):
                raise ResourceNotFoundError("Workflow not found")
            if wf.status in TERMINAL:
                raise ConflictError(f"Workflow already {wf.status}")
            wf.status, wf.finished_at = WorkflowStatus.CANCELLED.value, datetime.now(UTC)
            rows = await s.execute(select(Approval).where(Approval.workflow_id == wf.id,
                                   Approval.status == ApprovalStatus.PENDING.value))  # fmt: skip
            for a in rows.scalars():
                a.status = ApprovalStatus.EXPIRED.value
            await audit(s, "workflow.cancel", actor_id=principal.user_id, resource_type="workflow",
                        resource_id=wf.id)  # fmt: skip
            await s.commit()
        if (t := self._tasks.get(workflow_id)) and not t.done():
            t.cancel()
        await self._emit(workflow_id, "cancelled", {})
        return wf

    async def get_authorized(
        self, session: AsyncSession, principal: Principal, wid: str
    ) -> Workflow:
        wf = await session.get(Workflow, wid)
        if wf is None or not (principal.is_admin or wf.owner_id == principal.user_id):
            raise ResourceNotFoundError("Workflow not found")
        return wf

    async def wait(self, workflow_id: str, max_seconds: float = 60) -> None:
        if t := self._tasks.get(workflow_id):
            async with asyncio.timeout(max_seconds):
                await asyncio.shield(t)

    async def events(self, workflow_id: str) -> AsyncIterator[dict[str, Any]]:
        """Stream persisted events; ends when the workflow is terminal or waiting for approval."""
        last = 0
        while True:
            rows = await self._event_rows(workflow_id, last)
            for r in rows:
                last = r["id"]
                yield r
            if not rows:
                async with self.factory() as s:
                    wf = await s.get(Workflow, workflow_id)
                    done = wf is None or wf.status in TERMINAL | {
                        WorkflowStatus.AWAITING_APPROVAL.value
                    }
                if done:
                    return
            await asyncio.sleep(0.3)

    async def _event_rows(self, workflow_id: str, after_id: int) -> list[dict[str, Any]]:
        async with self.factory() as s:
            q = select(WorkflowEvent).where(
                WorkflowEvent.workflow_id == workflow_id, WorkflowEvent.id > after_id
            ).order_by(WorkflowEvent.id)  # fmt: skip
            return [
                {"id": e.id, "type": e.type, "at": e.created_at.isoformat(), **(e.data or {})}
                for e in (await s.execute(q)).scalars()
            ]

    async def history(self, workflow_id: str) -> list[dict[str, Any]]:
        return await self._event_rows(workflow_id, 0)

    async def shutdown(self) -> None:
        if self._recovery:
            self._recovery.cancel()
        for t in self._tasks.values():
            t.cancel()
        await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    # ---------- internals ----------
    async def _emit(self, wid: str, type_: str, data: dict[str, Any]) -> None:
        try:
            async with self.factory() as s:
                s.add(WorkflowEvent(workflow_id=wid, type=type_, data=data))
                await s.commit()
        except Exception as exc:  # event streaming must never break a run
            log.warning("event_persist_failed", error=type(exc).__name__)

    def _launch(self, wid: str, thread_id: str, graph_input: Any) -> None:
        self._tasks[wid] = asyncio.create_task(self._run(wid, thread_id, graph_input))

    async def _heartbeat(self, wid: str) -> None:
        """While this process runs a workflow, keep proving it is alive (so others do not steal it)."""
        while True:
            try:
                async with self.factory() as s:
                    await s.execute(
                        update(Workflow)
                        .where(Workflow.id == wid)
                        .values(heartbeat_at=datetime.now(UTC))
                    )
                    await s.commit()
            except Exception as exc:
                log.warning("heartbeat_failed", error=type(exc).__name__)
            await asyncio.sleep(self.heartbeat_seconds)

    async def recover_orphans(self, stale_seconds: float = 45.0) -> list[str]:
        """Resume workflows whose runner process died (status running, heartbeat stale).

        Safe with several API instances: a conditional UPDATE lets exactly one instance claim each orphan.
        Runs without any checkpoint (died before planning finished) cannot be resumed and are failed.
        """
        threshold = datetime.now(UTC) - timedelta(seconds=stale_seconds)
        async with self.factory() as s:
            rows = (
                await s.execute(
                    select(Workflow.id, Workflow.thread_id).where(
                        Workflow.status == WorkflowStatus.RUNNING.value,
                        (Workflow.heartbeat_at.is_(None)) | (Workflow.heartbeat_at < threshold),
                    )
                )
            ).all()
        recovered: list[str] = []
        for wid, thread_id in rows:
            if (t := self._tasks.get(wid)) and not t.done():
                continue  # this very process is running it
            async with self.factory() as s:
                claim = await s.execute(
                    update(Workflow)
                    .where(
                        Workflow.id == wid,
                        Workflow.status == WorkflowStatus.RUNNING.value,
                        (Workflow.heartbeat_at.is_(None)) | (Workflow.heartbeat_at < threshold),
                    )
                    .values(heartbeat_at=datetime.now(UTC))
                )
                await s.commit()
            if claim.rowcount != 1:
                continue  # another instance won the claim
            snap = await self.graph.aget_state({"configurable": {"thread_id": thread_id}})
            if not snap.values:
                await self._set_status(
                    wid, WorkflowStatus.FAILED,
                    error="Interrupted by a server restart before planning finished. Please run it again.",
                )  # fmt: skip
                await self._emit(wid, "failed", {"error": "interrupted"})
                continue
            await self._emit(wid, "recovered", {"note": "resumed after a server restart"})
            self._launch(wid, thread_id, None)  # None = continue from the last checkpoint
            recovered.append(wid)
        return recovered

    async def start_background(self) -> None:
        """Periodic orphan recovery (also covers an instance that died while others keep running)."""

        async def loop() -> None:
            while True:
                try:
                    await self.recover_orphans()
                except Exception as exc:
                    log.warning("recovery_failed", error=type(exc).__name__)
                await asyncio.sleep(15)

        self._recovery = asyncio.create_task(loop())

    async def _run(self, wid: str, thread_id: str, graph_input: Any) -> None:
        workflow_id_var.set(wid)
        beat = asyncio.create_task(self._heartbeat(wid))
        try:
            await self._run_inner(wid, thread_id, graph_input)
        finally:
            beat.cancel()

    async def _run_inner(self, wid: str, thread_id: str, graph_input: Any) -> None:
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 100}
        try:
            await self._set_status(wid, WorkflowStatus.RUNNING, started=True)
            await self._emit(wid, "started", {})
            async with asyncio.timeout(self.total_timeout):
                async for chunk in self.graph.astream(graph_input, config, stream_mode="updates"):
                    for node in chunk:
                        if node != "__interrupt__":
                            await self._emit(wid, "node", {"node": node})
            snap = await self.graph.aget_state(config)
            if snap.next:  # paused on interrupt -> waiting for human approval
                await self._set_status(wid, WorkflowStatus.AWAITING_APPROVAL)
                await self._emit(wid, "awaiting_approval", {})
                return
            await self._finish(wid, dict(snap.values))
        except asyncio.CancelledError:
            log.info("workflow_cancelled", workflow_id=wid)
            raise
        except TimeoutError:
            await self._set_status(wid, WorkflowStatus.TIMED_OUT, error="Workflow timed out")
            await self._emit(wid, "failed", {"error": "timeout"})
        except Exception as exc:
            log.error("workflow_crashed", workflow_id=wid, error=type(exc).__name__, exc_info=True)
            await self._set_status(wid, WorkflowStatus.FAILED, error="Internal workflow error")
            await self._emit(wid, "failed", {"error": "internal"})

    async def _set_status(
        self, wid: str, status: WorkflowStatus, *, error: str | None = None, started: bool = False
    ) -> None:
        async with self.factory() as s:
            wf = await s.get(Workflow, wid)
            if wf is None or wf.status == WorkflowStatus.CANCELLED.value:
                return
            wf.status = status.value
            if started and wf.started_at is None:
                wf.started_at = datetime.now(UTC)
            if status.is_terminal:
                wf.finished_at, wf.error = datetime.now(UTC), error
            await s.commit()

    async def _finish(self, wid: str, values: dict[str, Any]) -> None:
        status = WorkflowStatus(values.get("status", "failed"))
        async with self.factory() as s:
            wf = await s.get(Workflow, wid)
            if wf is None or wf.status == WorkflowStatus.CANCELLED.value:
                return
            wf.status, wf.finished_at = status.value, datetime.now(UTC)
            wf.error = values.get("error")
            wf.risk_level = values.get("risk_level", RiskLevel.LOW.value)
            wf.result = {"report": values.get("final_report", ""), "confidence": values.get("confidence", 0),
                         "verification": values.get("verification", {}),
                         "actions": values.get("pending_actions", [])}  # fmt: skip
            s.add(Report(workflow_id=wid, owner_id=wf.owner_id, title=f"Report: {wf.objective[:80]}",
                         body=values.get("final_report", "")))  # fmt: skip
            s.add(Notification(user_id=wf.owner_id,
                               kind="workflow_completed" if status is WorkflowStatus.COMPLETED else "workflow_failed",
                               message=f"Workflow {status.value}: {wf.objective[:80]}"))  # fmt: skip
            await audit(
                s,
                f"workflow.{status.value}",
                actor_id=wf.owner_id,
                resource_type="workflow",
                resource_id=wid,
            )
            await s.commit()
        await self._emit(
            wid,
            "completed" if status is WorkflowStatus.COMPLETED else "failed",
            {"status": status.value},
        )
