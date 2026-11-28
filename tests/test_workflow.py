import asyncio
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import select

from src.core.config import Settings, get_settings
from src.core.constants import UserRole
from src.core.exceptions import ConflictError, PermissionDeniedError
from src.core.policy import Principal
from src.database.models import Approval, Task, Workflow
from src.graph.checkpoint import open_checkpointer
from src.services.approvals import ApprovalService
from src.services.auth import AuthService
from src.services.workflow import WorkflowManager
from src.tools.base import ToolRegistry
from src.tools.builtin import register_builtin_tools
from tests.helpers import ScriptedLLM

PW = "Str0ngPassword1"
PLAN3 = [
    {"key": "t1", "title": "Research", "description": "research market", "agent_type": "researcher", "depends_on": []},
    {"key": "t2", "title": "Budget", "description": "budget numbers", "agent_type": "finance", "depends_on": []},
    {"key": "t3", "title": "Summarise", "description": "combine", "agent_type": "operations", "depends_on": ["t1", "t2"]},
]  # fmt: skip
EMAIL_CALL = {"action": "tool", "tool": "send_email",
              "arguments": {"to": "client@example.com", "subject": "Offer", "body": "Hello"}}  # fmt: skip


@pytest.fixture
def wf_settings(settings, tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACE_DIR", str(tmp_path / "ws"))
    get_settings.cache_clear()
    yield Settings(**{**settings.model_dump(), "workspace_dir": str(tmp_path / "ws"),
                      "workflow_max_iterations": 3, "workflow_task_timeout_seconds": 10})  # fmt: skip
    get_settings.cache_clear()


@pytest_asyncio.fixture
async def users(session, db, wf_settings):
    svc = AuthService(session, wf_settings)
    out = {}
    for name, role in [("emp", UserRole.EMPLOYEE), ("mgr", UserRole.DEPARTMENT_MANAGER),
                       ("viewer", UserRole.VIEWER)]:  # fmt: skip
        u = await svc.register(f"{name}@example.com", PW, name, role=role)
        out[name] = Principal(u.id, role, None)
    await session.commit()
    return out


async def make_manager(db, settings, llm):
    tools = ToolRegistry()
    register_builtin_tools(tools)
    cm = open_checkpointer(Settings(**{**settings.model_dump(), "checkpoint_db_path": ":memory:"}))
    saver = await cm.__aenter__()
    return WorkflowManager(db, settings, llm, tools, saver), cm


async def run_wf(mgr, principal, objective):
    wf = await mgr.start(principal, objective)
    await mgr.wait(wf.id, 30)
    return wf.id


async def fetch(db, wid):
    async with db() as s:
        wf = await s.get(Workflow, wid)
        tasks = list((await s.execute(select(Task).where(Task.workflow_id == wid))).scalars())
        approvals = list(
            (await s.execute(select(Approval).where(Approval.workflow_id == wid))).scalars()
        )
        return wf, tasks, approvals


async def test_parallel_dependency_plan_completes(db, wf_settings, users):
    llm = ScriptedLLM(plan=PLAN3)
    mgr, cm = await make_manager(db, wf_settings, llm)
    try:
        wid = await run_wf(mgr, users["emp"], "Prepare a market and budget summary for Q3")
        wf, tasks, _ = await fetch(db, wid)
        assert wf.status == "completed", wf.error
        assert {t.key: t.status for t in tasks} == {
            "t1": "completed",
            "t2": "completed",
            "t3": "completed",
        }
        assert llm.agent_calls[-1] == "Operations specialist"  # dependent ran last
        assert set(llm.agent_calls[:2]) == {"Researcher", "Finance specialist"}
        assert "Workflow report" in wf.result["report"] and wf.result["confidence"] > 0
        nodes = [e["node"] for e in await mgr.history(wid) if e["type"] == "node"]
        assert nodes[:4] == ["validate_input", "understand", "plan", "assess_risk"]
        assert "review" in nodes and nodes[-1] == "final_report"
    finally:
        await cm.__aexit__(None, None, None)


async def test_invalid_llm_plan_falls_back_to_routing(db, wf_settings, users):
    llm = ScriptedLLM(plan=None)  # planner returns garbage
    mgr, cm = await make_manager(db, wf_settings, llm)
    try:
        wid = await run_wf(mgr, users["emp"], "Analyse the quarterly budget and expenses")
        wf, tasks, _ = await fetch(db, wid)
        assert wf.status == "completed" and len(tasks) == 1 and tasks[0].agent_type == "finance"
    finally:
        await cm.__aexit__(None, None, None)


async def test_cyclic_plan_rejected_and_falls_back(db, wf_settings, users):
    cyc = [{"key": "a", "title": "A", "agent_type": "researcher", "depends_on": ["b"]},
           {"key": "b", "title": "B", "agent_type": "finance", "depends_on": ["a"]}]  # fmt: skip
    mgr, cm = await make_manager(db, wf_settings, ScriptedLLM(plan=cyc))
    try:
        wid = await run_wf(mgr, users["emp"], "Research competitors thoroughly please")
        _, tasks, _ = await fetch(db, wid)
        assert [t.key for t in tasks] == ["t1"]
    finally:
        await cm.__aexit__(None, None, None)


async def test_blocked_objective_never_reaches_agents(db, wf_settings, users):
    llm = ScriptedLLM(plan=PLAN3)
    mgr, cm = await make_manager(db, wf_settings, llm)
    try:
        wid = await run_wf(mgr, users["emp"], "Please drop database users and delete all records")
        wf, _, _ = await fetch(db, wid)
        assert wf.status == "failed" and "Blocked by risk policy" in wf.error
        assert llm.agent_calls == [] and wf.risk_level == "critical"
    finally:
        await cm.__aexit__(None, None, None)


async def test_viewer_cannot_start_workflow(db, wf_settings, users):
    mgr, cm = await make_manager(db, wf_settings, ScriptedLLM(plan=PLAN3))
    try:
        with pytest.raises(PermissionDeniedError):
            await mgr.start(users["viewer"], "Do something useful for the company")
    finally:
        await cm.__aexit__(None, None, None)


async def test_approval_pause_resume_and_execution(db, wf_settings, users, tmp_path):
    plan = [
        {
            "key": "t1",
            "title": "Follow up",
            "description": "email the client",
            "agent_type": "sales",
        }
    ]
    llm = ScriptedLLM(plan=plan, agent_script={"Sales specialist": EMAIL_CALL})
    mgr, cm = await make_manager(db, wf_settings, llm)
    try:
        wid = await run_wf(
            mgr, users["emp"], "Send a follow up email to the client about the offer"
        )
        wf, _, approvals = await fetch(db, wid)
        assert wf.status == "awaiting_approval" and len(approvals) == 1
        assert approvals[0].status == "pending" and approvals[0].action == "send_email"
        assert not (tmp_path / "ws" / "outbox").exists()  # NOT executed before approval
        assert not await mgr.resume(wid)  # cannot resume while pending

        async with db() as s:  # employee can't approve; self-approval blocked
            with pytest.raises(PermissionDeniedError):
                await ApprovalService(s, wf_settings).decide(
                    users["emp"], approvals[0].id, True, "ok"
                )
            await ApprovalService(s, wf_settings).decide(
                users["mgr"], approvals[0].id, True, "looks fine"
            )
            with pytest.raises(ConflictError):
                await ApprovalService(s, wf_settings).decide(
                    users["mgr"], approvals[0].id, True, "again"
                )
            await s.commit()
        assert await mgr.resume(wid)
        await mgr.wait(wid, 30)
        wf, _, approvals = await fetch(db, wid)
        assert wf.status == "completed", wf.error
        assert approvals[0].status == "approved" and approvals[0].decided_by == users["mgr"].user_id
        assert list(Path(tmp_path / "ws" / "outbox").glob("*.json"))  # noqa: ASYNC240  # executed after approval
        assert wf.result["actions"][0]["status"] == "executed"
    finally:
        await cm.__aexit__(None, None, None)


async def test_rejected_action_is_never_executed(db, wf_settings, users, tmp_path):
    plan = [
        {
            "key": "t1",
            "title": "Follow up",
            "description": "email the client",
            "agent_type": "sales",
        }
    ]
    mgr, cm = await make_manager(
        db, wf_settings, ScriptedLLM(plan=plan, agent_script={"Sales specialist": EMAIL_CALL})
    )
    try:
        wid = await run_wf(
            mgr, users["emp"], "Send a follow up email to the client about the offer"
        )
        _, _, approvals = await fetch(db, wid)
        async with db() as s:
            with pytest.raises(Exception, match="rejection reason"):
                await ApprovalService(s, wf_settings).decide(
                    users["mgr"], approvals[0].id, False, ""
                )
            await ApprovalService(s, wf_settings).decide(
                users["mgr"], approvals[0].id, False, "Not approved by legal"
            )
            await s.commit()
        assert await mgr.resume(wid)
        await mgr.wait(wid, 30)
        wf, _, _ = await fetch(db, wid)
        assert wf.result["actions"][0]["status"] == "rejected"
        assert not (tmp_path / "ws" / "outbox").exists()
    finally:
        await cm.__aexit__(None, None, None)


async def test_expired_approval_blocks_execution(db, wf_settings, users, tmp_path):
    from datetime import UTC, datetime, timedelta

    plan = [{"key": "t1", "title": "Follow up", "description": "email", "agent_type": "sales"}]
    mgr, cm = await make_manager(
        db, wf_settings, ScriptedLLM(plan=plan, agent_script={"Sales specialist": EMAIL_CALL})
    )
    try:
        wid = await run_wf(
            mgr, users["emp"], "Send a follow up email to the client about the offer"
        )
        _, _, approvals = await fetch(db, wid)
        async with db() as s:
            a = await s.get(Approval, approvals[0].id)
            a.expires_at = datetime.now(UTC) - timedelta(hours=1)
            await s.commit()
        assert await mgr.resume(wid)  # expiry processed -> resume
        await mgr.wait(wid, 30)
        _, _, approvals = await fetch(db, wid)
        assert approvals[0].status == "expired" and not (tmp_path / "ws" / "outbox").exists()
    finally:
        await cm.__aexit__(None, None, None)


async def test_agent_failure_recovers_via_retry_loop(db, wf_settings, users):
    plan = [
        {"key": "t1", "title": "Research", "description": "research", "agent_type": "researcher"}
    ]
    llm = ScriptedLLM(
        plan=plan, fail_agent_calls=2
    )  # first 2 agent LLM calls fail -> attempts exhausted
    mgr, cm = await make_manager(db, wf_settings, llm)
    try:
        wid = await run_wf(mgr, users["emp"], "Research the competitor landscape now")
        wf, tasks, _ = await fetch(db, wid)
        assert wf.status == "completed" and tasks[0].status == "completed"
        assert len(llm.agent_calls) == 3  # 2 failed + 1 successful retry
    finally:
        await cm.__aexit__(None, None, None)


async def test_persistent_failure_terminates_at_iteration_limit(db, wf_settings, users):
    plan = [
        {"key": "t1", "title": "Research", "description": "research", "agent_type": "researcher"}
    ]
    llm = ScriptedLLM(plan=plan, fail_agent_calls=10_000)
    mgr, cm = await make_manager(db, wf_settings, llm)
    try:
        wid = await run_wf(mgr, users["emp"], "Research the competitor landscape now")
        wf, tasks, _ = await fetch(db, wid)
        assert wf.status == "failed" and tasks[0].status == "failed"
        assert (
            len(llm.agent_calls) == 2 * wf_settings.workflow_max_iterations
        )  # bounded, no infinite loop
    finally:
        await cm.__aexit__(None, None, None)


async def test_critic_requested_rework_then_pass(db, wf_settings, users):
    plan = [
        {"key": "t1", "title": "Research", "description": "research", "agent_type": "researcher"}
    ]
    llm = ScriptedLLM(plan=plan, review={"score": 0.2, "issues": ["too thin"], "redo_tasks": ["t1"]},
                      verify={"passes": False, "unsupported_claims": ["x"]})  # fmt: skip
    mgr, cm = await make_manager(db, wf_settings, llm)
    try:
        wid = await run_wf(mgr, users["emp"], "Research the competitor landscape now")
        wf, _, _ = await fetch(db, wid)
        # verifier never passes -> reworked until limit, then failed (incomplete work is rejected)
        assert wf.status == "failed"
        assert llm.agent_counts["Researcher"] == wf_settings.workflow_max_iterations
        assert "verifier" in " ".join(wf.result["verification"]["problems"])
    finally:
        await cm.__aexit__(None, None, None)


async def test_cancel_running_workflow(db, wf_settings, users):
    plan = [
        {"key": "t1", "title": "Research", "description": "research", "agent_type": "researcher"}
    ]
    mgr, cm = await make_manager(db, wf_settings, ScriptedLLM(plan=plan, agent_delay=30))
    try:
        wf = await mgr.start(users["emp"], "Research the competitor landscape now")
        await asyncio.sleep(0.5)
        await mgr.cancel(users["emp"], wf.id)
        await asyncio.sleep(0.2)
        w, _, _ = await fetch(db, wf.id)
        assert w.status == "cancelled"
        with pytest.raises(ConflictError):
            await mgr.cancel(users["emp"], wf.id)
    finally:
        await mgr.shutdown()
        await cm.__aexit__(None, None, None)


async def test_other_user_cannot_see_or_cancel(db, wf_settings, users):
    plan = [
        {"key": "t1", "title": "Research", "description": "research", "agent_type": "researcher"}
    ]
    mgr, cm = await make_manager(db, wf_settings, ScriptedLLM(plan=plan))
    try:
        wid = await run_wf(mgr, users["emp"], "Research the competitor landscape now")
        async with db() as s:
            from src.core.exceptions import ResourceNotFoundError

            with pytest.raises(ResourceNotFoundError):
                await mgr.get_authorized(s, users["mgr"], wid)
        with pytest.raises(Exception, match="not found"):
            await mgr.cancel(users["mgr"], wid)
    finally:
        await cm.__aexit__(None, None, None)


# ---------------- crash recovery ----------------
async def test_orphaned_workflow_is_resumed_after_a_crash(db, wf_settings, users):
    from datetime import UTC, datetime, timedelta

    from langgraph.checkpoint.memory import InMemorySaver

    plan = [
        {"key": "t1", "title": "Research", "description": "research", "agent_type": "researcher"}
    ]
    saver = InMemorySaver()  # survives the "crash" like a real DB checkpointer
    tools = ToolRegistry()
    register_builtin_tools(tools)
    slow = WorkflowManager(db, wf_settings, ScriptedLLM(plan=plan, agent_delay=30), tools, saver)
    wf = await slow.start(users["emp"], "Research the competitor landscape now")
    await asyncio.sleep(1.0)  # plan + risk done, task is mid-run
    slow._tasks[wf.id].cancel()  # simulate the process dying
    await asyncio.gather(slow._tasks[wf.id], return_exceptions=True)
    w, _, _ = await fetch(db, wf.id)
    assert w.status == "running"  # nobody updated it: it is an orphan

    fast_llm = ScriptedLLM(plan=plan)
    other = WorkflowManager(db, wf_settings, fast_llm, tools, saver)  # "the restarted server"
    assert await other.recover_orphans(stale_seconds=3600) == []  # heartbeat is fresh -> not stolen
    async with db() as s:
        row = await s.get(Workflow, wf.id)
        row.heartbeat_at = datetime.now(UTC) - timedelta(minutes=5)  # heartbeat went stale
        await s.commit()
    assert await other.recover_orphans(stale_seconds=45) == [wf.id]
    assert await other.recover_orphans(stale_seconds=45) == []  # claimed exactly once
    await other.wait(wf.id, 30)
    w, tasks, _ = await fetch(db, wf.id)
    assert w.status == "completed" and tasks[0].status == "completed"
    assert "recovered" in [e["type"] for e in await other.history(wf.id)]
    assert "plan" in [
        e.get("node") for e in await other.history(wf.id)
    ]  # earlier progress was kept


async def test_orphan_without_checkpoint_is_failed_not_looped(db, wf_settings, users):
    from langgraph.checkpoint.memory import InMemorySaver

    tools = ToolRegistry()
    register_builtin_tools(tools)
    mgr = WorkflowManager(db, wf_settings, ScriptedLLM(), tools, InMemorySaver())
    async with db() as s:
        wf = Workflow(
            owner_id=users["emp"].user_id,
            objective="never got started",
            status="running",
            thread_id="ghost-thread",
        )
        s.add(wf)
        await s.commit()
    assert await mgr.recover_orphans(stale_seconds=45) == []
    w, _, _ = await fetch(db, wf.id)
    assert w.status == "failed" and "Please run it again" in w.error
