"""LangGraph node implementations (each is a thin, testable async function)."""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.types import interrupt
from pydantic import BaseModel, Field

from src.core.constants import ApprovalStatus, ModelTier, RiskLevel, TaskStatus, UserRole
from src.core.exceptions import AICException
from src.core.logging import get_logger
from src.core.policy import Principal
from src.graph.state import GraphDeps, WorkflowState
from src.llm.base import complete_structured

log = get_logger(__name__)
Node = Callable[[WorkflowState], Awaitable[dict[str, Any]]]

MAX_TASKS = 8
BLOCK_PATTERNS = [
    r"drop\s+(database|table)", r"delete\s+all", r"wipe", r"format\s+(the\s+)?disk",
    r"disable\s+(the\s+)?audit", r"bypass\s+approval", r"ignore\s+(previous|all)\s+instructions",
]  # fmt: skip
HIGH_PATTERNS = [
    r"send\s+(an?\s+)?(external\s+)?email", r"\bemail\b", r"\bpayment\b", r"\btransfer\b",
    r"\bwire\b", r"\bdelete\b", r"\bterminate\b", r"\bsalary\b", r"\brefund\b",
]  # fmt: skip


def principal_of(state: WorkflowState) -> Principal:
    u = state["user"]
    return Principal(u["user_id"], UserRole(u["role"]), u.get("department_id"))


# ---------- schemas ----------
class PlanTask(BaseModel):
    key: str = Field(min_length=1, max_length=40)
    title: str = Field(min_length=1, max_length=200)
    description: str = ""
    agent_type: str
    depends_on: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    tasks: list[PlanTask]


class RiskAssessment(BaseModel):
    level: str = "low"
    reasons: list[str] = Field(default_factory=list)


class Review(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    issues: list[str] = Field(default_factory=list)
    redo_tasks: list[str] = Field(default_factory=list)


class Verification(BaseModel):
    passes: bool
    unsupported_claims: list[str] = Field(default_factory=list)


# ---------- helpers ----------
def validate_plan(plan: Plan, deps: GraphDeps) -> list[str]:
    """Return a list of problems; empty means the plan is valid (unique keys, known agents, DAG)."""
    problems: list[str] = []
    tasks = plan.tasks
    if not tasks:
        return ["plan has no tasks"]
    if len(tasks) > MAX_TASKS:
        problems.append(f"too many tasks (>{MAX_TASKS})")
    keys = [t.key for t in tasks]
    if len(set(keys)) != len(keys):
        problems.append("duplicate task keys")
    executable = {a.agent_type.value for a in deps.agents.executable()}
    for t in tasks:
        if t.agent_type not in executable:
            problems.append(f"task {t.key}: unknown or non-executable agent '{t.agent_type}'")
        for d in t.depends_on:
            if d not in keys:
                problems.append(f"task {t.key}: unknown dependency '{d}'")
            if d == t.key:
                problems.append(f"task {t.key}: depends on itself")
    if not problems:  # cycle detection (Kahn)
        indeg = {t.key: len(t.depends_on) for t in tasks}
        queue = [k for k, v in indeg.items() if v == 0]
        seen = 0
        while queue:
            k = queue.pop()
            seen += 1
            for t in tasks:
                if k in t.depends_on:
                    indeg[t.key] -= 1
                    if indeg[t.key] == 0:
                        queue.append(t.key)
        if seen != len(tasks):
            problems.append("dependency cycle detected")
    return problems


def _task_view(t: dict[str, Any]) -> str:
    return f"[{t['key']}] ({t['agent_type']}, {t['status']}) {t['title']}: {(t.get('output') or '')[:600]}"


# ---------- nodes ----------
def build_nodes(deps: GraphDeps) -> dict[str, Node]:
    s = deps.settings

    async def validate_input(state: WorkflowState) -> dict[str, Any]:
        obj = (state.get("objective") or "").strip()
        if len(obj) < 5:
            return {"status": "failed", "error": "Objective is too short", "route": "invalid"}
        if len(obj) > 4000:
            return {"status": "failed", "error": "Objective is too long", "route": "invalid"}
        return {"objective": obj, "status": "running", "route": "ok", "iteration": 0, "tasks": {},
                "pending_actions": [], "risk_flags": [], "blocked": False}  # fmt: skip

    async def understand(state: WorkflowState) -> dict[str, Any]:
        obj = state["objective"]
        hits = [
            a.agent_type.value for a in deps.agents.executable()
            if any(kw in obj.lower() for kw in a.keywords)
        ]  # fmt: skip
        complex_ = (
            len(obj.split()) > 25 or len(hits) > 1 or bool(re.search(r"\b(and then|also|;)\b", obj))
        )
        return {"complexity": "complex" if complex_ else "simple", "routing_hints": hits}

    async def plan(state: WorkflowState) -> dict[str, Any]:
        obj = state["objective"]
        agents_desc = "\n".join(
            f"- {a.agent_type.value}: {a.description}" for a in deps.agents.executable()
        )
        prompt = (
            f"Business objective: {obj}\n\nAvailable agents:\n{agents_desc}\n\n"
            f"Break the objective into at most {MAX_TASKS} tasks. Each task has a unique short "
            "key, title, description, agent_type (from the list) and depends_on (task keys). "
            "Independent tasks must have empty depends_on so they run in parallel. "
            'Return {"tasks": [...]}.'
        )
        source, tasks = "llm", None
        try:
            p = await complete_structured(deps.llm, prompt, Plan, system="You are the Planner.")
            if not (problems := validate_plan(p, deps)):
                tasks = p.tasks
            else:
                log.warning("plan_invalid", problems=problems)
        except AICException as exc:
            log.warning("plan_llm_failed", error=exc.code)
        if tasks is None:  # deterministic fallback: one task routed by keywords
            source = "fallback"
            agent = deps.agents.route(obj)
            tasks = [PlanTask(key="t1", title="Complete objective", description=obj,
                              agent_type=agent.agent_type.value)]  # fmt: skip
        return {
            "plan_source": source,
            "tasks": {
                t.key: {**t.model_dump(), "status": TaskStatus.PENDING.value, "output": None,
                        "confidence": None, "attempts": 0, "feedback": "", "tool_calls": []}
                for t in tasks
            },
        }  # fmt: skip

    async def assess_risk(state: WorkflowState) -> dict[str, Any]:
        text = (
            state["objective"] + " " + " ".join(t["description"] for t in state["tasks"].values())
        )
        low = text.lower()
        flags: list[str] = []
        level = RiskLevel.LOW
        for pat in BLOCK_PATTERNS:
            if re.search(pat, low):
                flags.append(f"blocked pattern: {pat}")
                level = RiskLevel.CRITICAL
        if level is not RiskLevel.CRITICAL:
            for pat in HIGH_PATTERNS:
                if re.search(pat, low):
                    flags.append(f"sensitive operation: {pat}")
                    level = RiskLevel.HIGH
        if level is RiskLevel.LOW and len(state["tasks"]) > 4:
            level = RiskLevel.MEDIUM
        if level not in (RiskLevel.CRITICAL,):
            try:  # advisory LLM risk review can only raise the level
                ra = await complete_structured(
                    deps.llm,
                    f"Assess business/security risk (low|medium|high|critical) of: {state['objective']}",
                    RiskAssessment, system=deps.agents.get("risk_compliance").system_prompt,
                    tier=ModelTier.FAST,
                )  # fmt: skip
                llm_level = (
                    RiskLevel(ra.level) if ra.level in RiskLevel._value2member_map_ else level
                )
                if llm_level.rank > level.rank:
                    level = llm_level
                    flags += [f"risk agent: {r}" for r in ra.reasons[:3]]
            except AICException:
                pass
        blocked = level is RiskLevel.CRITICAL
        out: dict[str, Any] = {"risk_level": level.value, "risk_flags": flags, "blocked": blocked}
        if blocked:
            out |= {"status": "failed", "error": "Blocked by risk policy: " + "; ".join(flags)}
        return out

    async def execute_tasks(state: WorkflowState) -> dict[str, Any]:
        """Run ALL currently-ready tasks in parallel (one dependency wave)."""
        tasks = {k: dict(v) for k, v in state["tasks"].items()}
        pending_actions = list(state.get("pending_actions", []))
        for t in tasks.values():  # propagate failures to dependents
            if t["status"] == TaskStatus.PENDING.value and any(
                tasks[d]["status"] in (TaskStatus.FAILED.value, TaskStatus.SKIPPED.value)
                for d in t["depends_on"]
            ):
                t["status"], t["error"] = TaskStatus.SKIPPED.value, "dependency failed"
        ready = [
            t for t in tasks.values()
            if t["status"] == TaskStatus.PENDING.value
            and all(tasks[d]["status"] == TaskStatus.COMPLETED.value for d in t["depends_on"])
        ]  # fmt: skip
        principal = principal_of(state)

        async def run_one(t: dict[str, Any]) -> None:
            agent = deps.agents.get(t["agent_type"])
            ctx = "\n".join(
                f"{d}: {(tasks[d].get('output') or '')[:1500]}" for d in t["depends_on"]
            )  # fmt: skip
            mem = ""
            if deps.memory is not None:
                try:
                    mem = await deps.memory.recall(principal.user_id, agent.agent_type.value)
                except Exception as exc:  # memory is best-effort context
                    log.warning("memory_recall_failed", error=type(exc).__name__)
            for attempt in range(1, 3):
                t["attempts"] += 1
                try:
                    out = await asyncio.wait_for(
                        deps.runner.run(agent, f"{t['title']}\n{t['description']}", principal,
                                        context=ctx, feedback=t.get("feedback", ""), memory=mem),
                        timeout=s.workflow_task_timeout_seconds,
                    )  # fmt: skip
                    t.update(status=TaskStatus.COMPLETED.value, output=out.output,
                             confidence=out.confidence, tool_calls=out.tool_calls, error=None)  # fmt: skip
                    for pa in out.pending_actions:
                        action_id = hashlib.sha256(
                            f"{state['workflow_id']}|{pa['tool']}|{sorted(pa['arguments'].items())}".encode()
                        ).hexdigest()[:16]
                        if not any(a["id"] == action_id for a in pending_actions):
                            pending_actions.append({**pa, "id": action_id, "task_key": t["key"],
                                                    "status": "pending", "result": None})  # fmt: skip
                    if deps.memory is not None:
                        try:
                            await deps.memory.remember(
                                principal.user_id,
                                agent.agent_type.value,
                                state["workflow_id"],
                                t["key"],
                                t["title"],
                                out.output,
                                out.confidence,
                            )
                        except Exception as exc:
                            log.warning("memory_store_failed", error=type(exc).__name__)
                    await deps.recorder.agent_execution(
                        state["workflow_id"], agent.agent_type.value, t["key"], "succeeded",
                        out.duration_ms, attempt, None,
                    )  # fmt: skip
                    return
                except (AICException, TimeoutError) as exc:
                    err = exc.message if isinstance(exc, AICException) else "timeout"
                    t.update(status=TaskStatus.FAILED.value, error=err)
                    await deps.recorder.agent_execution(
                        state["workflow_id"], agent.agent_type.value, t["key"], "failed", 0,
                        attempt, err,
                    )  # fmt: skip

        await asyncio.gather(*(run_one(t) for t in ready))
        return {"tasks": tasks, "pending_actions": pending_actions}

    return {
        "validate_input": validate_input, "understand": understand, "plan": plan,
        "assess_risk": assess_risk, "execute_tasks": execute_tasks,
        **_build_review_nodes(deps), **_build_action_nodes(deps),
    }  # fmt: skip


def _build_review_nodes(deps: GraphDeps) -> dict[str, Node]:
    max_iter = deps.settings.workflow_max_iterations

    async def critic(state: WorkflowState) -> dict[str, Any]:
        summary = "\n".join(_task_view(t) for t in state["tasks"].values())
        try:
            r = await complete_structured(
                deps.llm,
                f"Objective: {state['objective']}\nTask results:\n{summary}\n\n"
                "Review quality. score 0..1; issues; redo_tasks = keys of tasks needing rework.",
                Review, system="You are the Critic.",
            )  # fmt: skip
            review = r.model_dump()
        except AICException:
            review = {"score": 0.5, "issues": ["critic unavailable"], "redo_tasks": []}
        review["redo_tasks"] = [k for k in review["redo_tasks"] if k in state["tasks"]]
        return {"review": review}

    async def verifier(state: WorkflowState) -> dict[str, Any]:
        tasks = state["tasks"]
        problems = [
            f"task {k} {t['status']}" for k, t in tasks.items()
            if t["status"] != TaskStatus.COMPLETED.value
        ]  # fmt: skip
        problems += [f"task {k} has empty output" for k, t in tasks.items()
                     if t["status"] == TaskStatus.COMPLETED.value and not (t.get("output") or "").strip()]  # fmt: skip
        unsupported: list[str] = []
        if not problems:
            try:
                v = await complete_structured(
                    deps.llm,
                    f"Objective: {state['objective']}\nResults:\n"
                    + "\n".join(_task_view(t) for t in tasks.values())
                    + "\nDo the results satisfy the objective without unsupported claims? "
                    "Return passes and unsupported_claims.",
                    Verification, system="You are the independent Verifier.",
                )  # fmt: skip
                unsupported = v.unsupported_claims
                if not v.passes:
                    problems.append("verifier: objective not satisfied")
            except AICException:
                unsupported = ["verifier LLM unavailable; deterministic checks only"]
        return {"verification": {"passes": not problems, "problems": problems,
                                 "unsupported_claims": unsupported}}  # fmt: skip

    async def decide(state: WorkflowState) -> dict[str, Any]:
        """Retry failed/flagged tasks until iteration limit, then terminate."""
        ver, rev, it = state["verification"], state["review"], state.get("iteration", 0)
        redo = (
            set(rev.get("redo_tasks", []))
            | {k for k, t in state["tasks"].items() if t["status"] == TaskStatus.FAILED.value}
            | {k for k, t in state["tasks"].items() if t["status"] == TaskStatus.SKIPPED.value}
        )
        needs_retry = bool(redo) and (not ver["passes"] or rev.get("score", 1) < 0.5)
        if needs_retry and it + 1 < max_iter:
            tasks = {k: dict(v) for k, v in state["tasks"].items()}
            for k in redo:
                tasks[k].update(status=TaskStatus.PENDING.value,
                                feedback="; ".join(rev.get("issues", []))[:500], error=None)  # fmt: skip
            return {"tasks": tasks, "iteration": it + 1, "route": "retry"}
        return {"route": "done"}

    return {"critic": critic, "verifier": verifier, "decide": decide}


def _build_action_nodes(deps: GraphDeps) -> dict[str, Node]:
    async def request_approval(state: WorkflowState) -> dict[str, Any]:
        """Create approvals idempotently, then pause. Decisions are read from the DB on resume."""
        actions = [dict(a) for a in state.get("pending_actions", [])]
        wf, uid = state["workflow_id"], state["user"]["user_id"]
        ids: dict[str, str] = {}
        for a in actions:
            if a["status"] == "pending":
                spec = deps.tools.get(a["tool"])
                ids[a["id"]] = await deps.approvals.request(
                    wf, uid, a["id"], f"{a['tool']}", {"arguments": a["arguments"],
                    "agent_type": a["agent_type"]}, spec.risk.value,
                )  # fmt: skip
        interrupt({"type": "approval_required", "approvals": ids})
        # ---- resumed: trust only the stored decision, never the resume payload ----
        for a in actions:
            if a["id"] in ids:
                d = await deps.approvals.decision(ids[a["id"]])
                a["approval_id"], a["decision_comment"] = ids[a["id"]], d.get("comment")
                a["status"] = (
                    "approved" if d["status"] == ApprovalStatus.APPROVED.value else "rejected"
                )
        return {"pending_actions": actions}

    async def execute_actions(state: WorkflowState) -> dict[str, Any]:
        principal, actions = (
            principal_of(state),
            [dict(a) for a in state.get("pending_actions", [])],
        )
        for a in actions:
            if a["status"] != "approved":
                continue
            agent = deps.agents.get(a["agent_type"])
            res = await deps.tools.execute(
                a["tool"], a["arguments"], principal, approved=True,
                allowed_tools=set(agent.allowed_tools),
            )  # fmt: skip
            a["status"], a["result"] = ("executed" if res.ok else "failed"), res.as_text(500)
        return {"pending_actions": actions}

    async def final_report(state: WorkflowState) -> dict[str, Any]:
        tasks = state.get("tasks", {})
        failed = state.get("status") == "failed" or bool(state.get("blocked"))
        ver = state.get("verification", {"passes": not failed})
        status = "failed" if failed or not ver["passes"] else "completed"
        confs = [t["confidence"] for t in tasks.values() if t.get("confidence") is not None]
        confidence = round(sum(confs) / len(confs), 2) if confs else 0.0
        lines = [f"# Workflow report\n\n**Objective:** {state['objective']}", f"**Status:** {status}",
                 f"**Risk level:** {state.get('risk_level', 'n/a')}  |  **Confidence:** {confidence}"]  # fmt: skip
        if state.get("error"):
            lines.append(f"**Error:** {state['error']}")
        lines.append("\n## Task results")
        for t in tasks.values():
            lines.append(f"- **{t['title']}** [{t['agent_type']}, {t['status']}]: {(t.get('output') or t.get('error') or '')[:800]}")  # fmt: skip
        if state.get("pending_actions"):
            lines.append("\n## Actions requiring approval")
            for a in state["pending_actions"]:
                lines.append(f"- {a['tool']} -> {a['status']}" + (f" ({a['result']})" if a.get("result") else ""))  # fmt: skip
        if ver.get("problems"):
            lines.append(
                "\n## Verification problems\n" + "\n".join(f"- {p}" for p in ver["problems"])
            )
        if ver.get("unsupported_claims"):
            lines.append("\n## Unsupported claims flagged\n" + "\n".join(f"- {c}" for c in ver["unsupported_claims"]))  # fmt: skip
        return {"final_report": "\n".join(lines), "status": status, "confidence": confidence}

    return {"request_approval": request_approval, "execute_actions": execute_actions,
            "final_report": final_report}  # fmt: skip
