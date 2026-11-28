"""Assemble the LangGraph StateGraph: main graph + review subgraph + persistence wrapper."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.core.constants import TaskStatus
from src.core.logging import get_logger
from src.graph.nodes import Node, build_nodes
from src.graph.state import GraphDeps, WorkflowState

log = get_logger(__name__)


def _persisted(name: str, fn: Node, deps: GraphDeps) -> Node:
    async def wrapper(state: WorkflowState) -> dict[str, Any]:
        update = await fn(state)
        try:
            await deps.recorder.save({**state, **update}, name)
        except Exception as exc:  # persistence problems must not kill the run
            log.error("state_persist_failed", node=name, error=type(exc).__name__)
        return update

    return wrapper


def build_review_subgraph(nodes: dict[str, Node], deps: GraphDeps) -> Any:
    """Subgraph: critic -> verifier -> decide (retry decision)."""
    g = StateGraph(WorkflowState)
    for n in ("critic", "verifier", "decide"):
        g.add_node(n, _persisted(n, nodes[n], deps))
    g.add_edge(START, "critic")
    g.add_edge("critic", "verifier")
    g.add_edge("verifier", "decide")
    g.add_edge("decide", END)
    return g.compile()


def _tasks_remaining(state: WorkflowState) -> bool:
    tasks = state["tasks"]
    return any(
        t["status"] == TaskStatus.PENDING.value
        and all(tasks[d]["status"] in (TaskStatus.COMPLETED.value, TaskStatus.FAILED.value, TaskStatus.SKIPPED.value) for d in t["depends_on"])
        for t in tasks.values()
    )  # fmt: skip


def build_workflow_graph(deps: GraphDeps, checkpointer: Any) -> Any:
    nodes = build_nodes(deps)
    g = StateGraph(WorkflowState)
    for name in ("validate_input", "understand", "plan", "assess_risk", "execute_tasks",
                 "request_approval", "execute_actions", "final_report"):  # fmt: skip
        g.add_node(name, _persisted(name, nodes[name], deps))
    g.add_node("review", build_review_subgraph(nodes, deps))  # subgraph as a node

    g.add_edge(START, "validate_input")
    g.add_conditional_edges("validate_input", lambda s: s["route"],
                            {"ok": "understand", "invalid": "final_report"})  # fmt: skip
    g.add_edge("understand", "plan")
    g.add_edge("plan", "assess_risk")
    g.add_conditional_edges("assess_risk", lambda s: "blocked" if s.get("blocked") else "go",
                            {"blocked": "final_report", "go": "execute_tasks"})  # fmt: skip
    g.add_conditional_edges("execute_tasks", lambda s: "more" if _tasks_remaining(s) else "review",
                            {"more": "execute_tasks", "review": "review"})  # fmt: skip

    def after_review(s: WorkflowState) -> str:
        if s.get("route") == "retry":
            return "retry"
        has_pending = any(a["status"] == "pending" for a in s.get("pending_actions", []))
        verified = s.get("verification", {}).get("passes", False)
        return "approve" if has_pending and verified else "report"

    g.add_conditional_edges("review", after_review, {"retry": "execute_tasks",
                            "approve": "request_approval", "report": "final_report"})  # fmt: skip
    g.add_edge("request_approval", "execute_actions")
    g.add_edge("execute_actions", "final_report")
    g.add_edge("final_report", END)
    return g.compile(checkpointer=checkpointer)
