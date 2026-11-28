"""Offline DEMO language model (LLM_PROVIDER=demo).

Deterministic and clearly labelled: it lets you explore the whole platform (planning, parallel agents,
approvals, reports) without a Groq key. It does not reason about anything; never use it for real work.
"""

from __future__ import annotations

import json
import re

from src.agents.registry import AgentRegistry
from src.core.constants import ModelTier
from src.llm.base import LLMProvider, LLMResponse

TAG = "(demo)"


class DemoLLM(LLMProvider):
    def __init__(self) -> None:
        self.registry = AgentRegistry()

    # ---- planner ----
    def _plan(self, prompt: str) -> str:
        m = re.search(r"Business objective: (.*?)\n\nAvailable agents", prompt, re.S)
        objective = (m.group(1) if m else prompt).strip()
        main = self.registry.route(objective)
        side = "operations" if main.agent_type.value == "data_analyst" else "data_analyst"
        tasks = [
            {"key": "t1", "title": "Gather background and context", "agent_type": "researcher",
             "description": f"Collect facts relevant to: {objective}", "depends_on": []},
            {"key": "t2", "title": f"{main.name}: core analysis", "agent_type": main.agent_type.value,
             "description": objective, "depends_on": []},
            {"key": "t3", "title": "Check supporting data", "agent_type": side,
             "description": f"Look for supporting numbers for: {objective}", "depends_on": []},
            {"key": "t4", "title": "Consolidate findings", "agent_type": "operations",
             "description": "Combine the outputs of the previous tasks into one summary.",
             "depends_on": ["t1", "t2", "t3"]},
        ]  # fmt: skip
        if main.agent_type.value == "researcher":
            tasks = [t for t in tasks if t["key"] != "t3"]
            tasks[-1]["depends_on"] = ["t1", "t2"]
        return json.dumps({"tasks": tasks})

    # ---- agents ----
    def _agent(self, prompt: str, system: str) -> str:
        task = prompt.split("\n", 1)[0].replace("Task: ", "")[:120]
        wants_email = re.search(r"\bemail\b", prompt.split("Available tools")[0], re.I)
        can_email = "send_email:" in prompt
        if wants_email and can_email and "You called" not in prompt:
            return json.dumps({
                "action": "tool", "tool": "send_email",
                "arguments": {"to": "client@example.com", "subject": "Follow-up from AIC Enterprise",
                              "body": f"Hello,\n\nFollowing up on: {task}\n\nBest regards,\nAIC Enterprise"},
            })  # fmt: skip
        role = system.split(".")[0].replace("You are the ", "").strip()
        return json.dumps({
            "action": "final", "confidence": 0.84,
            "answer": f"{TAG} {role} completed '{task}'. Key points: the request was analysed, "
                      "three supporting findings were recorded and the next step is ready for review.",
        })  # fmt: skip

    async def complete(
        self, prompt: str, *, system: str = "", tier: ModelTier = ModelTier.PRIMARY,
        temperature: float = 0.2,
    ) -> LLMResponse:  # fmt: skip
        if system == "You are the Planner.":
            text = self._plan(prompt)
        elif "Risk and Compliance" in system:
            text = json.dumps({"level": "low", "reasons": []})
        elif system == "You are the Critic.":
            text = json.dumps({"score": 0.88, "issues": [], "redo_tasks": []})
        elif system == "You are the independent Verifier.":
            text = json.dumps({"passes": True, "unsupported_claims": []})
        elif system.startswith("You answer strictly from the provided context"):
            text = f"{TAG} The documents state the relevant policy [1]."
        elif system.startswith("You are a helpful enterprise assistant"):
            text = f"{TAG} I am running in demo mode, so I cannot answer open questions. Upload documents and ask about them."
        else:
            text = self._agent(prompt, system)
        return LLMResponse(
            text=text,
            model="demo",
            latency_ms=5,
            prompt_tokens=len(prompt) // 4,
            completion_tokens=len(text) // 4,
        )
