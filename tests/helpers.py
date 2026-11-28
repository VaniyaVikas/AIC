import asyncio
import json

from src.core.constants import ModelTier
from src.core.exceptions import LLMProviderError
from src.llm.base import LLMProvider, LLMResponse


def j(**kw):
    return json.dumps(kw)


class ScriptedLLM(LLMProvider):
    """Routes by system prompt so one object can play every role in a workflow."""

    def __init__(self, plan=None, agent_script=None, review=None, verify=None, risk="low",
                 fail_agent_calls=0, agent_delay=0.0):  # fmt: skip
        self.plan = plan
        self.agent_script = agent_script or {}
        self.review = review or {"score": 0.9, "issues": [], "redo_tasks": []}
        self.verify = verify or {"passes": True, "unsupported_claims": []}
        self.risk = risk
        self.fail_agent_calls = fail_agent_calls
        self.agent_delay = agent_delay
        self.agent_calls: list[str] = []
        self.agent_prompts: list[str] = []
        self.agent_counts: dict[str, int] = {}

    async def complete(self, prompt, *, system="", tier=ModelTier.PRIMARY, temperature=0.2):
        if system == "You are the Planner.":
            if self.plan is None:
                return LLMResponse("garbage", "fake")
            return LLMResponse(json.dumps({"tasks": self.plan}), "fake")
        if "Risk and Compliance" in system:
            return LLMResponse(j(level=self.risk, reasons=["scripted"]), "fake")
        if system == "You are the Critic.":
            return LLMResponse(json.dumps(self.review), "fake")
        if system == "You are the independent Verifier.":
            return LLMResponse(json.dumps(self.verify), "fake")
        if system.startswith("You answer strictly from the provided context"):
            return LLMResponse("Employees get 24 days of annual leave [1].", "fake")
        # an executable agent: identify by the first words of its prompt
        agent = system.split(".")[0].replace("You are the ", "")
        self.agent_calls.append(agent)
        self.agent_prompts.append(prompt)
        n = self.agent_counts[agent] = self.agent_counts.get(agent, 0) + 1
        if self.agent_delay:
            await asyncio.sleep(self.agent_delay)
        if self.fail_agent_calls and len(self.agent_calls) <= self.fail_agent_calls:
            raise LLMProviderError("scripted failure")
        script = self.agent_script.get(agent)
        if script and "You called" not in prompt:
            return LLMResponse(json.dumps(script), "fake")
        return LLMResponse(j(action="final", answer=f"{agent} result #{n}", confidence=0.8), "fake")
