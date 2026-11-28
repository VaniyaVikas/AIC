"""Deterministic agent registry: definitions, capabilities, tool allowlists, routing."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.core.constants import AgentType
from src.core.exceptions import ResourceNotFoundError


@dataclass(frozen=True)
class AgentDefinition:
    agent_type: AgentType
    name: str
    description: str
    system_prompt: str
    capabilities: tuple[str, ...] = ()
    allowed_tools: frozenset[str] = frozenset()
    keywords: tuple[str, ...] = ()
    executable: bool = True  # False = control-plane agent used by the graph itself
    metadata: dict = field(default_factory=dict, compare=False, hash=False)


_COMMON = frozenset({"calculator", "current_time", "search_knowledge"})
_BASE_RULES = (
    " Be accurate and concise. Use tools when you need facts; never invent data, sources or "
    "tool results. If information is missing, say so explicitly."
)


def _d(t, name, desc, prompt, caps, tools=(), kw=(), executable=True):  # type: ignore[no-untyped-def]
    return AgentDefinition(
        AgentType(t), name, desc, prompt + _BASE_RULES, tuple(caps),
        frozenset(tools) | _COMMON if executable else frozenset(tools), tuple(kw), executable,
    )  # fmt: skip


DEFAULT_AGENTS: list[AgentDefinition] = [
    _d("supervisor", "Supervisor", "Coordinates agents and controls workflow execution.",
       "You are the Supervisor of an enterprise AI workforce.", ["coordination"], executable=False),
    _d("planner", "Planner", "Breaks objectives into dependency-ordered tasks.",
       "You are the Planner.", ["planning", "task_decomposition"], executable=False),
    _d("researcher", "Researcher", "Researches topics using permitted knowledge and tools.",
       "You are the Researcher. Gather evidence and cite sources.", ["research", "summarization"],
       ["files.read_file", "files.list_files"], ["research", "investigate", "find", "analyze market", "competitor", "sources"]),
    _d("critic", "Critic", "Reviews outputs for quality, gaps and logic errors.",
       "You are the Critic.", ["review", "quality"], executable=False),
    _d("verifier", "Verifier", "Independently verifies results against requirements.",
       "You are the Verifier.", ["verification"], executable=False),
    _d("risk_compliance", "Risk & Compliance", "Assesses business, security and compliance risk.",
       "You are the Risk and Compliance officer.", ["risk_assessment", "compliance"],
       ["business.get_policy"], ["risk", "compliance", "policy", "audit"], executable=False),
    _d("hr", "HR Agent", "Recruitment, resumes, employee workflows.",
       "You are the HR specialist.", ["recruitment", "resume_analysis", "employee_records"],
       ["business.get_policy", "files.read_file"], ["hr", "recruit", "resume", "candidate", "employee", "hiring", "interview", "onboarding"]),
    _d("sales", "Sales Agent", "Leads, follow-ups, sales reports.",
       "You are the Sales specialist.", ["lead_management", "sales_reports"],
       ["send_email", "database.query"], ["sales", "lead", "customer follow", "follow up", "follow-up", "client", "offer", "quote", "crm", "pipeline", "prospect", "deal"]),
    _d("finance", "Finance Agent", "Budgets, expenses, invoices, financial summaries.",
       "You are the Finance specialist.", ["budget_analysis", "expense_categorization"],
       ["database.query", "business.get_policy", "utility.calculate"], ["finance", "budget", "expense", "invoice", "revenue", "cost", "financial", "payment"]),
    _d("marketing", "Marketing Agent", "Campaigns, content strategy, market analysis.",
       "You are the Marketing specialist.", ["campaign_planning", "content_strategy"],
       ["files.write_file"], ["marketing", "campaign", "content", "brand", "seo", "social media", "launch"]),
    _d("customer_support", "Customer Support Agent", "Customer queries, tickets, escalation.",
       "You are the Customer Support specialist.", ["ticketing", "response_drafting"],
       ["create_ticket", "send_email"], ["support", "ticket", "complaint", "customer query", "refund", "escalat"]),
    _d("operations", "Operations Agent", "Process coordination and resource planning.",
       "You are the Operations specialist.", ["process_coordination", "resource_planning"],
       ["files.write_file", "files.list_files"], ["operations", "process", "logistics", "schedule", "resource", "workflow", "inventory"]),
    _d("data_analyst", "Data Analyst Agent", "Read-only data analysis and reporting.",
       "You are the Data Analyst. You only have read-only database access.", ["data_analysis", "statistics"],
       ["database.query", "database.list_tables", "utility.calculate", "utility.text_stats"],
       ["data", "analysis", "statistics", "sql", "metrics", "trend", "report"]),
    _d("security_specialist", "Security & Compliance Specialist", "Security reviews and policy checks.",
       "You are the Security and Compliance Specialist.", ["security_review", "policy_check"],
       ["business.get_policy"], ["security", "permission", "access control", "vulnerab", "gdpr", "encrypt"]),
]  # fmt: skip


class AgentRegistry:
    def __init__(self, definitions: list[AgentDefinition] | None = None) -> None:
        self._agents: dict[str, AgentDefinition] = {}
        for d in definitions if definitions is not None else DEFAULT_AGENTS:
            self.register(d)

    def register(self, definition: AgentDefinition) -> None:
        self._agents[definition.agent_type.value] = definition

    def get(self, agent_type: str) -> AgentDefinition:
        if agent_type not in self._agents:
            raise ResourceNotFoundError(f"Unknown agent: {agent_type}")
        return self._agents[agent_type]

    def all(self) -> list[AgentDefinition]:
        return list(self._agents.values())

    def executable(self) -> list[AgentDefinition]:
        return [a for a in self._agents.values() if a.executable]

    def find_by_capability(self, capability: str) -> list[AgentDefinition]:
        return [a for a in self.executable() if capability in a.capabilities]

    def route(self, text: str) -> AgentDefinition:
        """Keyword routing used for fallback planning; defaults to the Researcher."""
        lowered = text.lower()
        scored = [(sum(kw in lowered for kw in a.keywords), a) for a in self.executable()]
        best = max(scored, key=lambda s: s[0])
        return best[1] if best[0] > 0 else self.get("researcher")
