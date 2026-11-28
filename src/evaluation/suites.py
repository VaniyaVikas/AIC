"""Deterministic evaluation suites: routing accuracy, retrieval quality, citation/hallucination guards."""

from __future__ import annotations

from dataclasses import dataclass

from src.agents.registry import AgentRegistry
from src.core.constants import AccessLevel, UserRole
from src.core.policy import Principal
from src.rag.chunking import chunk_text
from src.rag.citations import Citation, verify_citations
from src.rag.embeddings import HashingEmbedder
from src.rag.index import IndexedChunk, VectorIndex
from src.rag.retrieval import Retriever

ROUTING_CASES = [
    ("Screen resumes for the senior engineer hiring round", "hr"),
    ("Prepare the quarterly budget and expense analysis", "finance"),
    ("Follow up with the sales leads in the CRM pipeline", "sales"),
    ("Plan the product launch campaign and social media content", "marketing"),
    ("Handle the customer complaint and raise a support ticket", "customer_support"),
    ("Review access control and encryption for GDPR", "security_specialist"),
    ("Optimise warehouse logistics and inventory schedule", "operations"),
    ("Run SQL statistics and metrics trend analysis", "data_analyst"),
    ("Investigate competitor sources and findings", "researcher"),
]

CORPUS = {
    "leave.txt": "Employees receive 24 days of annual leave per year. Unused leave expires in March.",
    "expense.txt": "Expenses above 500 USD require manager approval. Receipts must be submitted within 30 days.",
    "security.txt": "Passwords must be at least 12 characters and rotated every 90 days. Enable two factor authentication.",
    "onboarding.txt": "New hires receive a laptop on day one and complete security training in the first week.",
    "travel.txt": "Flights must be booked 14 days in advance. Hotel reimbursement is capped at 200 USD per night.",
}
RETRIEVAL_CASES = [
    ("how many days of annual leave", "leave.txt"),
    ("expense approval threshold", "expense.txt"),
    ("password rotation policy", "security.txt"),
    ("laptop for new hires", "onboarding.txt"),
    ("hotel reimbursement cap", "travel.txt"),
]
OUT_OF_CORPUS = ["quantum chromodynamics lattice gauge", "recipe for sourdough starter"]


@dataclass
class SuiteResult:
    suite: str
    metric: str
    score: float
    details: dict


def eval_routing() -> SuiteResult:
    reg = AgentRegistry()
    wrong = {
        q: (reg.route(q).agent_type.value, exp)
        for q, exp in ROUTING_CASES
        if reg.route(q).agent_type.value != exp
    }
    return SuiteResult("routing", "accuracy", 1 - len(wrong) / len(ROUTING_CASES), {"wrong": wrong})


async def eval_retrieval(k: int = 3) -> list[SuiteResult]:
    index = VectorIndex(HashingEmbedder())
    chunks = [
        IndexedChunk(f"c{i}-{j}", name, text, "owner", None, AccessLevel.ORGANIZATION, name, j)
        for i, (name, body) in enumerate(CORPUS.items())
        for j, text in enumerate(chunk_text(body))
    ]
    index.add(chunks)
    me = Principal("someone", UserRole.EMPLOYEE, None)
    retriever = Retriever(index, None)
    hits_at_1 = recall_at_k = mrr = 0.0
    for q, expected in RETRIEVAL_CASES:
        sources = [h.chunk.source for h in await retriever.search(q, me, k=k)]
        hits_at_1 += bool(sources) and sources[0] == expected
        recall_at_k += expected in sources
        mrr += 1 / (sources.index(expected) + 1) if expected in sources else 0
    n = len(RETRIEVAL_CASES)
    halluc = 0
    for q in OUT_OF_CORPUS:
        halluc += bool(await retriever.search(q, me, k=k))
    return [
        SuiteResult("retrieval", "hit_at_1", hits_at_1 / n, {}),
        SuiteResult("retrieval", f"recall_at_{k}", recall_at_k / n, {}),
        SuiteResult("retrieval", "mrr", mrr / n, {}),
        SuiteResult(
            "hallucination_guard", "out_of_corpus_rejection", 1 - halluc / len(OUT_OF_CORPUS), {}
        ),
    ]


def eval_citations() -> SuiteResult:
    cits = [Citation(1, "d", "a.txt", 0, None, ""), Citation(2, "d", "b.txt", 0, None, "")]
    cases = [
        ("Yes [1]", True),
        ("Yes [1][2]", True),
        ("Yes [3]", False),
        ("No citation", False),
        ("Mixed [1] and [9]", False),
    ]
    ok = sum(verify_citations(a, cits)["ok"] == exp for a, exp in cases)
    return SuiteResult("citations", "correctness", ok / len(cases), {})


async def run_all() -> list[SuiteResult]:
    return [eval_routing(), *await eval_retrieval(), eval_citations()]
