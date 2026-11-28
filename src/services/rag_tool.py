"""Registers the `search_knowledge` tool (RAG exposed to agents, permission-aware)."""

from __future__ import annotations

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.config import Settings
from src.core.constants import Permission
from src.core.policy import Principal
from src.llm.base import LLMProvider
from src.rag.index import VectorIndex
from src.services.rag import RAGService
from src.tools.base import ToolRegistry, ToolSpec


class SearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=300)


def register_rag_tool(
    registry: ToolRegistry, factory: async_sessionmaker[AsyncSession], index: VectorIndex,
    settings: Settings, llm: LLMProvider | None,
) -> None:  # fmt: skip
    async def handler(args: BaseModel, principal: Principal) -> str:
        async with factory() as s:
            svc = RAGService(s, index, settings, llm)
            hits = await svc.search(principal, args.query, k=4)  # type: ignore[attr-defined]
        if not hits:
            return "No relevant documents found."
        return "\n".join(f"[{i}] ({h.chunk.source}) {h.chunk.text}" for i, h in enumerate(hits, 1))

    registry.register(ToolSpec("search_knowledge", "Search the enterprise knowledge base (you only see documents you may access)",
                               SearchArgs, handler, permission=Permission.DOCUMENTS_READ))  # fmt: skip
