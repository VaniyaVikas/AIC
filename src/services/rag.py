"""RAG service: ingestion (validation, dedupe, chunking, indexing), search, grounded answers."""

from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.config import Settings
from src.core.constants import AccessLevel, DocumentStatus, ModelTier
from src.core.exceptions import (
    AICException,
    ConflictError,
    PermissionDeniedError,
    ResourceNotFoundError,
    ValidationFailedError,
)
from src.core.policy import Principal, can_access_resource
from src.database.base import new_id
from src.database.models import Document, DocumentChunk, KnowledgeBase
from src.llm.base import LLMProvider
from src.rag.chunking import chunk_sections
from src.rag.citations import assemble_context, verify_citations
from src.rag.index import IndexedChunk, VectorIndex
from src.rag.loaders import detect_type, load_document
from src.rag.retrieval import Hit, Retriever, build_reranker
from src.repositories.repos import DocumentRepository
from src.services.audit import audit

NOT_FOUND_ANSWER = "I could not find relevant information in the knowledge base."
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")

ANSWER_SYSTEM = (
    "You answer strictly from the provided context. Cite sources as [n] using the numbers in "
    "the context. If the context does not contain the answer, say you do not know. Never invent "
    "facts or sources."
)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _remove_files(directory: Path, pattern: str) -> None:
    for f in directory.glob(pattern):
        f.unlink(missing_ok=True)


def safe_filename(name: str) -> str:
    base = Path(name.replace("\\", "/")).name
    cleaned = _SAFE.sub("_", base).strip("._")
    if not cleaned:
        raise ValidationFailedError("Invalid filename")
    return cleaned[:150]


class RAGService:
    def __init__(
        self, session: AsyncSession, index: VectorIndex, settings: Settings,
        llm: LLMProvider | None = None,
    ) -> None:  # fmt: skip
        self.session, self.index, self.s, self.llm = session, index, settings, llm
        self.docs = DocumentRepository(session)
        self.retriever = Retriever(
            index, llm, build_reranker(settings.reranker, settings.reranker_model)
        )

    async def ingest(
        self, principal: Principal, filename: str, data: bytes, *,
        access_level: AccessLevel = AccessLevel.PRIVATE, knowledge_base_id: str | None = None,
    ) -> Document:  # fmt: skip
        safe = safe_filename(filename)
        file_type = detect_type(safe)
        if not data:
            raise ValidationFailedError("File is empty")
        if len(data) > self.s.max_upload_mb * 1024 * 1024:
            raise ValidationFailedError(f"File exceeds {self.s.max_upload_mb} MB limit")
        if access_level is AccessLevel.DEPARTMENT and not principal.department_id:
            raise ValidationFailedError("You have no department; cannot use department access")
        if knowledge_base_id:
            kb = await self.session.get(KnowledgeBase, knowledge_base_id)
            if kb is None or not (principal.is_admin or kb.owner_id == principal.user_id):
                raise ResourceNotFoundError("Knowledge base not found")
        digest = hashlib.sha256(data).hexdigest()
        if await self.docs.by_hash(principal.user_id, digest):
            raise ConflictError("This document was already uploaded")
        doc = await self.docs.add(
            Document(
                id=new_id(), owner_id=principal.user_id, department_id=principal.department_id,
                filename=safe, file_type=file_type, access_level=access_level.value,
                content_hash=digest, knowledge_base_id=knowledge_base_id,
            )
        )  # fmt: skip
        path = Path(self.s.upload_dir) / f"{doc.id}_{safe}"
        await asyncio.to_thread(_write_bytes, path, data)
        try:
            sections = await asyncio.to_thread(load_document, path, file_type)
            chunks = chunk_sections(sections)
            if not chunks:
                raise ValidationFailedError("No text could be extracted")
            indexed = []
            for i, c in enumerate(chunks):
                row = DocumentChunk(
                    id=new_id(),
                    document_id=doc.id,
                    chunk_index=i,
                    text=c.text,
                    meta={
                        **c.meta,
                        **({"knowledge_base_id": knowledge_base_id} if knowledge_base_id else {}),
                    },
                )
                self.session.add(row)
                indexed.append(self._to_indexed(doc, row, i))
            await self.session.flush()
            self.index.add(indexed)
            doc.status, doc.chunk_count = DocumentStatus.INDEXED.value, len(indexed)
        except AICException:
            await asyncio.to_thread(_remove_files, path.parent, f"{doc.id}_*")
            raise
        await audit(self.session, "document.ingest", actor_id=principal.user_id,
                    resource_type="document", resource_id=doc.id,
                    details={"filename": safe, "chunks": doc.chunk_count})  # fmt: skip
        return doc

    @staticmethod
    def _to_indexed(doc: Document, row: DocumentChunk, i: int) -> IndexedChunk:
        return IndexedChunk(
            chunk_id=row.id or "", document_id=doc.id, text=row.text, owner_id=doc.owner_id,
            department_id=doc.department_id, access_level=AccessLevel(doc.access_level),
            source=doc.filename, chunk_index=i, meta=dict(row.meta or {}),
        )  # fmt: skip

    async def rebuild_index(self) -> int:
        """Rebuild the in-memory FAISS index from the database (run at startup)."""
        rows = await self.session.execute(
            select(Document).where(Document.status == DocumentStatus.INDEXED.value)
        )
        total = 0
        for doc in rows.scalars():
            await self.session.refresh(doc, ["chunks"])
            items = [self._to_indexed(doc, c, c.chunk_index) for c in doc.chunks]
            self.index.add(items)
            total += len(items)
        return total

    async def delete(self, principal: Principal, document_id: str) -> None:
        doc = await self.docs.get_or_404(document_id)
        if not (principal.is_admin or doc.owner_id == principal.user_id):
            raise PermissionDeniedError("Only the owner or an admin can delete this document")
        self.index.remove_document(doc.id)
        await asyncio.to_thread(_remove_files, Path(self.s.upload_dir), f"{doc.id}_*")
        await self.docs.delete(doc)
        await audit(self.session, "document.delete", actor_id=principal.user_id,
                    resource_type="document", resource_id=document_id)  # fmt: skip

    async def get_authorized(self, principal: Principal, document_id: str) -> Document:
        doc = await self.docs.get_or_404(document_id)
        if not can_access_resource(
            principal, owner_id=doc.owner_id, access_level=AccessLevel(doc.access_level),
            department_id=doc.department_id,
        ):  # fmt: skip
            # same error as missing, so existence of restricted documents is not leaked
            raise ResourceNotFoundError("Document not found")
        return doc

    async def search(
        self, principal: Principal, query: str, *, k: int = 5, filters: dict | None = None,
        transform: str = "auto",
    ) -> list[Hit]:  # fmt: skip
        return await self.retriever.search(
            query, principal, k=k, filters=filters, transform=transform
        )

    async def answer(self, principal: Principal, question: str, *, k: int = 5) -> dict:
        hits = await self.search(principal, question, k=k)
        if not hits:
            return {"answer": NOT_FOUND_ANSWER, "citations": [], "grounded": False,
                    "verification": {"ok": False, "cited": [], "invalid": []}}  # fmt: skip
        context, citations = assemble_context(hits)
        if self.llm is None:
            text = f"{hits[0].chunk.text} [1]"
        else:
            resp = await self.llm.complete(
                f"Context:\n{context}\n\nQuestion: {question}", system=ANSWER_SYSTEM,
                tier=ModelTier.PRIMARY,
            )  # fmt: skip
            text = resp.text.strip()
        check = verify_citations(text, citations)
        if not check["ok"]:  # ungrounded or invalid citations: refuse rather than hallucinate
            return {"answer": NOT_FOUND_ANSWER, "citations": [], "grounded": False,
                    "verification": check}  # fmt: skip
        return {"answer": text, "citations": [c.__dict__ for c in citations], "grounded": True,
                "verification": check}  # fmt: skip
