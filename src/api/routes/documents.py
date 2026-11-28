from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_session, require
from src.api.schemas import DocumentOut, KnowledgeBaseIn, KnowledgeBaseOut, PageOut, SearchIn
from src.core.constants import AccessLevel, Permission
from src.core.exceptions import ConflictError, ResourceNotFoundError, ValidationFailedError
from src.core.policy import Principal
from src.database.models import Document, KnowledgeBase
from src.repositories.repos import DocumentRepository
from src.services.rag import RAGService

router = APIRouter(prefix="/api", tags=["knowledge"])


def _svc(request: Request, session: AsyncSession) -> RAGService:
    a = request.app.state
    return RAGService(session, a.rag_index, a.settings, a.llm)


@router.post("/documents", response_model=DocumentOut, status_code=201)
async def upload(request: Request, file: UploadFile = File(...), access_level: str = Form("private"), knowledge_base_id: str | None = Form(None),
                 p: Principal = Depends(require(Permission.DOCUMENTS_WRITE)),
                 session: AsyncSession = Depends(get_session)):  # fmt: skip
    try:
        level = AccessLevel(access_level)
    except ValueError as exc:
        raise ValidationFailedError("Invalid access_level") from exc
    limit = request.app.state.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)  # bounded read: never buffer an unbounded upload
    return await _svc(request, session).ingest(
        p,
        file.filename or "upload",
        data,
        access_level=level,
        knowledge_base_id=knowledge_base_id or None,
    )


@router.get("/documents", response_model=PageOut)
async def list_documents(page: int = Query(1, ge=1), size: int = Query(20, ge=1, le=100),
                         p: Principal = Depends(require(Permission.DOCUMENTS_READ)),
                         session: AsyncSession = Depends(get_session)):  # fmt: skip
    filters = []
    if not p.is_admin:
        cond = [
            Document.owner_id == p.user_id,
            Document.access_level == AccessLevel.ORGANIZATION.value,
        ]
        if p.department_id:
            cond.append(
                (Document.access_level == AccessLevel.DEPARTMENT.value)
                & (Document.department_id == p.department_id)
            )
        filters.append(or_(*cond))
    res = await DocumentRepository(session).paginate(
        *filters, page=page, size=size, order_by=Document.created_at.desc()
    )
    return PageOut(
        items=[DocumentOut.model_validate(d) for d in res.items],
        total=res.total,
        page=res.page,
        size=res.size,
    )


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: str, request: Request,
                          p: Principal = Depends(require(Permission.DOCUMENTS_DELETE)),
                          session: AsyncSession = Depends(get_session)):  # fmt: skip
    await _svc(request, session).delete(p, document_id)


@router.post("/knowledge/search")
async def search(body: SearchIn, request: Request, p: Principal = Depends(require(Permission.DOCUMENTS_READ)),
                 session: AsyncSession = Depends(get_session)):  # fmt: skip
    filters = {"knowledge_base_id": body.knowledge_base_id} if body.knowledge_base_id else None
    hits = await _svc(request, session).search(p, body.query, k=body.k, filters=filters)
    return [{"source": h.chunk.source, "document_id": h.chunk.document_id, "chunk_index": h.chunk.chunk_index,
             "score": round(h.score, 4), "text": h.chunk.text, "page": h.chunk.meta.get("page")} for h in hits]  # fmt: skip


@router.post("/knowledge/ask")
async def ask(body: SearchIn, request: Request, p: Principal = Depends(require(Permission.DOCUMENTS_READ)),
              session: AsyncSession = Depends(get_session)):  # fmt: skip
    return await _svc(request, session).answer(p, body.query, k=body.k)


@router.post("/knowledge-bases", response_model=KnowledgeBaseOut, status_code=201)
async def create_kb(body: KnowledgeBaseIn, p: Principal = Depends(require(Permission.DOCUMENTS_WRITE)),
                    session: AsyncSession = Depends(get_session)):  # fmt: skip
    exists = (await session.execute(select(KnowledgeBase).where(
        KnowledgeBase.owner_id == p.user_id, KnowledgeBase.name == body.name))).scalar_one_or_none()  # fmt: skip
    if exists:
        raise ConflictError("You already have a knowledge base with that name")
    kb = KnowledgeBase(owner_id=p.user_id, name=body.name, description=body.description)
    session.add(kb)
    await session.flush()
    return kb


@router.get("/knowledge-bases", response_model=list[KnowledgeBaseOut])
async def list_kbs(p: Principal = Depends(require(Permission.DOCUMENTS_READ)),
                   session: AsyncSession = Depends(get_session)):  # fmt: skip
    q = select(KnowledgeBase).order_by(KnowledgeBase.name)
    if not p.is_admin:
        q = q.where(KnowledgeBase.owner_id == p.user_id)
    return list((await session.execute(q)).scalars())


@router.delete("/knowledge-bases/{kb_id}", status_code=204)
async def delete_kb(kb_id: str, p: Principal = Depends(require(Permission.DOCUMENTS_DELETE)),
                    session: AsyncSession = Depends(get_session)):  # fmt: skip
    kb = await session.get(KnowledgeBase, kb_id)
    if kb is None or not (p.is_admin or kb.owner_id == p.user_id):
        raise ResourceNotFoundError("Knowledge base not found")
    count = (await session.execute(select(func.count()).select_from(Document).where(
        Document.knowledge_base_id == kb_id))).scalar_one()  # fmt: skip
    if count:
        raise ConflictError("Delete or move the documents in this knowledge base first")
    await session.delete(kb)
