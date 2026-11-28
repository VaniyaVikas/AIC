from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.deps import get_session, require
from src.api.schemas import ConversationOut, MessageIn, MessageOut
from src.core.constants import MessageRole, ModelTier, Permission
from src.core.exceptions import AICException, ResourceNotFoundError
from src.core.policy import Principal
from src.database.models import Conversation, Message
from src.services.rag import RAGService

router = APIRouter(prefix="/api/conversations", tags=["conversations"])

CHAT_SYSTEM = (
    "You are a helpful enterprise assistant. Be concise and honest; say when you do not know."
)


async def _owned(session: AsyncSession, p: Principal, cid: str) -> Conversation:
    c = await session.get(Conversation, cid)
    if c is None or c.owner_id != p.user_id:  # conversations are strictly private
        raise ResourceNotFoundError("Conversation not found")
    return c


@router.post("", response_model=ConversationOut, status_code=201)
async def create(p: Principal = Depends(require(Permission.CONVERSATIONS_WRITE)),
                 session: AsyncSession = Depends(get_session)):  # fmt: skip
    c = Conversation(owner_id=p.user_id)
    session.add(c)
    await session.flush()
    return c


@router.get("", response_model=list[ConversationOut])
async def list_conversations(p: Principal = Depends(require(Permission.CONVERSATIONS_READ)),
                             session: AsyncSession = Depends(get_session)):  # fmt: skip
    q = (
        select(Conversation)
        .where(Conversation.owner_id == p.user_id)
        .order_by(Conversation.created_at.desc())
    )
    return list((await session.execute(q)).scalars())


@router.get("/{cid}/messages", response_model=list[MessageOut])
async def messages(cid: str, p: Principal = Depends(require(Permission.CONVERSATIONS_READ)),
                   session: AsyncSession = Depends(get_session)):  # fmt: skip
    c = await _owned(session, p, cid)
    return list(
        (
            await session.execute(
                select(Message).where(Message.conversation_id == c.id).order_by(Message.created_at)
            )
        ).scalars()
    )


@router.post("/{cid}/messages", response_model=MessageOut)
async def post_message(cid: str, body: MessageIn, request: Request,
                       p: Principal = Depends(require(Permission.CONVERSATIONS_WRITE)),
                       session: AsyncSession = Depends(get_session)):  # fmt: skip
    c = await _owned(session, p, cid)
    session.add(Message(conversation_id=c.id, role=MessageRole.USER.value, content=body.content))
    if c.title == "New conversation":
        c.title = body.content[:60]
    meta: dict = {}
    if body.mode == "workflow":
        wf = await request.app.state.workflows.start(p, body.content)
        reply, meta = (
            f"Workflow started (id {wf.id}). Track it on the Workflows page.",
            {"workflow_id": wf.id},
        )
    else:
        a = request.app.state
        rag = RAGService(session, a.rag_index, a.settings, a.llm)
        try:
            ans = await rag.answer(p, body.content)
            if ans["grounded"]:
                reply, meta = ans["answer"], {"citations": ans["citations"], "grounded": True}
            else:
                history = list(
                    (
                        await session.execute(
                            select(Message)
                            .where(Message.conversation_id == c.id)
                            .order_by(Message.created_at.desc())
                            .limit(8)
                        )
                    ).scalars()
                )[::-1]
                convo = "\n".join(f"{m.role}: {m.content}" for m in history)
                resp = await a.llm.complete(convo, system=CHAT_SYSTEM, tier=ModelTier.FAST)
                reply, meta = resp.text, {"grounded": False}
        except AICException as exc:
            reply, meta = f"Sorry, I could not answer right now: {exc.message}", {"error": exc.code}
    msg = Message(conversation_id=c.id, role=MessageRole.ASSISTANT.value, content=reply, meta=meta)
    session.add(msg)
    await session.flush()
    return msg
