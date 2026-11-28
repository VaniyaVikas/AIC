import pytest

from src.core.constants import AccessLevel, UserRole
from src.core.exceptions import (
    ConflictError,
    PermissionDeniedError,
    ResourceNotFoundError,
    ValidationFailedError,
)  # fmt: skip
from src.core.policy import Principal
from src.llm.fake import FakeLLM
from src.rag.chunking import chunk_text
from src.rag.citations import Citation, verify_citations
from src.rag.embeddings import HashingEmbedder
from src.rag.index import VectorIndex
from src.rag.loaders import detect_type
from src.rag.retrieval import classify_query, compress_context, rrf_fuse
from src.services.auth import AuthService
from src.services.rag import NOT_FOUND_ANSWER, RAGService, safe_filename

PW = "Str0ngPassword1"
LEAVE = b"Employees receive 24 days of annual leave per year. Unused leave expires in March."
SECRET = b"Project Falcon budget is 4.2 million dollars. Falcon launch is confidential."


async def _user(session, settings, email, dept_id=None, role=UserRole.EMPLOYEE):
    u = await AuthService(session, settings).register(
        email, PW, email, role=role, department_id=dept_id
    )
    return Principal(u.id, role, dept_id)


def _svc(session, settings, llm=None):
    return RAGService(session, VectorIndex(HashingEmbedder()), settings, llm)


def test_chunking_and_filename_and_types():
    text = ("Sentence number one is here. " * 100).strip()
    chunks = chunk_text(text, size=200, overlap=20)
    assert len(chunks) > 5 and all(len(c) <= 220 for c in chunks)
    assert safe_filename("../../etc/passwd.txt") == "passwd.txt"
    assert detect_type("a.MD") == "md" and detect_type("x.htm") == "html"
    with pytest.raises(ValidationFailedError):
        detect_type("virus.exe")
    with pytest.raises(ValueError):
        chunk_text("x", size=10, overlap=10)


def test_rrf_and_routing_and_compression():
    fused = rrf_fuse([[1, 2, 3], [3, 1]])
    assert fused[1] > fused[2] and fused[3] > fused[2]
    assert classify_query("leave policy") == "simple"
    assert (
        classify_query("compare leave policy and expense policy; also what about bonuses?")
        == "complex"
    )
    long = "Alpha beta. Gamma delta. Annual leave is 24 days. Epsilon zeta. Eta theta."
    assert "24 days" in compress_context("annual leave days", long, max_sentences=1)


def test_citation_verification():
    cits = [Citation(1, "d", "f.txt", 0, None, "x")]
    assert verify_citations("Yes [1]", cits)["ok"]
    assert not verify_citations("Yes [2]", cits)["ok"]  # fabricated reference
    assert not verify_citations("Yes, no cite", cits)["ok"]  # ungrounded


async def test_ingest_search_answer_with_citations(session, settings):
    p = await _user(session, settings, "a@example.com")
    svc = _svc(session, settings, FakeLLM(default="Employees get 24 days of leave [1]."))
    doc = await svc.ingest(p, "policy.txt", LEAVE)
    assert doc.status == "indexed" and doc.chunk_count >= 1
    hits = await svc.search(p, "annual leave days")
    assert hits and hits[0].chunk.source == "policy.txt"
    ans = await svc.answer(p, "How many days of annual leave?")
    assert ans["grounded"] and ans["citations"][0]["source"] == "policy.txt"


async def test_no_answer_when_nothing_relevant(session, settings):
    p = await _user(session, settings, "a@example.com")
    llm = FakeLLM()
    svc = _svc(session, settings, llm)
    await svc.ingest(p, "policy.txt", LEAVE)
    ans = await svc.answer(p, "quantum chromodynamics lattice")
    assert ans["answer"] == NOT_FOUND_ANSWER and not ans["grounded"] and llm.calls == []


async def test_hallucinated_citation_is_rejected(session, settings):
    p = await _user(session, settings, "a@example.com")
    svc = _svc(session, settings, FakeLLM(default="Leave is 99 days [7]."))
    await svc.ingest(p, "policy.txt", LEAVE)
    ans = await svc.answer(p, "annual leave days")
    assert not ans["grounded"] and ans["answer"] == NOT_FOUND_ANSWER


async def test_access_control_between_users_and_departments(session, settings, dept):
    from src.database.models import Department

    other = Department(name="HR")
    session.add(other)
    await session.flush()
    owner = await _user(session, settings, "o@example.com", dept.id)
    same_dept = await _user(session, settings, "s@example.com", dept.id)
    other_dept = await _user(session, settings, "x@example.com", other.id)
    admin = await _user(session, settings, "ad@example.com", None, UserRole.ADMIN)
    svc = _svc(session, settings)
    private = await svc.ingest(owner, "secret.txt", SECRET)
    await svc.ingest(
        owner,
        "dept.txt",
        b"Finance team offsite is in June at the lake.",
        access_level=AccessLevel.DEPARTMENT,
    )  # noqa: E501
    await svc.ingest(owner, "public.txt", LEAVE, access_level=AccessLevel.ORGANIZATION)

    assert await svc.search(owner, "Falcon budget")
    assert not await svc.search(same_dept, "Falcon budget")  # private -> owner only
    assert not await svc.search(other_dept, "Falcon budget")
    assert await svc.search(same_dept, "finance offsite June")  # department share
    assert not await svc.search(other_dept, "finance offsite June")  # other department blocked
    assert await svc.search(other_dept, "annual leave")  # organization-wide
    assert await svc.search(admin, "Falcon budget")
    with pytest.raises(ResourceNotFoundError):  # existence not leaked
        await svc.get_authorized(other_dept, private.id)
    with pytest.raises(PermissionDeniedError):
        await svc.delete(same_dept, private.id)


async def test_duplicate_empty_and_unsupported_uploads(session, settings):
    p = await _user(session, settings, "a@example.com")
    svc = _svc(session, settings)
    await svc.ingest(p, "a.txt", LEAVE)
    with pytest.raises(ConflictError):
        await svc.ingest(p, "b.txt", LEAVE)
    with pytest.raises(ValidationFailedError):
        await svc.ingest(p, "e.txt", b"")
    with pytest.raises(ValidationFailedError):
        await svc.ingest(p, "x.exe", b"data")
    with pytest.raises(ValidationFailedError):
        await svc.ingest(p, "dept.txt", b"hello world text", access_level=AccessLevel.DEPARTMENT)


async def test_delete_removes_from_index_and_rebuild(session, settings):
    p = await _user(session, settings, "a@example.com")
    svc = _svc(session, settings)
    doc = await svc.ingest(p, "a.txt", LEAVE)
    await svc.ingest(p, "b.txt", SECRET)
    await svc.delete(p, doc.id)
    assert not await svc.search(p, "annual leave")
    fresh = _svc(session, settings)
    assert await fresh.rebuild_index() >= 1
    assert await fresh.search(p, "Falcon budget")


async def test_loaders_csv_html_docx_pdf(session, settings, tmp_path):
    import docx
    from reportlab.pdfgen import canvas

    p = await _user(session, settings, "a@example.com")
    svc = _svc(session, settings)
    await svc.ingest(p, "t.csv", b"name,role\nAlice,Engineer\nBob,Designer\n")
    await svc.ingest(
        p,
        "t.html",
        b"<html><script>evil()</script><body><p>Quarterly revenue grew twelve percent.</p></body></html>",
    )
    d = docx.Document()
    d.add_paragraph("Onboarding checklist includes laptop setup.")
    f = tmp_path / "o.docx"
    d.save(f)
    await svc.ingest(p, "o.docx", f.read_bytes())
    pdf = tmp_path / "r.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(100, 750, "Invoice approval threshold is five hundred dollars")
    c.save()
    await svc.ingest(p, "r.pdf", pdf.read_bytes())
    for q, src in [
        ("Alice Engineer", "t.csv"),
        ("quarterly revenue", "t.html"),
        ("onboarding laptop", "o.docx"),
        ("invoice approval threshold", "r.pdf"),
    ]:
        hits = await svc.search(p, q)
        assert hits and hits[0].chunk.source == src, (q, [h.chunk.source for h in hits])
    assert not any("evil" in h.chunk.text for h in await svc.search(p, "evil"))
