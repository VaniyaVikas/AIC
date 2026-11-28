import pytest

from src.core.constants import MemoryScope, UserRole
from src.core.exceptions import PermissionDeniedError, ValidationFailedError
from src.core.policy import Principal
from src.evaluation.suites import eval_citations, eval_retrieval, eval_routing
from src.services.auth import AuthService
from src.services.memory import MemoryService

PW = "Str0ngPassword1"


async def test_routing_accuracy_threshold():
    r = eval_routing()
    assert r.score >= 0.85, r.details


async def test_retrieval_quality_thresholds():
    res = {r.metric: r.score for r in await eval_retrieval()}
    assert res["hit_at_1"] >= 0.8 and res["recall_at_3"] >= 0.9 and res["mrr"] >= 0.85, res
    assert res["out_of_corpus_rejection"] == 1.0


def test_citation_eval_perfect():
    assert eval_citations().score == 1.0


async def _p(session, settings, email):
    u = await AuthService(session, settings).register(email, PW, email)
    return Principal(u.id, UserRole.EMPLOYEE, None)


async def test_memory_ownership_ttl_and_erasure(session, settings):
    a, b = (
        await _p(session, settings, "a@example.com"),
        await _p(session, settings, "b@example.com"),
    )
    svc = MemoryService(session)
    item = await svc.put(a, MemoryScope.USER, "tone", "formal")
    await svc.put(a, MemoryScope.USER, "tone", "casual")  # upsert, not duplicate
    assert [m.value for m in await svc.list(a, MemoryScope.USER)] == ["casual"]
    assert await svc.list(b, MemoryScope.USER) == []  # isolation
    with pytest.raises(PermissionDeniedError):
        await svc.delete(b, item.id)
    await svc.put(a, MemoryScope.AGENT, "old", "x", ttl_days=-1)  # already expired
    assert await svc.list(a, MemoryScope.AGENT) == []
    assert await svc.purge_expired() == 1
    with pytest.raises(ValidationFailedError):
        await svc.put(a, MemoryScope.USER, "k", "v" * 3000)
    assert await svc.forget_user(a.user_id) == 1
    assert await svc.list(a, MemoryScope.USER) == []
