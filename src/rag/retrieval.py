"""Advanced retrieval: access filter -> hybrid (BM25 + dense, RRF) -> MMR -> rerank -> compress.

Also: query transformation (multi-query, HyDE, decomposition) and adaptive routing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from src.core.constants import ModelTier
from src.core.exceptions import LLMProviderError
from src.core.policy import Principal, can_access_resource
from src.llm.base import LLMProvider, complete_structured
from src.rag.embeddings import stem, tokenize
from src.rag.index import IndexedChunk, VectorIndex

_STOP_RAW = {"the", "a", "an", "is", "are", "of", "to", "and", "in", "for", "on", "what", "how", "do", "does", "i", "we", "our", "with", "that", "this", "it", "be", "can", "should", "by", "or", "as", "at"}  # fmt: skip
_STOP = {stem(w) for w in _STOP_RAW}


@dataclass
class Hit:
    chunk: IndexedChunk
    score: float
    position: int


class _Queries(BaseModel):
    queries: list[str]


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion over several ranked lists of positions."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, pos in enumerate(ranking):
            scores[pos] = scores.get(pos, 0.0) + 1.0 / (k + rank + 1)
    return scores


def mmr_select(
    candidates: list[int], relevance: dict[int, float], index: VectorIndex, k: int, lam: float = 0.7
) -> list[int]:
    """Maximal Marginal Relevance: balance relevance and diversity."""
    selected: list[int] = []
    pool = list(candidates)
    while pool and len(selected) < k:
        best, best_score = pool[0], -1e9
        for c in pool:
            redundancy = max(
                (float(np.dot(index.vector(c), index.vector(s))) for s in selected), default=0.0
            )
            score = lam * relevance.get(c, 0.0) - (1 - lam) * redundancy
            if score > best_score:
                best, best_score = c, score
        selected.append(best)
        pool.remove(best)
    return selected


def lexical_rerank_score(query: str, text: str) -> float:
    """Cheap cross-scorer: query-term coverage + bigram overlap. (Cross-encoder is a drop-in upgrade.)"""
    q = [t for t in tokenize(query) if t not in _STOP] or tokenize(query)
    d = tokenize(text)
    if not q or not d:
        return 0.0
    dset = set(d)
    coverage = sum(t in dset for t in q) / len(q)
    qb = set(zip(q, q[1:], strict=False))
    db = set(zip(d, d[1:], strict=False))
    bigram = len(qb & db) / len(qb) if qb else 0.0
    return 0.7 * coverage + 0.3 * bigram


def compress_context(query: str, text: str, max_sentences: int = 3) -> str:
    """Contextual compression: keep only the sentences most relevant to the query."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if len(sentences) <= max_sentences:
        return text
    ranked = sorted(range(len(sentences)), key=lambda i: -lexical_rerank_score(query, sentences[i]))
    keep = sorted(ranked[:max_sentences])
    return " ".join(sentences[i] for i in keep)


def classify_query(query: str) -> str:
    """Adaptive routing: 'simple' | 'complex' (multi-part)."""
    q = query.lower()
    parts = len(re.findall(r"\b(and|also|compare|versus|vs|both|then)\b|[?;]", q))
    return "complex" if parts >= 2 or len(q.split()) > 25 else "simple"


class LexicalReranker:
    """Dependency-free reranker (term coverage + bigram overlap)."""

    lexical_filter = True

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [lexical_rerank_score(query, t) for t in texts]


class CrossEncoderReranker:
    """Semantic cross-encoder reranker (Hugging Face). Needs `pip install sentence-transformers`.

    `predict` can be injected (tests / custom scorers); otherwise the model is loaded lazily.
    """

    lexical_filter = False

    def __init__(self, model_name: str, predict=None) -> None:  # type: ignore[no-untyped-def]
        if predict is None:
            from sentence_transformers import CrossEncoder

            predict = CrossEncoder(model_name).predict
        self._predict = predict

    def score(self, query: str, texts: list[str]) -> list[float]:
        import math

        raw = self._predict([(query, t) for t in texts])
        return [1 / (1 + math.exp(-float(x))) for x in raw]  # logits -> 0..1


def build_reranker(name: str, model_name: str = "") -> LexicalReranker | CrossEncoderReranker:
    return CrossEncoderReranker(model_name) if name == "cross-encoder" else LexicalReranker()


class Retriever:
    def __init__(
        self, index: VectorIndex, llm: LLMProvider | None = None,
        reranker: LexicalReranker | CrossEncoderReranker | None = None,
    ) -> None:  # fmt: skip
        self.index = index
        self.llm = llm
        self.reranker = reranker or LexicalReranker()

    def _allowed(self, principal: Principal, filters: dict | None) -> set[int]:
        allowed = set()
        for i, c in enumerate(self.index.chunks):
            if not can_access_resource(
                principal, owner_id=c.owner_id, access_level=c.access_level,
                department_id=c.department_id,
            ):  # fmt: skip
                continue
            if filters and any(
                (c.meta.get(k) if k not in ("document_id", "source") else getattr(c, k)) != v
                for k, v in filters.items()
            ):
                continue
            allowed.add(i)
        return allowed

    def hybrid(self, query: str, allowed: set[int], k: int) -> list[tuple[int, float]]:
        if not allowed:
            return []
        positions = sorted(allowed)
        corpus = [tokenize(self.index.chunks[p].text) for p in positions]
        bm25 = BM25Okapi(corpus)
        bm_scores = bm25.get_scores(tokenize(query))
        bm_rank = [positions[i] for i in np.argsort(-bm_scores) if bm_scores[i] > 0]
        dense = self.index.dense_search(query, allowed, k=max(k * 4, 20))
        dense_rank = [p for p, s in dense if s > 0]
        fused = rrf_fuse([bm_rank, dense_rank])
        return sorted(fused.items(), key=lambda kv: -kv[1])

    async def transform_queries(self, query: str, mode: str) -> list[str]:
        """multi_query | hyde | decompose. Falls back to [query] if LLM unavailable/invalid."""
        if self.llm is None or mode == "none":
            return [query]
        prompts = {
            "multi_query": f"Write 3 different rewrites of this search query:\n{query}",
            "hyde": f"Write a short hypothetical passage that would answer:\n{query}",
            "decompose": f"Split into 2-4 independent sub-questions:\n{query}",
        }
        try:
            out = await complete_structured(
                self.llm, prompts[mode] + '\nReturn {"queries": [...]}', _Queries,
                tier=ModelTier.FAST,
            )  # fmt: skip
        except LLMProviderError:
            return [query]
        extra = [q.strip() for q in out.queries if q.strip()][:4]
        return [query, *extra] if mode != "hyde" else [query, *extra[:1]]

    async def search(
        self, query: str, principal: Principal, *, k: int = 5, filters: dict | None = None,
        transform: str = "auto", use_mmr: bool = True, compress: bool = True,
    ) -> list[Hit]:  # fmt: skip
        allowed = self._allowed(principal, filters)
        if not allowed:
            return []
        if transform == "auto":
            transform = "decompose" if classify_query(query) == "complex" else "none"
        queries = await self.transform_queries(query, transform)
        rankings, fused_all = [], {}
        for q in queries:
            ranked = self.hybrid(q, allowed, k * 3)
            rankings.append([p for p, _ in ranked])
        fused_all = rrf_fuse(rankings)
        if not fused_all:
            return []
        candidates = [p for p, _ in sorted(fused_all.items(), key=lambda kv: -kv[1])][: k * 3]
        texts = [self.index.chunks[p].text for p in candidates]
        scores = self.reranker.score(query, texts)
        rerank = {
            p: 0.6 * sc + 0.4 * (fused_all[p] * 30)
            for p, sc in zip(candidates, scores, strict=True)
        }
        ordered = sorted(candidates, key=lambda p: -rerank[p])
        if self.reranker.lexical_filter:  # drop chunks with no query-term overlap at all
            ordered = [
                p for p in ordered if lexical_rerank_score(query, self.index.chunks[p].text) > 0
            ]
        chosen = mmr_select(ordered, rerank, self.index, k) if use_mmr else ordered[:k]
        hits = []
        for p in chosen:
            c = self.index.chunks[p]
            if compress:
                c = IndexedChunk(**{**c.__dict__, "text": compress_context(query, c.text)})
            hits.append(Hit(c, rerank[p], p))
        return hits
