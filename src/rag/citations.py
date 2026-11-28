"""Context assembly with numbered citations + citation verification."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.rag.retrieval import Hit

_CITE = re.compile(r"\[(\d+)\]")


@dataclass
class Citation:
    number: int
    document_id: str
    source: str
    chunk_index: int
    page: int | None
    snippet: str


def assemble_context(hits: list[Hit]) -> tuple[str, list[Citation]]:
    citations, blocks = [], []
    for n, h in enumerate(hits, start=1):
        c = h.chunk
        citations.append(
            Citation(n, c.document_id, c.source, c.chunk_index, c.meta.get("page"), c.text[:200])
        )
        blocks.append(f"[{n}] (source: {c.source})\n{c.text}")
    return "\n\n".join(blocks), citations


def verify_citations(answer: str, citations: list[Citation]) -> dict:
    """Deterministic hallucination guard: every [n] in the answer must exist in the context."""
    cited = {int(n) for n in _CITE.findall(answer)}
    valid = {c.number for c in citations}
    return {
        "cited": sorted(cited),
        "invalid": sorted(cited - valid),
        "has_citation": bool(cited & valid),
        "ok": not (cited - valid) and bool(cited & valid),
    }
