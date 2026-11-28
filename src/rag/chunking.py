"""Recursive text chunking with overlap and metadata propagation."""

from __future__ import annotations

from dataclasses import dataclass, field

from src.rag.loaders import LoadedSection

_SEPARATORS = ["\n\n", "\n", ". ", " "]


@dataclass
class Chunk:
    text: str
    meta: dict = field(default_factory=dict)


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    pieces = text.split(sep)
    out: list[str] = []
    buf = ""
    for piece in pieces:
        candidate = f"{buf}{sep}{piece}" if buf else piece
        if len(candidate) <= size:
            buf = candidate
            continue
        if buf:
            out.append(buf)
        if len(piece) > size:
            out.extend(_split(piece, size, rest))
            buf = ""
        else:
            buf = piece
    if buf:
        out.append(buf)
    return out


def chunk_text(text: str, size: int = 800, overlap: int = 100) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("invalid chunk size/overlap")
    base = [p.strip() for p in _split(text.strip(), size, _SEPARATORS) if p.strip()]
    if overlap == 0 or len(base) < 2:
        return base
    out = [base[0]]
    for prev, cur in zip(base, base[1:], strict=False):
        tail = prev[-overlap:]
        out.append(f"{tail} {cur}"[: size + overlap])
    return out


def chunk_sections(
    sections: list[LoadedSection], size: int = 800, overlap: int = 100
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for sec in sections:
        for piece in chunk_text(sec.text, size, overlap):
            chunks.append(Chunk(piece, dict(sec.meta)))
    return chunks
