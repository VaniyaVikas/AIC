"""In-memory FAISS vector index with per-chunk access metadata."""

from __future__ import annotations

from dataclasses import dataclass, field

import faiss
import numpy as np

from src.core.constants import AccessLevel
from src.rag.embeddings import Embedder


@dataclass
class IndexedChunk:
    chunk_id: str
    document_id: str
    text: str
    owner_id: str
    department_id: str | None
    access_level: AccessLevel
    source: str
    chunk_index: int
    meta: dict = field(default_factory=dict)


class VectorIndex:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder
        self.chunks: list[IndexedChunk] = []
        self._vectors = np.zeros((0, embedder.dim), dtype="float32")
        self._faiss = faiss.IndexFlatIP(embedder.dim)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[IndexedChunk]) -> None:
        if not chunks:
            return
        vecs = self.embedder.embed([c.text for c in chunks])
        self._faiss.add(vecs)
        self._vectors = np.vstack([self._vectors, vecs])
        self.chunks.extend(chunks)

    def remove_document(self, document_id: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.document_id != document_id]
        removed = len(self.chunks) - len(keep)
        if removed:
            self.chunks = [self.chunks[i] for i in keep]
            self._vectors = (
                self._vectors[keep] if keep else np.zeros((0, self.embedder.dim), "float32")
            )
            self._faiss = faiss.IndexFlatIP(self.embedder.dim)
            if len(self._vectors):
                self._faiss.add(self._vectors)
        return removed

    def vector(self, position: int) -> np.ndarray:
        return self._vectors[position]

    def dense_search(self, query: str, positions: set[int], k: int) -> list[tuple[int, float]]:
        """FAISS search over the whole index, then keep only permitted positions."""
        if not self.chunks or not positions:
            return []
        q = self.embedder.embed([query])
        scores, ids = self._faiss.search(q, len(self.chunks))
        out = [
            (int(i), float(s))
            for i, s in zip(ids[0], scores[0], strict=True)
            if int(i) in positions
        ]
        return out[:k]
