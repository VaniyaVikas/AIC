"""Embedders. HashingEmbedder is dependency-free and deterministic (default);
SentenceTransformerEmbedder gives real semantic embeddings when sentence-transformers is installed.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")


def stem(token: str) -> str:
    """Crude stemmer: drop plural 's', then truncate to 5 chars (rotation/rotated -> rotat).

    Intentionally simple and dependency-free; real semantic embeddings make this less important.
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    return token[:5] if len(token) > 5 else token


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower())]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Feature-hashing bag of unigrams+bigrams, L2-normalised. Lexical, not semantic."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
        return h % self.dim, 1.0 if (h >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, text in enumerate(texts):
            toks = tokenize(text)
            for feat in [*toks, *(f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False))]:
                idx, sign = self._bucket(feat)
                out[i, idx] += sign
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out


class SentenceTransformerEmbedder:
    """Real semantic embeddings (Hugging Face). Requires `pip install sentence-transformers`."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype="float32")


def build_embedder(name: str = "hashing") -> Embedder:
    if name == "sentence-transformers":
        return SentenceTransformerEmbedder()
    return HashingEmbedder()
