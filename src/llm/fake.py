"""Deterministic fake LLM for tests and offline demo mode."""

from __future__ import annotations

from collections.abc import Callable

from src.core.constants import ModelTier
from src.llm.base import LLMProvider, LLMResponse


class FakeLLM(LLMProvider):
    """Returns scripted answers. `handler(prompt, system)` -> text, or queue of responses."""

    def __init__(
        self, responses: list[str] | None = None,
        handler: Callable[[str, str], str] | None = None, default: str = "OK",
    ) -> None:  # fmt: skip
        self._queue = list(responses or [])
        self._handler = handler
        self._default = default
        self.calls: list[dict] = []

    async def complete(
        self, prompt: str, *, system: str = "", tier: ModelTier = ModelTier.PRIMARY,
        temperature: float = 0.2,
    ) -> LLMResponse:  # fmt: skip
        self.calls.append({"prompt": prompt, "system": system, "tier": tier})
        if self._handler:
            text = self._handler(prompt, system)
        elif self._queue:
            text = self._queue.pop(0)
        else:
            text = self._default
        return LLMResponse(text=text, model="fake", latency_ms=1)
