"""Groq provider (primary LLM) built on langchain-groq with retries and timeouts."""

from __future__ import annotations

import asyncio
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from src.core.config import Settings
from src.core.constants import ModelTier
from src.core.exceptions import ConfigurationError, LLMProviderError
from src.core.logging import get_logger
from src.llm.base import LLMProvider, LLMResponse

log = get_logger(__name__)


class GroqProvider(LLMProvider):
    def __init__(self, settings: Settings) -> None:
        if not settings.groq_api_key:
            raise ConfigurationError("GROQ_API_KEY is not configured")
        self._s = settings
        self._models = {
            ModelTier.PRIMARY: settings.groq_primary_model,
            ModelTier.FAST: settings.groq_fast_model,
        }

    def _client(self, tier: ModelTier, temperature: float) -> ChatGroq:
        return ChatGroq(
            model=self._models[tier],
            api_key=self._s.groq_api_key,  # type: ignore[arg-type]
            temperature=temperature,
            timeout=self._s.llm_timeout_seconds,
            max_retries=0,  # retries handled below so we can log and back off
            **({"groq_api_base": self._s.groq_base_url} if self._s.groq_base_url else {}),
        )

    async def complete(
        self, prompt: str, *, system: str = "", tier: ModelTier = ModelTier.PRIMARY,
        temperature: float = 0.2,
    ) -> LLMResponse:  # fmt: skip
        messages = ([SystemMessage(content=system)] if system else []) + [
            HumanMessage(content=prompt)
        ]
        client = self._client(tier, temperature)
        last: Exception | None = None
        for attempt in range(1, self._s.llm_max_retries + 1):
            start = time.perf_counter()
            try:
                msg = await asyncio.wait_for(
                    client.ainvoke(messages), timeout=self._s.llm_timeout_seconds + 5
                )
                usage = getattr(msg, "usage_metadata", None) or {}
                latency = int((time.perf_counter() - start) * 1000)
                log.info("llm_call", model=self._models[tier], latency_ms=latency, attempt=attempt)
                return LLMResponse(
                    text=str(msg.content),
                    model=self._models[tier],
                    latency_ms=latency,
                    prompt_tokens=usage.get("input_tokens"),
                    completion_tokens=usage.get("output_tokens"),
                )
            except Exception as exc:  # provider errors: rate limit, timeout, network
                last = exc
                log.warning("llm_call_failed", attempt=attempt, error=type(exc).__name__)
                if attempt < self._s.llm_max_retries:
                    await asyncio.sleep(min(2**attempt, 10))
        raise LLMProviderError("LLM provider failed after retries") from last
