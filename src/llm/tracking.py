"""Wrapper that persists every LLM call (model, tier, latency, token usage) for cost/latency analytics."""

from __future__ import annotations

import time

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.core.constants import ModelTier
from src.core.logging import get_logger, workflow_id_var
from src.database.models import LLMUsage
from src.llm.base import LLMProvider, LLMResponse

log = get_logger(__name__)


class TrackingLLM(LLMProvider):
    def __init__(self, inner: LLMProvider, factory: async_sessionmaker[AsyncSession]) -> None:
        self.inner, self.factory = inner, factory

    async def _record(
        self, tier: ModelTier, ok: bool, latency: int, resp: LLMResponse | None
    ) -> None:
        try:
            async with self.factory() as s:
                s.add(
                    LLMUsage(
                        workflow_id=workflow_id_var.get(), model=resp.model if resp else "unknown",
                        tier=tier.value, latency_ms=latency, ok=ok,
                        prompt_tokens=resp.prompt_tokens if resp else None,
                        completion_tokens=resp.completion_tokens if resp else None,
                    )
                )  # fmt: skip
                await s.commit()
        except Exception as exc:  # analytics must never break the call path
            log.warning("llm_usage_record_failed", error=type(exc).__name__)

    async def complete(
        self, prompt: str, *, system: str = "", tier: ModelTier = ModelTier.PRIMARY,
        temperature: float = 0.2,
    ) -> LLMResponse:  # fmt: skip
        start = time.perf_counter()
        try:
            resp = await self.inner.complete(
                prompt, system=system, tier=tier, temperature=temperature
            )
        except Exception:
            await self._record(tier, False, int((time.perf_counter() - start) * 1000), None)
            raise
        await self._record(
            tier, True, resp.latency_ms or int((time.perf_counter() - start) * 1000), resp
        )
        return resp
