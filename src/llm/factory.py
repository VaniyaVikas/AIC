"""Provider factory (centralised so switching provider is a config change)."""

from __future__ import annotations

from src.core.config import Settings, get_settings
from src.core.exceptions import ConfigurationError
from src.llm.base import LLMProvider


def build_llm(settings: Settings | None = None) -> LLMProvider:
    s = settings or get_settings()
    if s.llm_provider == "demo":
        from src.llm.demo import DemoLLM

        return DemoLLM()
    if s.llm_provider == "groq":
        from src.llm.groq_provider import GroqProvider

        return GroqProvider(s)
    raise ConfigurationError(f"Unsupported LLM provider: {s.llm_provider}")


class UnconfiguredLLM(LLMProvider):
    """Used when no API key is set: the app still runs; LLM-dependent calls fail clearly."""

    async def complete(self, prompt, *, system="", tier=None, temperature=0.2):  # type: ignore[no-untyped-def]
        from src.core.exceptions import LLMProviderError

        raise LLMProviderError("LLM provider is not configured (set GROQ_API_KEY)")


def build_llm_or_placeholder(settings: Settings | None = None) -> LLMProvider:
    try:
        return build_llm(settings)
    except ConfigurationError:
        return UnconfiguredLLM()
