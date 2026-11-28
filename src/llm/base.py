"""LLM provider abstraction + structured-output helper."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.core.constants import ModelTier
from src.core.exceptions import LLMProviderError

M = TypeVar("M", bound=BaseModel)


@dataclass
class LLMResponse:
    text: str
    model: str
    latency_ms: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    extra: dict = field(default_factory=dict)


class LLMProvider(ABC):
    """Provider-agnostic interface so Groq can be swapped later."""

    @abstractmethod
    async def complete(
        self, prompt: str, *, system: str = "", tier: ModelTier = ModelTier.PRIMARY,
        temperature: float = 0.2,
    ) -> LLMResponse:  # fmt: skip
        ...


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str) -> object:
    """Parse JSON from raw model text (handles code fences and surrounding prose)."""
    text = text.strip()
    if m := _FENCE.search(text):
        text = m.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise LLMProviderError("Model did not return JSON")
    start = min(starts)
    end = max(text.rfind("}"), text.rfind("]"))
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise LLMProviderError("Model returned malformed JSON") from exc


async def complete_structured(
    llm: LLMProvider, prompt: str, schema: type[M], *, system: str = "",
    tier: ModelTier = ModelTier.PRIMARY, max_repairs: int = 1,
) -> M:  # fmt: skip
    """Ask for JSON matching `schema`; validate; on failure ask the model to repair once."""
    instruction = (
        f"{prompt}\n\nRespond with ONLY valid JSON matching this JSON schema:\n"
        f"{json.dumps(schema.model_json_schema())}"
    )
    last_err = ""
    for attempt in range(max_repairs + 1):
        p = instruction if attempt == 0 else (
            f"{instruction}\n\nYour previous answer was invalid ({last_err}). "
            "Return corrected JSON only."
        )  # fmt: skip
        resp = await llm.complete(p, system=system, tier=tier, temperature=0.0)
        try:
            return schema.model_validate(extract_json(resp.text))
        except (LLMProviderError, ValidationError) as exc:
            last_err = str(exc)[:300]
    raise LLMProviderError(f"Could not obtain valid structured output: {last_err}")
