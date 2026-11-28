import pytest
from pydantic import BaseModel

from src.core.config import Settings
from src.core.exceptions import ConfigurationError, LLMProviderError
from src.llm.base import complete_structured, extract_json
from src.llm.factory import build_llm
from src.llm.fake import FakeLLM


class Out(BaseModel):
    a: int


def test_extract_json_variants():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! {"a": 2} hope that helps') == {"a": 2}
    with pytest.raises(LLMProviderError):
        extract_json("no json here")


async def test_structured_repair():
    llm = FakeLLM(responses=["not json", '{"a": 5}'])
    assert (await complete_structured(llm, "p", Out)).a == 5
    assert len(llm.calls) == 2


async def test_structured_fails_after_repairs():
    with pytest.raises(LLMProviderError):
        await complete_structured(FakeLLM(default='{"a": "x"}'), "p", Out)


def test_groq_requires_key():
    with pytest.raises(ConfigurationError):
        build_llm(Settings(groq_api_key="", llm_provider="groq"))
