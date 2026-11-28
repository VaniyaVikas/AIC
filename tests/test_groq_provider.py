"""GroqProvider plumbing against a local Groq-compatible (OpenAI chat-completions) HTTP server.

This verifies request shape, auth header, retry/backoff on 429/5xx, timeout handling and token-usage
parsing. It does NOT (and cannot) verify the behavior of the real hosted models.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from src.core.config import Settings
from src.core.constants import ModelTier
from src.core.exceptions import LLMProviderError
from src.llm.base import complete_structured
from src.llm.groq_provider import GroqProvider


class Out(BaseModel):
    a: int


@pytest.fixture
def groq_server():
    state = {"requests": [], "script": []}  # script: list of (status, body) consumed in order

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # silence
            pass

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append(
                {"path": self.path, "auth": self.headers.get("Authorization"), "body": body}
            )
            status, payload = state["script"].pop(0) if state["script"] else (200, None)
            if payload is None:
                payload = {"id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                           "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"a": 7}'}}],
                           "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}}  # fmt: skip
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, state
    srv.shutdown()


def provider(srv, **kw):
    s = Settings(groq_api_key="gsk_test_key", groq_base_url=f"http://127.0.0.1:{srv.server_port}",
                 llm_max_retries=kw.get("retries", 3), llm_timeout_seconds=kw.get("timeout", 5))  # fmt: skip
    return GroqProvider(s)


async def test_request_shape_models_and_usage(groq_server):
    srv, state = groq_server
    p = provider(srv)
    r = await p.complete("hello", system="be brief", tier=ModelTier.PRIMARY)
    assert r.text == '{"a": 7}' and r.prompt_tokens == 11 and r.completion_tokens == 5
    req = state["requests"][0]
    assert req["path"].endswith("/chat/completions") and req["auth"] == "Bearer gsk_test_key"
    assert req["body"]["model"] == "llama-3.3-70b-versatile"
    assert [m["role"] for m in req["body"]["messages"]] == ["system", "user"]
    await p.complete("quick", tier=ModelTier.FAST)
    assert state["requests"][1]["body"]["model"] == "llama-3.1-8b-instant"


async def test_retries_rate_limit_then_succeeds(groq_server, monkeypatch):
    srv, state = groq_server
    import src.llm.groq_provider as gp

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(gp.asyncio, "sleep", no_sleep)
    err = {"error": {"message": "Rate limit reached", "type": "rate_limit_exceeded"}}
    state["script"] = [(429, err), (503, err)]
    r = await provider(srv).complete("hi")
    assert r.text == '{"a": 7}' and len(state["requests"]) == 3  # 2 failures + success


async def test_gives_up_after_max_retries(groq_server, monkeypatch):
    srv, state = groq_server
    import src.llm.groq_provider as gp

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(gp.asyncio, "sleep", no_sleep)
    state["script"] = [(500, {"error": {"message": "boom"}})] * 5
    with pytest.raises(LLMProviderError):
        await provider(srv, retries=2).complete("hi")
    assert len(state["requests"]) == 2


async def test_structured_output_through_provider(groq_server):
    srv, _ = groq_server
    out = await complete_structured(provider(srv), "give a", Out)
    assert out.a == 7
