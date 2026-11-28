"""Server-side store for API tokens. The browser cookie only carries an opaque session id."""

from __future__ import annotations

import json
import threading
import time
from typing import Protocol


class TokenStore(Protocol):
    def get(self, sid: str | None) -> dict[str, str] | None: ...
    def put(self, sid: str, tokens: dict[str, str]) -> None: ...
    def delete(self, sid: str | None) -> None: ...


class MemoryStore:
    """Single-process store (fine for one waitress process; use Redis for several processes)."""

    def __init__(self, ttl_seconds: int = 8 * 3600) -> None:
        self.ttl = ttl_seconds
        self._data: dict[str, tuple[float, dict[str, str]]] = {}
        self._lock = threading.Lock()

    def get(self, sid: str | None) -> dict[str, str] | None:
        if not sid:
            return None
        with self._lock:
            item = self._data.get(sid)
            if item is None:
                return None
            if item[0] < time.monotonic():
                del self._data[sid]
                return None
            return dict(item[1])

    def put(self, sid: str, tokens: dict[str, str]) -> None:
        with self._lock:
            now = time.monotonic()
            for k in [
                k for k, (exp, _) in self._data.items() if exp < now
            ]:  # opportunistic cleanup
                del self._data[k]
            self._data[sid] = (now + self.ttl, dict(tokens))

    def delete(self, sid: str | None) -> None:
        if sid:
            with self._lock:
                self._data.pop(sid, None)


class RedisStore:
    """Shared store so any web instance can serve any session."""

    def __init__(self, url: str, ttl_seconds: int = 8 * 3600, prefix: str = "aicweb:sess:") -> None:
        import redis

        self._r = redis.Redis.from_url(url, socket_connect_timeout=2, socket_timeout=2)
        self.ttl, self.prefix = ttl_seconds, prefix

    def get(self, sid: str | None) -> dict[str, str] | None:
        if not sid:
            return None
        raw = self._r.get(self.prefix + sid)
        return json.loads(raw) if raw else None

    def put(self, sid: str, tokens: dict[str, str]) -> None:
        self._r.set(self.prefix + sid, json.dumps(tokens), ex=self.ttl)

    def delete(self, sid: str | None) -> None:
        if sid:
            self._r.delete(self.prefix + sid)


def build_store(redis_url: str = "") -> TokenStore:
    return RedisStore(redis_url) if redis_url else MemoryStore()
