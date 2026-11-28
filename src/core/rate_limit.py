"""Rate limiters: in-memory sliding window and a Redis-backed one (shared across instances)."""

from __future__ import annotations

import time
import uuid
from collections import defaultdict, deque

from src.core.exceptions import RateLimitExceededError
from src.core.logging import get_logger

log = get_logger(__name__)


class RateLimiter:
    def __init__(self, max_calls: int, window_seconds: float = 60.0) -> None:
        self.max_calls = max_calls
        self.window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        q = self._hits[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.max_calls:
            raise RateLimitExceededError("Too many requests, slow down")
        q.append(now)

    async def acheck(self, key: str) -> None:
        self.check(key)

    def reset(self) -> None:
        self._hits.clear()


class RedisRateLimiter:
    """Sliding window on a Redis sorted set. Falls back to in-memory if Redis is unreachable."""

    def __init__(
        self, url: str, max_calls: int, window_seconds: float = 60.0, prefix: str = "rl"
    ) -> None:
        import redis.asyncio as aioredis

        self._r = aioredis.from_url(url, socket_connect_timeout=1, socket_timeout=1)
        self.max_calls, self.window, self.prefix = max_calls, window_seconds, prefix
        self._fallback = RateLimiter(max_calls, window_seconds)

    async def acheck(self, key: str) -> None:
        k = f"{self.prefix}:{key}"
        now = time.time()
        try:
            pipe = self._r.pipeline()
            pipe.zremrangebyscore(k, 0, now - self.window)
            pipe.zcard(k)
            _, count = await pipe.execute()
            if count >= self.max_calls:
                raise RateLimitExceededError("Too many requests, slow down")
            pipe = self._r.pipeline()
            pipe.zadd(k, {f"{now}:{uuid.uuid4().hex[:8]}": now})
            pipe.expire(k, int(self.window) + 1)
            await pipe.execute()
        except RateLimitExceededError:
            raise
        except (
            Exception
        ) as exc:  # Redis down: degrade to per-process limiting, never open the door fully
            log.warning("redis_rate_limit_unavailable", error=type(exc).__name__)
            self._fallback.check(key)

    async def aclose(self) -> None:
        await self._r.aclose()


def build_limiter(redis_url: str, max_calls: int, prefix: str) -> RateLimiter | RedisRateLimiter:
    if redis_url:
        return RedisRateLimiter(redis_url, max_calls, prefix=prefix)
    return RateLimiter(max_calls)
