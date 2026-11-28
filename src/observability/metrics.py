"""Lightweight in-process request metrics (exposed via /api/monitoring/metrics)."""

from __future__ import annotations

from collections import defaultdict
from threading import Lock


class Metrics:
    def __init__(self) -> None:
        self._lock = Lock()
        self.requests = 0
        self.errors = 0
        self.by_status: dict[int, int] = defaultdict(int)
        self.latency_total_ms = 0.0
        self.latency_max_ms = 0.0

    def observe(self, path: str, status: int, ms: float) -> None:
        with self._lock:
            self.requests += 1
            self.by_status[status] += 1
            self.errors += status >= 500
            self.latency_total_ms += ms
            self.latency_max_ms = max(self.latency_max_ms, ms)

    def snapshot(self) -> dict:
        with self._lock:
            n = self.requests or 1
            return {"requests": self.requests, "server_errors": self.errors,
                    "by_status": dict(self.by_status),
                    "avg_latency_ms": round(self.latency_total_ms / n, 2),
                    "max_latency_ms": round(self.latency_max_ms, 2)}  # fmt: skip
