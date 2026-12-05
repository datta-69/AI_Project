"""Sliding-window rate limiter abstraction with in-memory and Redis backends."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Any, Protocol

LOGGER = logging.getLogger(__name__)

_REDIS_SLIDING_WINDOW_SCRIPT = """
local key = KEYS[1]
local cutoff = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local member = ARGV[3]
local now = tonumber(ARGV[4])
local ttl = tonumber(ARGV[5])

redis.call("ZREMRANGEBYSCORE", key, "-inf", cutoff)
if redis.call("ZCARD", key) >= limit then
    return 0
end
redis.call("ZADD", key, now, member)
redis.call("EXPIRE", key, ttl)
return 1
"""


class RateLimiter(Protocol):
    """Interface for per-application sliding-window request limiters."""

    def allow(
        self,
        application_id: str,
        limit: int,
        now: float | None = None,
    ) -> bool: ...


class InMemorySlidingWindowLimiter:
    """Per-process request limiter; use Redis or an edge limiter across workers."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self._window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(
        self,
        application_id: str,
        limit: int,
        now: float | None = None,
    ) -> bool:
        current = time.monotonic() if now is None else float(now)
        cutoff = current - self._window_seconds
        with self._lock:
            requests_for_app = self._requests[application_id]
            while requests_for_app and requests_for_app[0] <= cutoff:
                requests_for_app.popleft()
            if len(requests_for_app) >= limit:
                return False
            requests_for_app.append(current)
            return True


class RedisSlidingWindowLimiter:
    """Redis-backed sliding-window limiter with graceful in-memory fallback."""

    def __init__(
        self,
        redis_url: str,
        *,
        window_seconds: float = 60.0,
        key_prefix: str = "promptshield:ratelimit:",
        client: Any | None = None,
        fallback: RateLimiter | None = None,
    ) -> None:
        self.redis_url = redis_url
        self._window_seconds = window_seconds
        self._key_prefix = key_prefix
        self._fallback = fallback or InMemorySlidingWindowLimiter(window_seconds)
        self._client = client
        self._warned = False

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("redis package is not installed") from exc
        self._client = redis.Redis.from_url(
            self.redis_url,
            socket_connect_timeout=1.0,
            socket_timeout=1.0,
        )
        return self._client

    def allow(
        self,
        application_id: str,
        limit: int,
        now: float | None = None,
    ) -> bool:
        current = time.time() if now is None else float(now)
        cutoff = current - self._window_seconds
        redis_key = f"{self._key_prefix}{application_id}"
        try:
            client = self._get_client()
            member = f"{current}:{uuid.uuid4().hex}"
            return bool(
                client.eval(
                    _REDIS_SLIDING_WINDOW_SCRIPT,
                    1,
                    redis_key,
                    cutoff,
                    limit,
                    member,
                    current,
                    int(self._window_seconds) + 5,
                )
            )
        except Exception as exc:
            if not self._warned:
                LOGGER.warning(
                    "Redis rate limiter unavailable (%s); falling back to in-memory limiter.",
                    type(exc).__name__,
                )
                self._warned = True
            return self._fallback.allow(application_id, limit, now=now)


def build_rate_limiter(redis_url: str | None) -> RateLimiter:
    """Build a Redis-backed limiter when configured, else an in-memory limiter."""
    if redis_url and redis_url.strip():
        return RedisSlidingWindowLimiter(redis_url.strip())
    return InMemorySlidingWindowLimiter()


SlidingWindowLimiter = InMemorySlidingWindowLimiter
