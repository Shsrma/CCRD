"""In-process sliding-window rate limiter.

State is held per process: several workers each keep their own counters, so a multi-worker
deployment needs a shared store (for example Redis) or a limit at the reverse proxy.
"""

import math
import threading
import time
from collections import deque

from app.core.errors import ApiError

_MAX_TRACKED_KEYS = 10_000


class SlidingWindowLimiter:
    def __init__(self) -> None:
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window_seconds: int) -> None:
        """Raise 429 when ``key`` already has ``limit`` events inside the window."""
        now = time.monotonic()
        with self._lock:
            events = self._events.get(key)
            if events is None:
                return
            while events and events[0] <= now - window_seconds:
                events.popleft()
            if not events:
                del self._events[key]
                return
            if len(events) < limit:
                return
            retry_after = max(1, math.ceil(events[0] + window_seconds - now))
        raise ApiError(
            429,
            "Too many attempts. Please try again later.",
            "rate_limited",
            headers={"Retry-After": str(retry_after)},
        )

    def record(self, key: str) -> None:
        with self._lock:
            if key not in self._events and len(self._events) >= _MAX_TRACKED_KEYS:
                # Bound memory by dropping the key that was first seen longest ago.
                self._events.pop(next(iter(self._events)))
            self._events.setdefault(key, deque()).append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._events.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


login_limiter = SlidingWindowLimiter()
signup_limiter = SlidingWindowLimiter()
