"""
Urban Pulse v2 — In-Memory Rate Limiter
=========================================
Brute-force protection for login attempts.
Tracks per-IP and per-username attempt counts with sliding window.
"""

from __future__ import annotations
import time
import threading
from collections import defaultdict
from typing import Dict, Tuple

# Maximum login attempts before lockout
MAX_ATTEMPTS   = 5
WINDOW_SECONDS = 900   # 15 minutes sliding window


class RateLimiter:
    """
    Thread-safe in-memory rate limiter.
    Tracks (ip_address, username) pairs.
    In production, replace backing store with Redis for multi-instance.
    """

    def __init__(
        self,
        max_attempts:   int = MAX_ATTEMPTS,
        window_seconds: int = WINDOW_SECONDS,
    ):
        self.max_attempts   = max_attempts
        self.window_seconds = window_seconds
        self._lock          = threading.Lock()
        # key → list of attempt timestamps
        self._attempts: Dict[str, list] = defaultdict(list)

    # ─────────────────────────────────────────────────────────────
    def _key(self, ip: str, username: str) -> str:
        return f"{ip}::{username.lower()}"

    def _prune(self, key: str):
        """Remove timestamps outside the sliding window."""
        cutoff = time.monotonic() - self.window_seconds
        self._attempts[key] = [
            t for t in self._attempts[key] if t > cutoff
        ]

    # ─────────────────────────────────────────────────────────────
    def is_blocked(self, ip: str, username: str) -> Tuple[bool, int]:
        """
        Check whether an IP/username pair is currently rate-limited.
        Returns (is_blocked, seconds_remaining).
        """
        key = self._key(ip, username)
        with self._lock:
            self._prune(key)
            attempts = self._attempts[key]
            if len(attempts) >= self.max_attempts:
                oldest = attempts[0]
                remaining = int(self.window_seconds - (time.monotonic() - oldest))
                return True, max(0, remaining)
        return False, 0

    def record_attempt(self, ip: str, username: str):
        """Record a failed login attempt."""
        key = self._key(ip, username)
        with self._lock:
            self._prune(key)
            self._attempts[key].append(time.monotonic())

    def clear(self, ip: str, username: str):
        """Clear attempts on successful login."""
        key = self._key(ip, username)
        with self._lock:
            self._attempts.pop(key, None)

    def get_attempt_count(self, ip: str, username: str) -> int:
        key = self._key(ip, username)
        with self._lock:
            self._prune(key)
            return len(self._attempts[key])
