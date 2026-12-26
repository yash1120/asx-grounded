"""In-process request limits for the public demo.

State lives in this process, which is enough for a single Fly machine. It resets
when the machine restarts (including Fly's auto-stop), so the daily budget bounds
spend per process lifetime; set a spend limit on the Anthropic account as well.
"""

from __future__ import annotations

import ipaddress
import math
import threading
import time
from collections import OrderedDict, deque
from datetime import UTC, datetime, timedelta

from fastapi import Request

WINDOW_SECONDS = 60.0


class RateLimiter:
    """Sliding one-minute window per client, remembering at most ``max_clients``."""

    def __init__(self, max_clients: int = 10_000) -> None:
        self._max_clients = max_clients
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, client: str, limit: int) -> int | None:
        """Record a request. Returns None if allowed, else seconds until a retry can succeed."""
        if limit <= 0:
            return None
        now = time.monotonic()
        with self._lock:
            hits = self._hits.setdefault(client, deque())
            self._hits.move_to_end(client)
            while hits and hits[0] <= now - WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, math.ceil(hits[0] + WINDOW_SECONDS - now))
            hits.append(now)
            while len(self._hits) > self._max_clients:
                self._hits.popitem(last=False)  # least recently seen
        return None


class DailyBudget:
    """Units of generation spend per UTC day; one uncached question is one unit."""

    def __init__(self) -> None:
        self._day = ""
        self._spent = 0
        self._lock = threading.Lock()

    def spend(self, limit: int, units: int = 1) -> int | None:
        """Take ``units``. Returns None if allowed, else seconds until UTC midnight."""
        if limit <= 0:
            return None
        now = datetime.now(UTC)
        with self._lock:
            self._roll(now)
            if self._spent + units > limit:
                midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
                return max(1, math.ceil((midnight - now).total_seconds()))
            self._spent += units
        return None

    def refund(self, units: int = 1) -> None:
        """Give units back after an upstream failure, so an outage does not use up the day."""
        with self._lock:
            self._roll(datetime.now(UTC))
            self._spent = max(0, self._spent - units)

    def _roll(self, now: datetime) -> None:
        day = now.date().isoformat()
        if day != self._day:
            self._day, self._spent = day, 0


def client_id(request: Request, *, trust_proxy_headers: bool) -> str:
    """Rate-limit key for the caller.

    Fly-Client-IP is set by Fly's edge, but anyone can send it to a server that is
    not behind Fly, hence the opt-in. IPv6 is grouped by /64 because one subscriber
    controls a whole /64 and could otherwise rotate addresses freely.
    """
    host = request.client.host if request.client else "unknown"
    if trust_proxy_headers:
        host = request.headers.get("fly-client-ip", "").strip() or host
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host[:64]
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped:
            return str(ip.ipv4_mapped)
        return str(ipaddress.ip_network((ip, 64), strict=False))
    return str(ip)
