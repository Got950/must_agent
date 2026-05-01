"""HTTP hardening: CORS allowlist, API key verification, coarse rate limits, response headers."""
from __future__ import annotations

import logging
import os
import secrets
import time
from collections import defaultdict
from typing import Awaitable, Callable

from fastapi import HTTPException, Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

logger = logging.getLogger(__name__)

API_KEY_HEADER = "X-MUST-Agent-Key"


def expected_api_key() -> str | None:
    raw = os.environ.get("MUST_AGENT_API_KEY", "").strip()
    return raw or None


def _default_cors_csv() -> str:
    """Dev-friendly: allow UI on 8000–8010 (run.ps1 may pick next free port)."""
    parts: list[str] = []
    for p in range(8000, 8011):
        parts.append(f"http://127.0.0.1:{p}")
        parts.append(f"http://localhost:{p}")
    parts.extend(["http://127.0.0.1:3000", "http://localhost:3000"])
    return ",".join(parts)


def cors_allowlist() -> list[str]:
    raw = os.environ.get("MUST_CORS_ORIGINS", _default_cors_csv())
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    return origins or ["http://127.0.0.1:8000"]


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def extract_api_key(request: Request) -> str | None:
    h = request.headers.get(API_KEY_HEADER)
    if h and h.strip():
        return h.strip()
    auth = request.headers.get("authorization")
    if auth and auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return None


def require_api_key(request: Request) -> None:
    expected = expected_api_key()
    if not expected:
        logger.error("MUST_AGENT_API_KEY is unset — refusing /api/* until configured")
        raise HTTPException(
            status_code=503,
            detail="Server misconfiguration: set MUST_AGENT_API_KEY in .env (see README).",
        )
    got = extract_api_key(request)
    if not got or not secrets.compare_digest(got, expected):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Send X-MUST-Agent-Key or Authorization: Bearer <key>.",
        )


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Simple in-memory sliding window per IP (good enough for single-node local / small deploy)."""

    def __init__(
        self,
        app: Callable[..., Awaitable[Response]],
        *,
        window_sec: float = 60.0,
        default_limit: int = 120,
        benchmark_limit: int = 6,
    ) -> None:
        super().__init__(app)
        self.window_sec = window_sec
        self.default_limit = default_limit
        self.benchmark_limit = benchmark_limit
        self._hits: dict[str, list[float]] = defaultdict(list)

    def _prune(self, ip: str, now: float) -> None:
        cutoff = now - self.window_sec
        self._hits[ip] = [t for t in self._hits[ip] if t > cutoff]

    def _allow(self, ip: str, limit: int) -> bool:
        now = time.monotonic()
        self._prune(ip, now)
        if len(self._hits[ip]) >= limit:
            return False
        self._hits[ip].append(now)
        return True

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        path = request.url.path
        if not path.startswith("/api/"):
            return await call_next(request)
        if request.method == "OPTIONS":
            return await call_next(request)
        ip = _client_ip(request)
        limit = self.benchmark_limit if path.startswith("/api/benchmark") else self.default_limit
        if not self._allow(ip, limit):
            raise HTTPException(
                status_code=429,
                detail="Too many requests — slow down.",
                headers={"Retry-After": str(max(1, int(self.window_sec)))},
            )
        return await call_next(request)
