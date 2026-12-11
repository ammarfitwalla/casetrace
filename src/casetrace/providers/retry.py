"""Shared retry, timeout, and redaction policy for real providers.

Provider SDKs raise different exception types and expose HTTP status codes in
different places. This module keeps the retry policy in one place so every
provider fails, backs off, and redacts secrets consistently.
"""

from __future__ import annotations

import logging
import os
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import TypeVar

from .base import ProviderError, RetryableProviderError, RetryExhaustedError

_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")

RETRYABLE_STATUS_CODES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

_SECRET_PATTERNS = (
    re.compile(r"(sk-)[A-Za-z0-9_-]{8,}"),
    re.compile(r"(nvapi-)[A-Za-z0-9_-]{8,}"),
    re.compile(r"(AIza)[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)(api[_-]?key[\"']?\s*[:=]\s*[\"']?)[^\"'\s,}]+"),
)


def env_int(name: str, default: int) -> int:
    """Read an integer environment variable, falling back on invalid values."""

    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def env_float(name: str, default: float) -> float:
    """Read a float environment variable, falling back on invalid values."""

    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def redact_secrets(text: str) -> str:
    """Remove common API-key shapes from text that may reach logs or users."""

    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub(lambda match: f"{match.group(1)}[REDACTED]", redacted)
    return redacted


def _status_code(exc: BaseException) -> int | None:
    for owner in (exc, getattr(exc, "response", None)):
        if owner is None:
            continue
        for attribute in ("status_code", "http_status", "code"):
            value = getattr(owner, attribute, None)
            if isinstance(value, bool):
                continue
            if isinstance(value, int):
                return value
            if isinstance(value, str) and value.isdigit():
                return int(value)
    return None


def _retry_after_seconds(exc: BaseException) -> float | None:
    headers = getattr(exc, "headers", None)
    if headers is None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
    if headers is None:
        return None

    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        pass

    try:
        when = parsedate_to_datetime(str(value))
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def is_retryable(exc: BaseException) -> bool:
    """Return whether an SDK exception is safe to retry."""

    if isinstance(exc, RetryableProviderError):
        return True
    if isinstance(exc, ProviderError):
        return False
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    status = _status_code(exc)
    if status is not None:
        return status in RETRYABLE_STATUS_CODES

    name = type(exc).__name__.lower()
    transient_markers = (
        "timeout",
        "connection",
        "ratelimit",
        "rate_limit",
        "internalserver",
        "serviceunavailable",
        "overloaded",
    )
    return any(marker in name for marker in transient_markers)


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded exponential backoff with optional full jitter."""

    attempts: int = 4
    base_delay: float = 1.0
    max_delay: float = 30.0
    jitter: float = 0.25

    @classmethod
    def from_env(cls) -> RetryPolicy:
        """Build a policy from ``CASETRACE_RETRY_*`` environment variables."""

        return cls(
            attempts=max(1, env_int("CASETRACE_MAX_RETRIES", 4)),
            base_delay=max(0.0, env_float("CASETRACE_RETRY_BASE_DELAY", 1.0)),
            max_delay=max(0.0, env_float("CASETRACE_RETRY_MAX_DELAY", 30.0)),
            jitter=min(1.0, max(0.0, env_float("CASETRACE_RETRY_JITTER", 0.25))),
        )

    def delay_for(self, attempt: int, *, retry_after: float | None = None) -> float:
        """Return the delay after a failed 1-based ``attempt``."""

        if retry_after is not None:
            return min(max(0.0, retry_after), self.max_delay)
        if self.base_delay <= 0.0 or self.max_delay <= 0.0:
            return 0.0

        raw = self.base_delay * (2 ** max(0, attempt - 1))
        spread = raw * self.jitter
        if spread:
            raw += float(random.uniform(-spread, spread))
        return float(max(0.0, min(raw, self.max_delay)))


def retry_call(
    label: str,
    fn: Callable[[], _T],
    *,
    policy: RetryPolicy | None = None,
    sleep: Callable[[float], None] | None = None,
) -> _T:
    """Call ``fn`` with retries and wrap the final failure in ``ProviderError``."""

    resolved = policy or RetryPolicy.from_env()
    sleeper = sleep or time.sleep
    last_error: BaseException | None = None

    for attempt in range(1, resolved.attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - SDK exception types vary
            last_error = exc
            if isinstance(exc, ProviderError) and not isinstance(
                exc, RetryableProviderError
            ):
                raise
            retryable = is_retryable(exc)
            if not retryable or attempt == resolved.attempts:
                break

            delay = resolved.delay_for(
                attempt, retry_after=_retry_after_seconds(exc)
            )
            status = _status_code(exc)
            status_text = f" status {status}" if status is not None else ""
            _LOGGER.warning(
                "%s failed (attempt %d/%d%s): %s; retrying in %.1fs",
                label,
                attempt,
                resolved.attempts,
                status_text,
                redact_secrets(str(exc)),
                delay,
            )
            sleeper(delay)

    assert last_error is not None
    status = _status_code(last_error)
    status_text = f"status {status}: " if status is not None else ""
    detail = redact_secrets(str(last_error)).strip() or type(last_error).__name__
    retryable = is_retryable(last_error)
    error_type = RetryExhaustedError if retryable else ProviderError
    raise error_type(
        f"{label} failed after {resolved.attempts if retryable else 1} "
        f"attempt(s): {status_text}{detail}"
    ) from last_error


__all__ = [
    "RETRYABLE_STATUS_CODES",
    "RetryPolicy",
    "env_float",
    "env_int",
    "is_retryable",
    "redact_secrets",
    "retry_call",
]
