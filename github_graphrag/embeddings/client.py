from __future__ import annotations

import math
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from threading import TIMEOUT_MAX, Condition, Event, Lock
from typing import Protocol

import httpx
from google.genai import errors, types

from github_graphrag.clients.gemini import get_gemini_embedding_client
from github_graphrag.embeddings.formatting import format_query


class _EmbeddingModels(Protocol):
    def embed_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.EmbedContentConfig,
    ) -> object: ...


class _EmbeddingAPIClient(Protocol):
    models: _EmbeddingModels


_TRANSIENT_HTTP_STATUS = {408, 429, 500, 502, 503, 504, 529}
_UNIT_NORM_TOLERANCE = 0.02
_PROVIDER_MESSAGE_LIMIT = 512


class EmbeddingQuotaPausedError(RuntimeError):
    """Raised for work that was not sent after daily quota exhaustion."""


class EmbeddingValidationError(ValueError):
    def __init__(self, message: str, request_count: int = 0) -> None:
        super().__init__(message)
        self.request_count = request_count


class EmbeddingRequestError(RuntimeError):
    def __init__(
        self,
        message: str,
        request_count: int = 0,
        retry_count: int = 0,
        *,
        status_code: int | None = None,
        sdk_exception_type: str | None = None,
        provider_message: str | None = None,
        retryable: bool = False,
        retry_after_seconds: float | None = None,
        attempt_number: int | None = None,
        chunk_id: str | None = None,
        failure_timestamp: str | None = None,
        quota_scope: str | None = None,
        daily_quota_exhausted: bool = False,
    ) -> None:
        super().__init__(message)
        self.request_count = request_count
        self.retry_count = retry_count
        self.status_code = status_code
        self.sdk_exception_type = sdk_exception_type
        self.provider_message = provider_message
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds
        self.attempt_number = attempt_number or request_count
        self.chunk_id = chunk_id
        self.failure_timestamp = failure_timestamp or _utc_now()
        self.quota_scope = quota_scope
        self.daily_quota_exhausted = daily_quota_exhausted


class EmbeddingCancelledError(RuntimeError):
    """Raised when a rate-limit wait is cancelled during shutdown."""


class RateLimitCoordinator:
    """Coordinate request pacing and shared cooldowns across embedding workers."""

    def __init__(
        self,
        min_request_interval: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
        wait: Callable[[float], None] | None = None,
    ) -> None:
        if min_request_interval < 0:
            raise ValueError("Minimum request interval must not be negative.")
        self.min_request_interval = min_request_interval
        self._clock = clock
        self._wait = wait
        self._condition = Condition()
        self._cancelled = Event()
        self._quota_exhausted = False
        self._next_request_at = 0.0
        self._cooldown_until = 0.0

    def before_request(self) -> None:
        with self._condition:
            while True:
                self._raise_if_cancelled()
                self._raise_if_quota_exhausted()
                now = self._clock()
                ready_at = max(self._next_request_at, self._cooldown_until)
                if now >= ready_at:
                    self._next_request_at = now + self.min_request_interval
                    return
                timeout = min(ready_at - now, TIMEOUT_MAX)
                if self._wait is None:
                    self._condition.wait(timeout=timeout)
                else:
                    self._wait(timeout)

    def extend_cooldown(self, seconds: float) -> None:
        if seconds <= 0:
            return
        with self._condition:
            self._cooldown_until = max(
                self._cooldown_until,
                self._clock() + seconds,
            )
            self._condition.notify_all()

    @property
    def quota_exhausted(self) -> bool:
        with self._condition:
            return self._quota_exhausted

    def pause_for_quota_exhaustion(self) -> None:
        with self._condition:
            self._quota_exhausted = True
            self._condition.notify_all()

    def wait_for_retry(
        self,
        seconds: float,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        self._raise_if_cancelled()
        self._raise_if_quota_exhausted()
        if sleeper is not None:
            sleeper(seconds)
            self._raise_if_cancelled()
            self._raise_if_quota_exhausted()
        else:
            deadline = self._clock() + seconds
            with self._condition:
                while True:
                    self._raise_if_cancelled()
                    self._raise_if_quota_exhausted()
                    remaining = deadline - self._clock()
                    if remaining <= 0:
                        return
                    self._condition.wait(timeout=min(remaining, TIMEOUT_MAX))

    def cancel(self) -> None:
        self._cancelled.set()
        with self._condition:
            self._condition.notify_all()

    def reset(self) -> None:
        with self._condition:
            self._cancelled.clear()
            self._quota_exhausted = False
            self._next_request_at = 0.0
            self._cooldown_until = 0.0

    def _raise_if_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise EmbeddingCancelledError("Embedding request was cancelled.")

    def _raise_if_quota_exhausted(self) -> None:
        if self._quota_exhausted:
            raise EmbeddingQuotaPausedError(
                "Embedding request was not sent because daily quota is exhausted."
            )


@dataclass(frozen=True)
class EmbeddingResult:
    vector: tuple[float, ...]
    model_name: str
    dimension: int
    task: str
    actual_tokens: int | None = None
    request_count: int = 1
    retry_count: int = 0


def validate_vector_values(
    values: object,
    expected_dimension: int,
) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise EmbeddingValidationError("Embedding vector is empty or missing.")
    if len(values) != expected_dimension:
        raise EmbeddingValidationError(
            f"Embedding dimension mismatch: expected {expected_dimension}, "
            f"received {len(values)}."
        )

    vector: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingValidationError(
                "Embedding vector contains a non-numeric value."
            )
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise EmbeddingValidationError(
                "Embedding vector contains a non-finite value."
            )
        vector.append(numeric_value)

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        raise EmbeddingValidationError("Embedding vector is a zero vector.")
    if abs(norm - 1.0) > _UNIT_NORM_TOLERANCE:
        raise EmbeddingValidationError(
            f"Embedding vector is not approximately unit-normalized "
            f"(norm={norm:.6f})."
        )
    return tuple(vector)


class GeminiEmbeddingClient:
    """Gemini Embedding 2 client with bounded retries and vector validation."""

    def __init__(
        self,
        model_name: str = "gemini-embedding-2",
        dimension: int = 1536,
        max_retries: int = 3,
        client: _EmbeddingAPIClient | None = None,
        sleep: Callable[[float], None] | None = None,
        random_value: Callable[[float, float], float] = random.uniform,
        rate_limit_coordinator: RateLimitCoordinator | None = None,
        retry_backoff_base_seconds: float = 1.0,
        retry_backoff_max_seconds: float = 60.0,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Embedding model name must not be empty.")
        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")
        if max_retries < 0:
            raise ValueError("Maximum retries must not be negative.")
        if retry_backoff_base_seconds <= 0 or retry_backoff_max_seconds <= 0:
            raise ValueError("Retry backoff values must be positive.")
        if retry_backoff_max_seconds < retry_backoff_base_seconds:
            raise ValueError("Maximum retry backoff must not be less than the base.")
        self.model_name = model_name
        self.dimension = dimension
        self.max_retries = max_retries
        self._client = client
        self._client_lock = Lock()
        self._sleep = sleep
        self._random_value = random_value
        self.rate_limit_coordinator = rate_limit_coordinator or RateLimitCoordinator()
        self.retry_backoff_base_seconds = retry_backoff_base_seconds
        self.retry_backoff_max_seconds = retry_backoff_max_seconds

    def embed_document(
        self,
        text: str,
        *,
        chunk_id: str | None = None,
        on_attempt: Callable[[str | None, int], None] | None = None,
    ) -> EmbeddingResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Document text must be a non-empty string.")
        response, request_count, retry_count = self._request(
            text,
            chunk_id,
            on_attempt,
        )
        try:
            vector = self.validate_embedding(response)
        except EmbeddingValidationError as exc:
            raise EmbeddingValidationError(
                str(exc),
                request_count=request_count,
            ) from exc
        return EmbeddingResult(
            vector=vector,
            model_name=self.model_name,
            dimension=self.dimension,
            task="document",
            actual_tokens=_actual_token_count(response),
            request_count=request_count,
            retry_count=retry_count,
        )

    def embed_query(self, query: str, task: str = "search result") -> EmbeddingResult:
        formatted_query = format_query(query, task)
        result = self.embed_document(formatted_query)
        return EmbeddingResult(
            vector=result.vector,
            model_name=result.model_name,
            dimension=result.dimension,
            task=_canonical_task(task),
            actual_tokens=result.actual_tokens,
            request_count=result.request_count,
            retry_count=result.retry_count,
        )

    def embed_documents(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed each text with its own API call; the model never batches inputs."""

        return [self.embed_document(text) for text in texts]

    def validate_embedding(self, response: object) -> tuple[float, ...]:
        embeddings = _response_value(response, "embeddings")
        if not isinstance(embeddings, (list, tuple)) or len(embeddings) != 1:
            raise EmbeddingValidationError(
                "Gemini response must contain exactly one embedding."
            )
        values = _response_value(embeddings[0], "values")
        return validate_vector_values(values, self.dimension)

    def _request(
        self,
        text: str,
        chunk_id: str | None = None,
        on_attempt: Callable[[str | None, int], None] | None = None,
    ) -> tuple[object, int, int]:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    try:
                        self._client = get_gemini_embedding_client()
                    except RuntimeError as exc:
                        raise EmbeddingRequestError(
                            str(exc),
                            sdk_exception_type=type(exc).__name__,
                            provider_message=_sanitize_provider_message(str(exc)),
                            chunk_id=chunk_id,
                        ) from None

        retry_count = 0
        for attempt_number in range(1, self.max_retries + 2):
            self.rate_limit_coordinator.before_request()
            if on_attempt is not None:
                on_attempt(chunk_id, attempt_number)
            try:
                response = self._client.models.embed_content(
                    model=self.model_name,
                    contents=text,
                    config=types.EmbedContentConfig(
                        output_dimensionality=self.dimension
                    ),
                )
                return response, attempt_number, retry_count
            except errors.APIError as exc:
                status = _status_code(exc)
                quota_scope = _daily_quota_scope(exc)
                daily_quota_exhausted = quota_scope is not None
                if daily_quota_exhausted:
                    self.rate_limit_coordinator.pause_for_quota_exhaustion()
                retryable = not daily_quota_exhausted and (
                    status in _TRANSIENT_HTTP_STATUS
                )
                retry_after = _retry_after_seconds(exc)
                delay = (
                    _retry_delay(
                        attempt_number - 1,
                        exc,
                        self._random_value,
                        self.retry_backoff_base_seconds,
                        self.retry_backoff_max_seconds,
                    )
                    if status == 429
                    else None
                )
                if delay is not None:
                    self.rate_limit_coordinator.extend_cooldown(delay)
                if not retryable or attempt_number > self.max_retries:
                    raise EmbeddingRequestError(
                        _safe_api_error(status),
                        request_count=attempt_number,
                        retry_count=retry_count,
                        status_code=status,
                        sdk_exception_type=type(exc).__name__,
                        provider_message=_sanitize_provider_message(
                            _provider_message(exc),
                            text,
                        ),
                        retryable=retryable,
                        retry_after_seconds=retry_after,
                        attempt_number=attempt_number,
                        chunk_id=chunk_id,
                        quota_scope=quota_scope,
                        daily_quota_exhausted=daily_quota_exhausted,
                    ) from None
                retry_count += 1
                if status == 429:
                    continue
                else:
                    self.rate_limit_coordinator.wait_for_retry(
                        _retry_delay(
                            attempt_number - 1,
                            exc,
                            self._random_value,
                            self.retry_backoff_base_seconds,
                            self.retry_backoff_max_seconds,
                        ),
                        self._sleep,
                    )
            except (
                TimeoutError,
                ConnectionError,
                httpx.TimeoutException,
                httpx.TransportError,
            ) as exc:
                if attempt_number > self.max_retries:
                    raise EmbeddingRequestError(
                        f"Gemini network request failed ({type(exc).__name__}).",
                        request_count=attempt_number,
                        retry_count=retry_count,
                        sdk_exception_type=type(exc).__name__,
                        provider_message="Gemini network request failed.",
                        retryable=True,
                        attempt_number=attempt_number,
                        chunk_id=chunk_id,
                    ) from None
                retry_count += 1
                self.rate_limit_coordinator.wait_for_retry(
                    _retry_delay(
                        attempt_number - 1,
                        None,
                        self._random_value,
                        self.retry_backoff_base_seconds,
                        self.retry_backoff_max_seconds,
                    ),
                    self._sleep,
                )
            except Exception as exc:  # noqa: BLE001 -- sanitize unknown SDK errors
                raise EmbeddingRequestError(
                    "Gemini provider returned an unclassified error.",
                    request_count=attempt_number,
                    retry_count=retry_count,
                    sdk_exception_type=type(exc).__name__,
                    provider_message=_sanitize_provider_message(str(exc), text),
                    retryable=False,
                    attempt_number=attempt_number,
                    chunk_id=chunk_id,
                ) from None

        raise AssertionError("Retry loop exited unexpectedly.")

    def cancel_pending_requests(self) -> None:
        self.rate_limit_coordinator.cancel()

    def reset_rate_limit_state(self) -> None:
        self.rate_limit_coordinator.reset()


def _response_value(response: object, key: str) -> object:
    if isinstance(response, dict):
        return response.get(key)
    return getattr(response, key, None)


def _actual_token_count(response: object) -> int | None:
    usage = _response_value(response, "usage_metadata")
    for name in ("total_token_count", "prompt_token_count"):
        value = _response_value(usage, name) if usage is not None else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _canonical_task(task: str) -> str:
    value = task.strip().casefold()
    return "code retrieval" if value == "code retrieval" else "search result"


def _status_code(error: errors.APIError) -> int | None:
    code = getattr(error, "code", None)
    return code if isinstance(code, int) else None


def _safe_api_error(status: int | None) -> str:
    if status is None:
        return "Gemini API request failed."
    return f"Gemini API request failed (HTTP {status})."


def _provider_message(error: errors.APIError) -> str:
    message = getattr(error, "message", None)
    return message if isinstance(message, str) and message else str(error)


def _sanitize_provider_message(
    message: str,
    request_text: str | None = None,
) -> str:
    value = message
    if request_text:
        value = value.replace(request_text, "[request content redacted]")
    value = re.sub(
        r"(?i)(AIza[0-9A-Za-z_-]{20,})",
        "[REDACTED]",
        value,
    )
    value = re.sub(
        r"(?i)(api[_ -]?key|x-goog-api-key|authorization|bearer)"
        r"(\s*[:=]\s*|\s+)([\"']?)[^\s,;\"']+",
        r"\1\2[REDACTED]",
        value,
    )
    value = re.sub(
        r"(?i)([?&](?:key|api_key)=)[^&\s]+",
        r"\1[REDACTED]",
        value,
    )
    return value.strip()[:_PROVIDER_MESSAGE_LIMIT]


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _retry_after_seconds(error: errors.APIError | None) -> float | None:
    response = getattr(error, "response", None) if error is not None else None
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    retry_after = headers.get("Retry-After")
    if not isinstance(retry_after, str):
        return None
    try:
        seconds = float(retry_after)
        return max(0.0, seconds) if math.isfinite(seconds) else None
    except ValueError:
        try:
            retry_at = parsedate_to_datetime(retry_after)
            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)
            seconds = (retry_at - datetime.now(UTC)).total_seconds()
            return max(0.0, seconds) if math.isfinite(seconds) else None
        except (TypeError, ValueError, OverflowError):
            return None


def _retry_delay(
    attempt: int,
    error: errors.APIError | None,
    random_value: Callable[[float, float], float],
    base_seconds: float = 1.0,
    max_seconds: float = 60.0,
) -> float:
    backoff = min(max_seconds, base_seconds * 2.0**attempt)
    jitter = random_value(0.0, min(1.0, backoff * 0.1))
    retry_after = _retry_after_seconds(error)
    return max(min(max_seconds, backoff + jitter), retry_after or 0.0)


def _daily_quota_scope(error: errors.APIError) -> str | None:
    details = getattr(error, "details", None)
    message = getattr(error, "message", None)
    structured = " ".join(
        [*_flatten_error_details(details), message if isinstance(message, str) else ""]
    ).casefold()
    daily_indicator = re.search(
        r"(?:daily|per[\s_-]*day|day[\s_-]*quota)",
        structured,
    )
    quota_indicator = "quota" in structured or "resource_exhausted" in structured
    exhaustion_indicator = any(
        marker in structured
        for marker in ("exhaust", "exceed", "per_day", "per day", "daily")
    )
    if not daily_indicator or not quota_indicator or not exhaustion_indicator:
        return None
    if "token" in structured:
        return "daily_token_quota"
    if "request" in structured:
        return "daily_request_quota"
    return "daily_quota"


def _flatten_error_details(value: object) -> list[str]:
    if isinstance(value, dict):
        flattened: list[str] = []
        for key, item in value.items():
            flattened.append(str(key))
            flattened.extend(_flatten_error_details(item))
        return flattened
    if isinstance(value, (list, tuple)):
        flattened = []
        for item in value:
            flattened.extend(_flatten_error_details(item))
        return flattened
    if isinstance(value, (str, int, float)):
        return [str(value)]
    return []
