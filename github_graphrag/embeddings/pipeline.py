from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from github_graphrag.chunking.ast_chunker import estimate_tokens
from github_graphrag.config import Settings, get_settings
from github_graphrag.embeddings.client import (
    EmbeddingQuotaPausedError,
    EmbeddingRequestError,
    EmbeddingResult,
    EmbeddingValidationError,
    GeminiEmbeddingClient,
    RateLimitCoordinator,
)
from github_graphrag.embeddings.formatting import (
    DOCUMENT_FORMAT_VERSION,
    QUERY_FORMAT_VERSION,
    format_document,
)
from github_graphrag.embeddings.storage import EmbeddingStore

LOGGER = logging.getLogger(__name__)
MAX_INPUT_TOKENS = 8192


class _DocumentEmbedder(Protocol):
    def embed_document(self, text: str) -> EmbeddingResult: ...

    def embed_query(self, query: str, task: str) -> EmbeddingResult: ...


@dataclass(frozen=True)
class ChunkRecord:
    line_number: int
    data: dict[str, Any]
    formatted_text: str
    content_hash: str
    estimated_tokens: int
    formatted_estimated_tokens: int

    @property
    def chunk_id(self) -> str:
        return self.data["chunk_id"]


@dataclass
class ScanSummary:
    total_records: int = 0
    valid_unique_chunks: int = 0
    code_chunks: int = 0
    documentation_chunks: int = 0
    invalid_records: int = 0
    duplicate_chunk_ids: int = 0
    oversized_chunks: int = 0
    estimated_tokens: int = 0
    formatted_estimated_tokens: int = 0
    largest_estimated_tokens: int = 0
    largest_chunk_id: str | None = None
    source_estimates_present: int = 0
    stale_content_changes: int = 0
    token_histogram: Counter[str] = field(default_factory=Counter)
    languages: Counter[str] = field(default_factory=Counter)
    source_types: Counter[str] = field(default_factory=Counter)

    def manifest(self) -> dict[str, Any]:
        return {
            "total_chunks": self.total_records,
            "valid_unique_chunks": self.valid_unique_chunks,
            "code_chunks": self.code_chunks,
            "documentation_chunks": self.documentation_chunks,
            "invalid_records": self.invalid_records,
            "duplicate_chunk_ids": self.duplicate_chunk_ids,
            "oversized_chunks": self.oversized_chunks,
            "estimated_tokens": self.estimated_tokens,
            "formatted_estimated_tokens": self.formatted_estimated_tokens,
            "largest_estimated_tokens": self.largest_estimated_tokens,
            "largest_chunk_id": self.largest_chunk_id,
            "source_estimates_present": self.source_estimates_present,
            "stale_content_changes": self.stale_content_changes,
            "estimated_token_distribution": dict(sorted(self.token_histogram.items())),
            "languages": dict(sorted(self.languages.items())),
            "source_types": dict(sorted(self.source_types.items())),
        }


class EmbeddingPipeline:
    """Stream unified repository chunks into resumable local vector storage."""

    def __init__(
        self,
        client: _DocumentEmbedder | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        if self.settings.gemini_embedding_max_concurrency <= 0:
            raise ValueError("GEMINI_EMBEDDING_MAX_CONCURRENCY must be positive.")
        if self.settings.gemini_embedding_max_retries < 0:
            raise ValueError("GEMINI_EMBEDDING_MAX_RETRIES must not be negative.")
        if self.settings.gemini_embedding_request_timeout <= 0:
            raise ValueError("GEMINI_EMBEDDING_REQUEST_TIMEOUT must be positive.")
        if self.settings.gemini_embedding_min_request_interval < 0:
            raise ValueError(
                "GEMINI_EMBEDDING_MIN_REQUEST_INTERVAL must not be negative."
            )
        if self.settings.gemini_embedding_retry_backoff_base_seconds <= 0:
            raise ValueError(
                "GEMINI_EMBEDDING_RETRY_BACKOFF_BASE_SECONDS must be positive."
            )
        if (
            self.settings.gemini_embedding_retry_backoff_max_seconds
            < self.settings.gemini_embedding_retry_backoff_base_seconds
        ):
            raise ValueError(
                "GEMINI_EMBEDDING_RETRY_BACKOFF_MAX_SECONDS must be at least "
                "the base backoff."
            )
        if isinstance(client, GeminiEmbeddingClient):
            self.rate_limit_coordinator = client.rate_limit_coordinator
            self.rate_limit_coordinator.min_request_interval = max(
                self.rate_limit_coordinator.min_request_interval,
                self.settings.gemini_embedding_min_request_interval,
            )
        else:
            self.rate_limit_coordinator = RateLimitCoordinator(
                self.settings.gemini_embedding_min_request_interval
            )
        self.client = (
            client
            if client is not None
            else GeminiEmbeddingClient(
                model_name=self.settings.gemini_embedding_model,
                dimension=self.settings.gemini_embedding_dimension,
                max_retries=self.settings.gemini_embedding_max_retries,
                rate_limit_coordinator=self.rate_limit_coordinator,
                retry_backoff_base_seconds=(
                    self.settings.gemini_embedding_retry_backoff_base_seconds
                ),
                retry_backoff_max_seconds=(
                    self.settings.gemini_embedding_retry_backoff_max_seconds
                ),
            )
        )
        self.model_name = self.settings.gemini_embedding_model
        self.dimension = self.settings.gemini_embedding_dimension
        self.embedding_space_id = _embedding_space_id(
            self.model_name,
            self.dimension,
            DOCUMENT_FORMAT_VERSION,
            QUERY_FORMAT_VERSION,
        )

    def run(
        self,
        processed_directory: str | Path,
        limit: int | None = None,
        max_api_calls: int | None = None,
        force_rebuild: bool = False,
        dry_run: bool = False,
        resume: bool = False,
    ) -> dict[str, Any]:
        if limit is not None and limit <= 0:
            raise ValueError("limit must be a positive integer.")
        if max_api_calls is not None and max_api_calls <= 0:
            raise ValueError("max_api_calls must be a positive integer.")
        if force_rebuild and resume:
            raise ValueError("force_rebuild and resume cannot be used together.")

        repository_directory = Path(processed_directory).resolve()
        chunks_path = repository_directory / "chunks.jsonl"
        if not repository_directory.is_dir():
            raise FileNotFoundError(
                f"Processed repository directory not found: {repository_directory}"
            )
        if not chunks_path.is_file():
            raise FileNotFoundError(f"Unified chunk file not found: {chunks_path}")

        repository_id = _repository_id(repository_directory)
        source_hash = _file_sha256(chunks_path)
        storage_path = repository_directory / "embeddings.sqlite3"
        scan = ScanSummary()
        started = _utc_now()
        started_monotonic = time.perf_counter()
        reset_rate_limits = getattr(self.client, "reset_rate_limit_state", None)
        if callable(reset_rate_limits):
            reset_rate_limits()

        store = None if dry_run else EmbeddingStore(storage_path)
        run_id = str(uuid.uuid4())
        run_started_at = started
        prior_duration = 0.0
        resumed = False
        try:
            if store is not None:
                store.ensure_space(
                    self.embedding_space_id,
                    self.model_name,
                    self.dimension,
                    DOCUMENT_FORMAT_VERSION,
                    QUERY_FORMAT_VERSION,
                    {
                        "formatting_strategy": "title-text-retrieval-v1",
                        "vector_encoding": "little-endian float32",
                    },
                )

            self._scan(
                chunks_path,
                repository_id,
                scan,
                store,
                source_hash,
            )
            if store is not None:
                run_id, run_started_at, resumed, prior_duration = store.start_run(
                    run_id,
                    self.embedding_space_id,
                    source_hash,
                    scan.total_records,
                    resume,
                    started,
                    self.settings.gemini_embedding_max_concurrency,
                    self.settings.gemini_embedding_min_request_interval,
                )

            if dry_run:
                return {
                    "repository_id": repository_id,
                    "source_chunk_manifest_hash": source_hash,
                    "model_name": self.model_name,
                    "output_dimension": self.dimension,
                    "embedding_space_id": self.embedding_space_id,
                    "document_format_version": DOCUMENT_FORMAT_VERSION,
                    "query_format_version": QUERY_FORMAT_VERSION,
                    **scan.manifest(),
                    "completed_embeddings": 0,
                    "skipped_embeddings": 0,
                    "failed_embeddings": scan.invalid_records
                    + scan.oversized_chunks,
                    "pending_embeddings": max(
                        0,
                        scan.total_records
                        - scan.invalid_records
                        - scan.oversized_chunks,
                    ),
                    "api_request_count": 0,
                    "retry_count": 0,
                    "effective_concurrency": (
                        self.settings.gemini_embedding_max_concurrency
                    ),
                    "min_request_interval_seconds": (
                        self.settings.gemini_embedding_min_request_interval
                    ),
                    "start_time": started,
                    "completion_time": _utc_now(),
                    "duration_seconds": round(
                        time.perf_counter() - started_monotonic,
                        6,
                    ),
                    "storage_size_bytes": (
                        storage_path.stat().st_size if storage_path.exists() else 0
                    ),
                    "run_status": "dry_run",
                    "resumed": False,
                }

            assert store is not None
            _write_failures(
                storage_path.parent / "embedding_failures.jsonl",
                store.iter_failures(self.embedding_space_id, source_hash),
            )
            return self._embed_scanned_chunks(
                chunks_path=chunks_path,
                repository_id=repository_id,
                source_hash=source_hash,
                scan=scan,
                store=store,
                storage_path=storage_path,
                run_id=run_id,
                run_started_at=run_started_at,
                run_started_monotonic=started_monotonic,
                prior_duration=prior_duration,
                resumed=resumed,
                limit=limit,
                max_api_calls=max_api_calls,
                force_rebuild=force_rebuild,
            )
        finally:
            if store is not None:
                store.close()

    def embed_query(
        self,
        query: str,
        task: str | None = None,
    ) -> EmbeddingResult:
        selected_task = task or self.settings.gemini_embedding_query_task
        return self.client.embed_query(query, selected_task)

    def validate_stored_embeddings(self, processed_directory: str | Path) -> dict[str, Any]:
        storage_path = Path(processed_directory) / "embeddings.sqlite3"
        with EmbeddingStore(storage_path, read_only=True) as store:
            return store.validate_all()

    def _scan(
        self,
        chunks_path: Path,
        repository_id: str,
        summary: ScanSummary,
        store: EmbeddingStore | None,
        source_hash: str,
    ) -> None:
        seen_ids: set[str] = set()
        for line_number, data, error in _jsonl_records(chunks_path):
            if data is None:
                if error is not None:
                    summary.total_records += 1
                    summary.invalid_records += 1
                    _record_scan_failure(
                        store,
                        self.embedding_space_id,
                        source_hash,
                        line_number,
                        None,
                        error,
                    )
                continue

            summary.total_records += 1
            chunk_id = data.get("chunk_id")
            if isinstance(chunk_id, str) and chunk_id.strip():
                if chunk_id in seen_ids:
                    summary.invalid_records += 1
                    summary.duplicate_chunk_ids += 1
                    _record_scan_failure(
                        store,
                        self.embedding_space_id,
                        source_hash,
                        line_number,
                        chunk_id,
                        "Duplicate chunk ID.",
                    )
                    continue
                seen_ids.add(chunk_id)

            error = _validate_chunk_data(data)
            if error is not None:
                summary.invalid_records += 1
                _record_scan_failure(
                    store,
                    self.embedding_space_id,
                    source_hash,
                    line_number,
                    chunk_id if isinstance(chunk_id, str) else None,
                    error,
                )
                continue

            try:
                formatted = format_document(data, repository_id)
            except ValueError as exc:
                summary.invalid_records += 1
                _record_scan_failure(
                    store,
                    self.embedding_space_id,
                    source_hash,
                    line_number,
                    chunk_id,
                    str(exc),
                )
                continue

            formatted_tokens = estimate_tokens(formatted)
            content_hash = hashlib.sha256(
                formatted.encode("utf-8")
            ).hexdigest()
            if store is not None:
                summary.stale_content_changes += store.mark_stale_if_changed(
                    self.embedding_space_id,
                    data["chunk_id"],
                    content_hash,
                )
            estimated_tokens = data.get("estimated_tokens")
            if not isinstance(estimated_tokens, int):
                estimated_tokens = estimate_tokens(data["content"])

            summary.valid_unique_chunks += 1
            summary.source_types[data["source_type"]] += 1
            if data["source_type"] == "code":
                summary.code_chunks += 1
                language = data.get("language")
                if isinstance(language, str) and language:
                    summary.languages[language] += 1
            else:
                summary.documentation_chunks += 1
            if isinstance(data.get("estimated_tokens"), int):
                summary.source_estimates_present += 1
            summary.estimated_tokens += estimated_tokens
            summary.formatted_estimated_tokens += formatted_tokens
            bucket = _token_bucket(formatted_tokens)
            summary.token_histogram[bucket] += 1
            if formatted_tokens > summary.largest_estimated_tokens:
                summary.largest_estimated_tokens = formatted_tokens
                summary.largest_chunk_id = data["chunk_id"]

            if formatted_tokens > MAX_INPUT_TOKENS:
                summary.oversized_chunks += 1
                _record_scan_failure(
                    store,
                    self.embedding_space_id,
                    source_hash,
                    line_number,
                    data["chunk_id"],
                    f"Formatted input exceeds {MAX_INPUT_TOKENS} estimated tokens.",
                )

    def _embed_scanned_chunks(
        self,
        chunks_path: Path,
        repository_id: str,
        source_hash: str,
        scan: ScanSummary,
        store: EmbeddingStore,
        storage_path: Path,
        run_id: str,
        run_started_at: str,
        run_started_monotonic: float,
        prior_duration: float,
        resumed: bool,
        limit: int | None,
        max_api_calls: int | None,
        force_rebuild: bool,
    ) -> dict[str, Any]:
        api_requests = 0
        submitted_api_calls = 0
        retry_count = 0
        corrupt_existing_records = 0
        checkpoint_line = 0
        seen_ids: set[str] = set()
        task_iterator = _selected_chunks(
            chunks_path,
            repository_id,
            seen_ids,
            limit,
        )
        failures_path = storage_path.parent / "embedding_failures.jsonl"
        request_attempts_persisted = isinstance(
            self.client,
            GeminiEmbeddingClient,
        )
        quota_paused = False

        def mark_existing_as_skipped(record: ChunkRecord) -> bool:
            vector, _ = store.get_embedding(
                self.embedding_space_id,
                record.chunk_id,
                record.content_hash,
                self.model_name,
                self.dimension,
            )
            if vector is None or force_rebuild:
                return False
            store.mark_seen(
                self.embedding_space_id,
                record.chunk_id,
                run_id,
                str(record.data["file_path"]),
                _string_value(record.data, "language"),
                str(record.data["source_type"]),
                _string_value(record.data, "qualified_name")
                or _string_value(record.data, "entity_name"),
                record.estimated_tokens,
            )
            if store.clear_failure(
                self.embedding_space_id,
                source_hash,
                record.line_number,
            ):
                _write_failures(
                    failures_path,
                    store.iter_failures(self.embedding_space_id, source_hash),
                )
            return True

        def persist_result(
            future: Future[EmbeddingResult],
            record: ChunkRecord,
        ) -> None:
            nonlocal api_requests, retry_count, quota_paused
            try:
                result = future.result()
            except EmbeddingQuotaPausedError:
                quota_paused = True
                return
            except (EmbeddingRequestError, EmbeddingValidationError) as exc:
                requests = getattr(exc, "request_count", 0)
                retries = getattr(exc, "retry_count", 0)
                api_requests += requests
                retry_count += retries
                exc.chunk_id = record.chunk_id
                failure_timestamp = getattr(exc, "failure_timestamp", None)
                store.record_failure(
                    self.embedding_space_id,
                    source_hash,
                    record.line_number,
                    record.chunk_id,
                    str(exc),
                    requests,
                    retries,
                    status_code=getattr(exc, "status_code", None),
                    sdk_exception_type=getattr(
                        exc,
                        "sdk_exception_type",
                        type(exc).__name__,
                    ),
                    provider_message=getattr(exc, "provider_message", None),
                    retryable=getattr(exc, "retryable", None),
                    retry_after_seconds=getattr(
                        exc,
                        "retry_after_seconds",
                        None,
                    ),
                    attempt_number=getattr(
                        exc,
                        "attempt_number",
                        requests,
                    ),
                    failure_timestamp=failure_timestamp,
                    quota_scope=getattr(exc, "quota_scope", None),
                    run_id=run_id,
                )
                _write_failures(
                    failures_path,
                    store.iter_failures(self.embedding_space_id, source_hash),
                )
                LOGGER.warning(
                    "Embedding failed for chunk %s (type=%s, status=%s, "
                    "attempt=%s).",
                    record.chunk_id,
                    type(exc).__name__,
                    getattr(exc, "status_code", None),
                    getattr(exc, "attempt_number", requests),
                )
                quota_paused = quota_paused or bool(
                    getattr(exc, "daily_quota_exhausted", False)
                )
                return
            api_requests += result.request_count
            retry_count += result.retry_count
            store.store_embedding(
                self.embedding_space_id,
                record.chunk_id,
                record.content_hash,
                result.vector,
                result.model_name,
                _string_value(record.data, "file_path") or "",
                _string_value(record.data, "language"),
                str(record.data["source_type"]),
                _string_value(record.data, "qualified_name")
                or _string_value(record.data, "entity_name"),
                record.estimated_tokens,
                result.actual_tokens,
                run_id,
            )
            if store.clear_failure(
                self.embedding_space_id,
                source_hash,
                record.line_number,
            ):
                _write_failures(
                    failures_path,
                    store.iter_failures(self.embedding_space_id, source_hash),
                )

        def checkpoint(line_number: int) -> None:
            nonlocal checkpoint_line
            checkpoint_line = max(checkpoint_line, line_number)
            counts = store.run_item_counts(
                run_id,
                self.embedding_space_id,
                source_hash,
            )
            pending = max(
                0,
                scan.total_records
                - counts["completed"]
                - counts["skipped"]
                - counts["failed"],
            )
            store.checkpoint(
                run_id,
                scan.total_records,
                counts["completed"],
                counts["skipped"],
                counts["failed"],
                pending,
                None if request_attempts_persisted else api_requests,
                None if request_attempts_persisted else retry_count,
                checkpoint_line,
                prior_duration + time.perf_counter() - run_started_monotonic,
            )

        def finish_interrupted() -> None:
            if store.connection.in_transaction:
                store.connection.rollback()
            checkpoint(checkpoint_line)
            store.finish_run(run_id, "interrupted")
            _write_failures(
                failures_path,
                store.iter_failures(self.embedding_space_id, source_hash),
            )
            manifest = _build_run_manifest(
                repository_id=repository_id,
                source_hash=source_hash,
                scan=scan,
                store=store,
                storage_path=storage_path,
                run_id=run_id,
                run_started_at=run_started_at,
                duration=prior_duration
                + time.perf_counter()
                - run_started_monotonic,
                resumed=resumed,
                force_rebuild=force_rebuild,
                run_status="interrupted",
                corrupt_existing_records=corrupt_existing_records,
                stale_marked=0,
            )
            store.close()
            manifest["storage_size_bytes"] = _storage_size(storage_path)
            _write_json_atomic(
                storage_path.parent / "embedding_manifest.json",
                manifest,
            )

        try:
            pending: dict[Future[EmbeddingResult], ChunkRecord] = {}
            with ThreadPoolExecutor(
                max_workers=self.settings.gemini_embedding_max_concurrency
            ) as executor:
                try:
                    exhausted = False
                    while pending or (not exhausted and not quota_paused):
                        while (
                            not exhausted
                            and not quota_paused
                            and not self.rate_limit_coordinator.quota_exhausted
                            and len(pending)
                            < self.settings.gemini_embedding_max_concurrency
                        ):
                            try:
                                record = next(task_iterator)
                            except StopIteration:
                                exhausted = True
                                break
                            if estimate_tokens(record.formatted_text) > MAX_INPUT_TOKENS:
                                continue

                            if mark_existing_as_skipped(record):
                                checkpoint(record.line_number)
                                continue
                            if max_api_calls is not None and submitted_api_calls >= max_api_calls:
                                exhausted = True
                                break
                            submitted_api_calls += 1
                            _, corrupt_reason = store.get_embedding(
                                self.embedding_space_id,
                                record.chunk_id,
                                record.content_hash,
                                self.model_name,
                                self.dimension,
                            )
                            if corrupt_reason:
                                corrupt_existing_records += 1
                                store.mark_stale(
                                    self.embedding_space_id,
                                    record.chunk_id,
                                )

                            if isinstance(self.client, GeminiEmbeddingClient):
                                chunk_id = record.chunk_id
                                attempt_callback = (
                                    lambda callback_chunk_id, attempt_number,
                                    bound_chunk_id=chunk_id: store.record_request_attempt(
                                        run_id,
                                        callback_chunk_id or bound_chunk_id,
                                        attempt_number,
                                    )
                                )
                                future = executor.submit(
                                    self.client.embed_document,
                                    record.formatted_text,
                                    chunk_id=chunk_id,
                                    on_attempt=attempt_callback,
                                )
                            else:
                                future = executor.submit(
                                    self.client.embed_document,
                                    record.formatted_text,
                                )
                            pending[future] = record

                        if self.rate_limit_coordinator.quota_exhausted:
                            quota_paused = True
                            exhausted = True

                        if pending:
                            done, _ = wait(pending, return_when=FIRST_COMPLETED)
                            for future in done:
                                record = pending.pop(future)
                                persist_result(future, record)
                                checkpoint(record.line_number)
                                quota_paused = (
                                    quota_paused
                                    or self.rate_limit_coordinator.quota_exhausted
                                )
                                if quota_paused:
                                    exhausted = True
                except KeyboardInterrupt:
                    cancel = getattr(
                        self.client,
                        "cancel_pending_requests",
                        None,
                    )
                    if callable(cancel):
                        cancel()
                    for future in pending:
                        future.cancel()
                    raise

            if _file_sha256(chunks_path) != source_hash:
                raise RuntimeError(
                    "chunks.jsonl changed while embeddings were being generated."
                )

            if quota_paused:
                for record in task_iterator:
                    if estimate_tokens(record.formatted_text) > MAX_INPUT_TOKENS:
                        continue
                    mark_existing_as_skipped(record)
                    checkpoint(record.line_number)

            counts = store.run_item_counts(
                run_id,
                self.embedding_space_id,
                source_hash,
            )
            failed = counts["failed"]
            pending_count = max(
                0,
                scan.total_records
                - counts["completed"]
                - counts["skipped"]
                - failed,
            )
            limited = limit is not None and pending_count > 0
            stale_marked = 0
            if not limited and failed == 0 and not quota_paused:
                stale_marked += store.mark_stale_embeddings(
                    self.embedding_space_id,
                    run_id,
                )

            if quota_paused:
                run_status = "quota_exhausted"
            elif failed and pending_count:
                run_status = "partial_with_errors"
            elif failed:
                run_status = "completed_with_errors"
            elif pending_count:
                run_status = "partial"
            else:
                run_status = "completed"
            store.checkpoint(
                run_id,
                scan.total_records,
                counts["completed"],
                counts["skipped"],
                failed,
                pending_count,
                None if request_attempts_persisted else api_requests,
                None if request_attempts_persisted else retry_count,
                max(checkpoint_line, scan.total_records),
                prior_duration + time.perf_counter() - run_started_monotonic,
            )
            store.finish_run(run_id, run_status)
            _write_failures(
                failures_path,
                store.iter_failures(self.embedding_space_id, source_hash),
            )
            manifest = _build_run_manifest(
                repository_id=repository_id,
                source_hash=source_hash,
                scan=scan,
                store=store,
                storage_path=storage_path,
                run_id=run_id,
                run_started_at=run_started_at,
                duration=prior_duration
                + time.perf_counter()
                - run_started_monotonic,
                resumed=resumed,
                force_rebuild=force_rebuild,
                run_status=run_status,
                corrupt_existing_records=corrupt_existing_records,
                stale_marked=stale_marked,
            )
            store.close()
        except KeyboardInterrupt:
            cancel = getattr(self.client, "cancel_pending_requests", None)
            if callable(cancel):
                cancel()
            finish_interrupted()
            raise
        except Exception:
            finish_interrupted()
            raise

        manifest["storage_size_bytes"] = _storage_size(storage_path)
        _write_json_atomic(
            storage_path.parent / "embedding_manifest.json",
            manifest,
        )
        return manifest


def _selected_chunks(
    chunks_path: Path,
    repository_id: str,
    seen_ids: set[str],
    limit: int | None,
) -> Iterator[ChunkRecord]:
    selected_count = 0
    for line_number, data, error in _jsonl_records(chunks_path):
        if error is not None or data is None:
            continue
        chunk_id = data.get("chunk_id")
        if isinstance(chunk_id, str):
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
        if _validate_chunk_data(data) is not None:
            continue
        try:
            formatted_text = format_document(data, repository_id)
        except ValueError:
            continue
        selected_count += 1
        if limit is not None and selected_count > limit:
            return
        formatted_tokens = estimate_tokens(formatted_text)
        if formatted_tokens > MAX_INPUT_TOKENS:
            continue
        estimate = data.get("estimated_tokens")
        if not isinstance(estimate, int):
            estimate = estimate_tokens(data["content"])
        yield ChunkRecord(
            line_number=line_number,
            data=data,
            formatted_text=formatted_text,
            content_hash=hashlib.sha256(
                formatted_text.encode("utf-8")
            ).hexdigest(),
            estimated_tokens=estimate,
            formatted_estimated_tokens=formatted_tokens,
        )


def _jsonl_records(
    path: Path,
) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    with path.open("rb") as source:
        for line_number, raw in enumerate(source, start=1):
            if not raw.strip():
                continue
            try:
                decoded = raw.decode("utf-8")
                value = json.loads(decoded)
            except (UnicodeDecodeError, json.JSONDecodeError):
                yield line_number, None, "Invalid JSONL record."
                continue
            if not isinstance(value, dict):
                yield line_number, None, "JSONL record must be an object."
                continue
            yield line_number, value, None


def _validate_chunk_data(data: dict[str, Any]) -> str | None:
    chunk_id = data.get("chunk_id")
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        return "Chunk ID must be a non-empty string."
    if chunk_id != chunk_id.strip():
        return "Chunk ID must not contain surrounding whitespace."
    content = data.get("content")
    if not isinstance(content, str) or not content.strip():
        return "Chunk content must be a non-empty string."
    source_type = data.get("source_type")
    if not isinstance(source_type, str) or source_type not in {
        "code",
        "documentation",
    }:
        return "Chunk source_type must be 'code' or 'documentation'."
    if not isinstance(data.get("file_path"), str) or not data["file_path"].strip():
        return "Chunk file_path must be a non-empty string."

    for field_name, minimum in (
        ("start_line", 1),
        ("end_line", 1),
        ("part_index", 0),
        ("total_parts", 1),
    ):
        value = data.get(field_name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < minimum
        ):
            return f"{field_name} metadata must be an integer >= {minimum}."
    if data["end_line"] < data["start_line"]:
        return "end_line must not be less than start_line."
    if data["part_index"] >= data["total_parts"]:
        return "part_index must be less than total_parts."

    estimated = data.get("estimated_tokens")
    if estimated is not None and (
        isinstance(estimated, bool)
        or not isinstance(estimated, int)
        or estimated < 0
    ):
        return "estimated_tokens must be a non-negative integer."

    string_fields = (
        "language",
        "entity_type",
        "entity_name",
        "qualified_name",
        "document_format",
        "section_title",
        "entity_id",
        "parent_scope",
        "signature",
    )
    for field_name in string_fields:
        value = data.get(field_name)
        if value is not None and not isinstance(value, str):
            return f"{field_name} metadata must be a string or null."

    section_path = data.get("section_path")
    if section_path is not None and (
        not isinstance(section_path, list)
        or any(not isinstance(part, str) for part in section_path)
    ):
        return "section_path metadata must be a list of strings."
    return None


def _record_scan_failure(
    store: EmbeddingStore | None,
    space_id: str,
    source_hash: str,
    line_number: int,
    chunk_id: str | None,
    reason: str,
) -> None:
    if store is not None:
        store.record_failure(
            space_id,
            source_hash,
            line_number,
            chunk_id,
            reason,
        )
        _write_failures(
            store.path.parent / "embedding_failures.jsonl",
            store.iter_failures(space_id, source_hash),
        )


def _repository_id(directory: Path) -> str:
    manifest_path = directory / "file_manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Could not read repository file manifest.") from exc
        if isinstance(manifest, dict):
            repository_id = manifest.get("repository_id")
            if isinstance(repository_id, str) and repository_id.strip():
                return repository_id
    return directory.name


def _embedding_space_id(
    model_name: str,
    dimension: int,
    document_version: str,
    query_version: str,
) -> str:
    identity = json.dumps(
        {
            "model_name": model_name,
            "dimension": dimension,
            "document_format_version": document_version,
            "query_format_version": query_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token_bucket(tokens: int) -> str:
    if tokens <= 256:
        return "0-256"
    if tokens <= 512:
        return "257-512"
    if tokens <= 1024:
        return "513-1024"
    if tokens <= 2048:
        return "1025-2048"
    if tokens <= 4096:
        return "2049-4096"
    if tokens <= MAX_INPUT_TOKENS:
        return "4097-8192"
    return "over-8192"


def _string_value(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    return value if isinstance(value, str) else None


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _storage_size(path: Path) -> int:
    return path.stat().st_size if path.exists() else 0


def _build_run_manifest(
    *,
    repository_id: str,
    source_hash: str,
    scan: ScanSummary,
    store: EmbeddingStore,
    storage_path: Path,
    run_id: str,
    run_started_at: str,
    duration: float,
    resumed: bool,
    force_rebuild: bool,
    run_status: str,
    corrupt_existing_records: int,
    stale_marked: int,
) -> dict[str, Any]:
    run = store.run_record(run_id)
    if run is None:
        raise RuntimeError(f"Embedding run disappeared before finalization: {run_id}")
    space = store.connection.execute(
        """
        SELECT model_name, output_dimension
        FROM embedding_spaces WHERE embedding_space_id = ?
        """,
        (run["embedding_space_id"],),
    ).fetchone()
    if space is None:
        raise RuntimeError("Embedding space metadata disappeared before finalization.")
    counts = store.run_item_counts(
        run_id,
        str(run["embedding_space_id"]),
        source_hash,
    )
    pending = max(
        0,
        scan.total_records
        - counts["completed"]
        - counts["skipped"]
        - counts["failed"],
    )
    stored_summary = store.summary(str(run["embedding_space_id"]))
    stored_current = counts["completed"] + counts["skipped"]
    return {
        "repository_id": repository_id,
        "source_chunk_manifest_hash": source_hash,
        "model_name": space["model_name"],
        "output_dimension": space["output_dimension"],
        "embedding_space_id": run["embedding_space_id"],
        "document_format_version": DOCUMENT_FORMAT_VERSION,
        "query_format_version": QUERY_FORMAT_VERSION,
        **scan.manifest(),
        "completed_embeddings": counts["completed"],
        "newly_generated_embeddings": counts["completed"],
        "skipped_embeddings": counts["skipped"],
        "stored_embeddings": stored_current,
        "valid_embeddings": stored_current,
        "storage_rows": stored_summary["stored_embeddings"],
        "failed_embeddings": counts["failed"],
        "pending_embeddings": pending,
        "api_request_count": int(run["api_request_count"]),
        "retry_count": int(run["retry_count"]),
        "effective_concurrency": run["effective_concurrency"],
        "min_request_interval_seconds": run[
            "min_request_interval_seconds"
        ],
        "actual_tokens": store.actual_tokens_for_run(
            str(run["embedding_space_id"]),
            run_id,
        ),
        "start_time": run_started_at,
        "completion_time": _utc_now(),
        "duration_seconds": round(duration, 6),
        "storage_size_bytes": _storage_size(storage_path),
        "run_status": run_status,
        "run_id": run_id,
        "last_checkpoint": {
            "line_number": int(run["last_line_number"]),
            "updated_at": run["updated_at"],
        },
        "resumed": resumed,
        "force_rebuild": force_rebuild,
        "corrupt_existing_records_regenerated": corrupt_existing_records,
        "stale_embeddings_marked": stale_marked,
        "stale_embeddings": stored_summary["stale_embeddings"],
    }


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    _atomic_write(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _write_failures(
    path: Path,
    failures: Iterator[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    has_records = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temp_name = temporary.name
            for failure in failures:
                temporary.write(
                    json.dumps(failure, ensure_ascii=False, sort_keys=True) + "\n"
                )
                has_records = True
        if has_records:
            os.replace(temp_name, path)
            temp_name = None
        elif path.exists():
            path.unlink()
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(content)
            temp_name = temporary.name
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)
