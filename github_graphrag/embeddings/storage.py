from __future__ import annotations

import json
import sqlite3
import struct
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

from github_graphrag.embeddings.client import (
    EmbeddingValidationError,
    validate_vector_values,
)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def serialize_vector(vector: tuple[float, ...]) -> bytes:
    """Encode a normalized vector as little-endian IEEE-754 float32."""

    validated = validate_vector_values(vector, len(vector))
    return struct.pack(f"<{len(validated)}f", *validated)


def deserialize_vector(
    vector_blob: bytes | bytearray | memoryview,
    dimension: int,
) -> tuple[float, ...]:
    if not isinstance(vector_blob, (bytes, bytearray, memoryview)):
        raise TypeError("Stored vector is not a binary blob.")
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise TypeError("Stored vector dimension is invalid.")
    if dimension <= 0 or len(vector_blob) != dimension * 4:
        raise ValueError("Stored vector byte length does not match dimension.")
    values = struct.unpack(f"<{dimension}f", bytes(vector_blob))
    return validate_vector_values(values, dimension)


class EmbeddingStore:
    """SQLite persistence for embedding spaces, vectors, failures, and runs."""

    def __init__(self, path: str | Path, read_only: bool = False) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self._closed = False
        if read_only:
            if not self.path.is_file():
                raise FileNotFoundError(f"Embedding database not found: {self.path}")
            self.connection = sqlite3.connect(
                f"{self.path.resolve().as_uri()}?mode=ro",
                uri=True,
                timeout=30,
            )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.connection = sqlite3.connect(self.path, timeout=30)
            self.connection.row_factory = sqlite3.Row
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.execute("PRAGMA synchronous=FULL")
            self.connection.execute("PRAGMA foreign_keys=ON")
            self._create_schema()
        self.connection.row_factory = sqlite3.Row

    def close(self) -> None:
        if self._closed:
            return
        if not self.read_only:
            self.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.connection.close()
        self._closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _create_schema(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS embedding_spaces (
                embedding_space_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                output_dimension INTEGER NOT NULL CHECK(output_dimension > 0),
                document_format_version TEXT NOT NULL,
                query_format_version TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS embeddings (
                embedding_space_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                vector_blob BLOB NOT NULL,
                dimension INTEGER NOT NULL CHECK(dimension > 0),
                model_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                language TEXT,
                source_type TEXT NOT NULL,
                entity_name TEXT,
                estimated_tokens INTEGER,
                actual_tokens INTEGER,
                created_at TEXT NOT NULL,
                last_seen_run_id TEXT,
                last_outcome TEXT,
                is_stale INTEGER NOT NULL DEFAULT 0 CHECK(is_stale IN (0, 1)),
                PRIMARY KEY (embedding_space_id, chunk_id),
                FOREIGN KEY (embedding_space_id)
                    REFERENCES embedding_spaces(embedding_space_id)
            );

            CREATE TABLE IF NOT EXISTS embedding_runs (
                run_id TEXT PRIMARY KEY,
                embedding_space_id TEXT NOT NULL,
                source_chunk_manifest_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                completed_at TEXT,
                total_chunks INTEGER NOT NULL DEFAULT 0,
                completed_embeddings INTEGER NOT NULL DEFAULT 0,
                skipped_embeddings INTEGER NOT NULL DEFAULT 0,
                failed_embeddings INTEGER NOT NULL DEFAULT 0,
                pending_embeddings INTEGER NOT NULL DEFAULT 0,
                api_request_count INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                last_line_number INTEGER NOT NULL DEFAULT 0,
                duration_seconds REAL NOT NULL DEFAULT 0,
                resumed_from_run_id TEXT,
                effective_concurrency INTEGER,
                min_request_interval_seconds REAL,
                FOREIGN KEY (embedding_space_id)
                    REFERENCES embedding_spaces(embedding_space_id)
            );

            CREATE TABLE IF NOT EXISTS embedding_failures (
                embedding_space_id TEXT NOT NULL,
                source_chunk_manifest_hash TEXT NOT NULL,
                line_number INTEGER NOT NULL,
                chunk_id TEXT,
                reason TEXT NOT NULL,
                request_count INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                status_code INTEGER,
                sdk_exception_type TEXT,
                provider_message TEXT,
                retryable INTEGER,
                retry_after_seconds REAL,
                attempt_number INTEGER,
                failure_timestamp TEXT,
                quota_scope TEXT,
                run_id TEXT,
                PRIMARY KEY (
                    embedding_space_id,
                    source_chunk_manifest_hash,
                    line_number
                ),
                FOREIGN KEY (embedding_space_id)
                    REFERENCES embedding_spaces(embedding_space_id)
            );

            CREATE TABLE IF NOT EXISTS embedding_failure_history (
                embedding_space_id TEXT NOT NULL,
                source_chunk_manifest_hash TEXT NOT NULL,
                line_number INTEGER NOT NULL,
                run_id TEXT NOT NULL DEFAULT '',
                chunk_id TEXT,
                reason TEXT NOT NULL,
                request_count INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                status_code INTEGER,
                sdk_exception_type TEXT,
                provider_message TEXT,
                retryable INTEGER,
                retry_after_seconds REAL,
                attempt_number INTEGER,
                failure_timestamp TEXT NOT NULL,
                quota_scope TEXT,
                PRIMARY KEY (
                    embedding_space_id,
                    source_chunk_manifest_hash,
                    line_number,
                    run_id
                ),
                FOREIGN KEY (embedding_space_id)
                    REFERENCES embedding_spaces(embedding_space_id)
            );

            CREATE TABLE IF NOT EXISTS embedding_request_attempts (
                run_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                attempt_number INTEGER NOT NULL CHECK(attempt_number > 0),
                started_at TEXT NOT NULL,
                PRIMARY KEY (run_id, chunk_id, attempt_number),
                FOREIGN KEY (run_id) REFERENCES embedding_runs(run_id)
            );

            CREATE INDEX IF NOT EXISTS idx_embeddings_file_path
                ON embeddings(file_path);
            CREATE INDEX IF NOT EXISTS idx_embeddings_language
                ON embeddings(language);
            CREATE INDEX IF NOT EXISTS idx_embeddings_source_type
                ON embeddings(source_type);
            CREATE INDEX IF NOT EXISTS idx_embeddings_space_stale
                ON embeddings(embedding_space_id, is_stale);
            CREATE INDEX IF NOT EXISTS idx_embedding_runs_space_status
                ON embedding_runs(embedding_space_id, status, updated_at);
            CREATE INDEX IF NOT EXISTS idx_failure_history_space_time
                ON embedding_failure_history(embedding_space_id, failure_timestamp);
            """
        )
        self._migrate_schema()
        self.connection.commit()

    def _migrate_schema(self) -> None:
        additions = {
            "embeddings": {"last_outcome": "TEXT"},
            "embedding_runs": {
                "effective_concurrency": "INTEGER",
                "min_request_interval_seconds": "REAL",
            },
            "embedding_failures": {
                "status_code": "INTEGER",
                "sdk_exception_type": "TEXT",
                "provider_message": "TEXT",
                "retryable": "INTEGER",
                "retry_after_seconds": "REAL",
                "attempt_number": "INTEGER",
                "failure_timestamp": "TEXT",
                "quota_scope": "TEXT",
                "run_id": "TEXT",
            },
            "embedding_failure_history": {"quota_scope": "TEXT"},
        }
        for table, columns in additions.items():
            existing = {
                row["name"]
                for row in self.connection.execute(f"PRAGMA table_info({table})")
            }
            for name, definition in columns.items():
                if name not in existing:
                    self.connection.execute(
                        f"ALTER TABLE {table} ADD COLUMN {name} {definition}"
                    )

        self.connection.execute(
            """
            INSERT OR IGNORE INTO embedding_failure_history (
                embedding_space_id, source_chunk_manifest_hash, line_number,
                run_id, chunk_id, reason, request_count, retry_count,
                status_code, sdk_exception_type, provider_message, retryable,
                retry_after_seconds, attempt_number, failure_timestamp,
                quota_scope
            )
            SELECT embedding_space_id, source_chunk_manifest_hash, line_number,
                   COALESCE(run_id, ''), chunk_id, reason, request_count,
                   retry_count, status_code, sdk_exception_type,
                   provider_message, retryable, retry_after_seconds,
                   attempt_number, COALESCE(failure_timestamp, updated_at),
                   quota_scope
            FROM embedding_failures
            """
        )

    def ensure_space(
        self,
        embedding_space_id: str,
        model_name: str,
        dimension: int,
        document_format_version: str,
        query_format_version: str,
        metadata: dict[str, Any],
    ) -> None:
        self._ensure_writable()
        self.connection.execute(
            """
            INSERT OR IGNORE INTO embedding_spaces (
                embedding_space_id, model_name, output_dimension,
                document_format_version, query_format_version,
                metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                embedding_space_id,
                model_name,
                dimension,
                document_format_version,
                query_format_version,
                json.dumps(metadata, sort_keys=True),
                utc_now(),
            ),
        )
        row = self.connection.execute(
            """
            SELECT model_name, output_dimension, document_format_version,
                   query_format_version
            FROM embedding_spaces WHERE embedding_space_id = ?
            """,
            (embedding_space_id,),
        ).fetchone()
        expected = (
            model_name,
            dimension,
            document_format_version,
            query_format_version,
        )
        if row is None or tuple(row) != expected:
            raise ValueError("Embedding space ID conflicts with its configuration.")
        self.connection.commit()

    def start_run(
        self,
        run_id: str,
        embedding_space_id: str,
        source_hash: str,
        total_chunks: int,
        resume: bool,
        started_at: str,
        effective_concurrency: int | None = None,
        min_request_interval_seconds: float | None = None,
    ) -> tuple[str, str, bool, float]:
        self._ensure_writable()
        resumed_from_run_id = None
        if resume:
            previous = self.connection.execute(
                """
                SELECT run_id, status FROM embedding_runs
                WHERE embedding_space_id = ?
                  AND source_chunk_manifest_hash = ?
                  AND status IN (
                      'running', 'interrupted', 'partial',
                      'completed_with_errors', 'partial_with_errors',
                      'quota_exhausted'
                  )
                ORDER BY updated_at DESC LIMIT 1
                """,
                (embedding_space_id, source_hash),
            ).fetchone()
            if previous is not None:
                resumed_from_run_id = str(previous["run_id"])
                self.connection.execute(
                    """
                    UPDATE embedding_runs SET status = 'interrupted', updated_at = ?
                    WHERE run_id = ? AND status = 'running'
                    """,
                    (utc_now(), resumed_from_run_id),
                )

        updated_at = utc_now()
        self.connection.execute(
            """
            INSERT INTO embedding_runs (
                run_id, embedding_space_id, source_chunk_manifest_hash,
                status, started_at, updated_at, total_chunks, pending_embeddings,
                resumed_from_run_id, effective_concurrency,
                min_request_interval_seconds
            ) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                embedding_space_id,
                source_hash,
                started_at,
                updated_at,
                total_chunks,
                total_chunks,
                resumed_from_run_id,
                effective_concurrency,
                min_request_interval_seconds,
            ),
        )
        self.connection.commit()
        return run_id, started_at, resumed_from_run_id is not None, 0.0

    def checkpoint(
        self,
        run_id: str,
        total_chunks: int,
        completed: int,
        skipped: int,
        failed: int,
        pending: int,
        requests: int | None,
        retries: int | None,
        line_number: int,
        duration_seconds: float,
    ) -> None:
        self._ensure_writable()
        self.connection.execute(
            """
            UPDATE embedding_runs
            SET updated_at = ?, total_chunks = ?, completed_embeddings = ?,
                skipped_embeddings = ?, failed_embeddings = ?,
                pending_embeddings = ?,
                api_request_count = COALESCE(?, api_request_count),
                retry_count = COALESCE(?, retry_count),
                last_line_number = ?, duration_seconds = ?
            WHERE run_id = ?
            """,
            (
                utc_now(),
                total_chunks,
                completed,
                skipped,
                failed,
                pending,
                requests,
                retries,
                line_number,
                duration_seconds,
                run_id,
            ),
        )
        self.connection.commit()

    def finish_run(self, run_id: str, status: str) -> None:
        self._ensure_writable()
        self.connection.execute(
            """
            UPDATE embedding_runs
            SET status = ?, updated_at = ?, completed_at = ?
            WHERE run_id = ?
            """,
            (status, utc_now(), utc_now(), run_id),
        )
        self.connection.commit()

    def get_embedding(
        self,
        embedding_space_id: str,
        chunk_id: str,
        content_hash: str,
        model_name: str,
        dimension: int,
    ) -> tuple[tuple[float, ...] | None, str | None]:
        row = self.connection.execute(
            """
            SELECT content_hash, vector_blob, dimension, model_name
            FROM embeddings
            WHERE embedding_space_id = ? AND chunk_id = ?
            """,
            (embedding_space_id, chunk_id),
        ).fetchone()
        if row is None:
            return None, None
        if row["content_hash"] != content_hash:
            return None, None
        if row["model_name"] != model_name or row["dimension"] != dimension:
            return None, "Stored metadata does not match embedding configuration."
        try:
            vector = deserialize_vector(row["vector_blob"], dimension)
        except (EmbeddingValidationError, TypeError, ValueError, struct.error) as exc:
            return None, str(exc)
        return vector, None

    def mark_seen(
        self,
        embedding_space_id: str,
        chunk_id: str,
        run_id: str,
        file_path: str,
        language: str | None,
        source_type: str,
        entity_name: str | None,
        estimated_tokens: int | None,
    ) -> None:
        self._ensure_writable()
        self.connection.execute(
            """
            UPDATE embeddings
            SET last_seen_run_id = ?, is_stale = 0, file_path = ?,
                language = ?, source_type = ?, entity_name = ?,
                last_outcome = 'skipped',
                estimated_tokens = ?
            WHERE embedding_space_id = ? AND chunk_id = ?
            """,
            (
                run_id,
                file_path,
                language,
                source_type,
                entity_name,
                estimated_tokens,
                embedding_space_id,
                chunk_id,
            ),
        )
        self.connection.commit()

    def mark_stale_if_changed(
        self,
        embedding_space_id: str,
        chunk_id: str,
        current_content_hash: str,
    ) -> int:
        self._ensure_writable()
        cursor = self.connection.execute(
            """
            UPDATE embeddings SET is_stale = 1
            WHERE embedding_space_id = ? AND chunk_id = ?
              AND content_hash != ? AND is_stale = 0
            """,
            (embedding_space_id, chunk_id, current_content_hash),
        )
        if cursor.rowcount:
            self.connection.commit()
        return cursor.rowcount

    def mark_stale(self, embedding_space_id: str, chunk_id: str) -> None:
        self._ensure_writable()
        self.connection.execute(
            """
            UPDATE embeddings SET is_stale = 1
            WHERE embedding_space_id = ? AND chunk_id = ?
            """,
            (embedding_space_id, chunk_id),
        )
        self.connection.commit()

    def stored_actual_tokens(
        self,
        embedding_space_id: str,
        chunk_id: str,
    ) -> int | None:
        row = self.connection.execute(
            """
            SELECT actual_tokens FROM embeddings
            WHERE embedding_space_id = ? AND chunk_id = ?
            """,
            (embedding_space_id, chunk_id),
        ).fetchone()
        return int(row["actual_tokens"]) if row and row["actual_tokens"] is not None else None

    def store_embedding(
        self,
        embedding_space_id: str,
        chunk_id: str,
        content_hash: str,
        vector: tuple[float, ...],
        model_name: str,
        file_path: str,
        language: str | None,
        source_type: str,
        entity_name: str | None,
        estimated_tokens: int | None,
        actual_tokens: int | None,
        run_id: str,
    ) -> None:
        self._ensure_writable()
        space = self.connection.execute(
            """
            SELECT model_name, output_dimension FROM embedding_spaces
            WHERE embedding_space_id = ?
            """,
            (embedding_space_id,),
        ).fetchone()
        if space is None:
            raise ValueError("Embedding space is not registered.")
        if space["model_name"] != model_name:
            raise ValueError("Embedding model does not match the embedding space.")
        vector = validate_vector_values(vector, space["output_dimension"])
        vector_blob = serialize_vector(vector)
        self.connection.execute(
            """
            INSERT INTO embeddings (
                embedding_space_id, chunk_id, content_hash, vector_blob,
                dimension, model_name, file_path, language, source_type,
                entity_name, estimated_tokens, actual_tokens, created_at,
                last_seen_run_id, last_outcome, is_stale
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'completed', 0)
            ON CONFLICT(embedding_space_id, chunk_id) DO UPDATE SET
                content_hash = excluded.content_hash,
                vector_blob = excluded.vector_blob,
                dimension = excluded.dimension,
                model_name = excluded.model_name,
                file_path = excluded.file_path,
                language = excluded.language,
                source_type = excluded.source_type,
                entity_name = excluded.entity_name,
                estimated_tokens = excluded.estimated_tokens,
                actual_tokens = excluded.actual_tokens,
                created_at = excluded.created_at,
                last_seen_run_id = excluded.last_seen_run_id,
                last_outcome = 'completed',
                is_stale = 0
            """,
            (
                embedding_space_id,
                chunk_id,
                content_hash,
                vector_blob,
                len(vector),
                model_name,
                file_path,
                language,
                source_type,
                entity_name,
                estimated_tokens,
                actual_tokens,
                utc_now(),
                run_id,
            ),
        )
        self.connection.commit()

    def record_failure(
        self,
        embedding_space_id: str,
        source_hash: str,
        line_number: int,
        chunk_id: str | None,
        reason: str,
        request_count: int = 0,
        retry_count: int = 0,
        *,
        status_code: int | None = None,
        sdk_exception_type: str | None = None,
        provider_message: str | None = None,
        retryable: bool | None = None,
        retry_after_seconds: float | None = None,
        attempt_number: int | None = None,
        failure_timestamp: str | None = None,
        quota_scope: str | None = None,
        run_id: str | None = None,
    ) -> None:
        self._ensure_writable()
        timestamp = failure_timestamp or utc_now()
        self.connection.execute(
            """
            INSERT INTO embedding_failures (
                embedding_space_id, source_chunk_manifest_hash, line_number,
                chunk_id, reason, request_count, retry_count, updated_at,
                status_code, sdk_exception_type, provider_message, retryable,
                retry_after_seconds, attempt_number, failure_timestamp,
                quota_scope, run_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(
                embedding_space_id, source_chunk_manifest_hash, line_number
            ) DO UPDATE SET
                chunk_id = excluded.chunk_id,
                reason = excluded.reason,
                request_count = excluded.request_count,
                retry_count = excluded.retry_count,
                updated_at = excluded.updated_at,
                status_code = excluded.status_code,
                sdk_exception_type = excluded.sdk_exception_type,
                provider_message = excluded.provider_message,
                retryable = excluded.retryable,
                retry_after_seconds = excluded.retry_after_seconds,
                attempt_number = excluded.attempt_number,
                failure_timestamp = excluded.failure_timestamp,
                quota_scope = excluded.quota_scope,
                run_id = excluded.run_id
            """,
            (
                embedding_space_id,
                source_hash,
                line_number,
                chunk_id,
                reason,
                request_count,
                retry_count,
                timestamp,
                status_code,
                sdk_exception_type,
                provider_message,
                None if retryable is None else int(retryable),
                retry_after_seconds,
                attempt_number,
                timestamp,
                quota_scope,
                run_id,
            ),
        )
        if run_id is not None:
            self.connection.execute(
                """
                INSERT OR IGNORE INTO embedding_failure_history (
                    embedding_space_id, source_chunk_manifest_hash,
                    line_number, run_id, chunk_id, reason, request_count,
                    retry_count, status_code, sdk_exception_type,
                    provider_message, retryable, retry_after_seconds,
                    attempt_number, failure_timestamp, quota_scope
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    embedding_space_id,
                    source_hash,
                    line_number,
                    run_id,
                    chunk_id,
                    reason,
                    request_count,
                    retry_count,
                    status_code,
                    sdk_exception_type,
                    provider_message,
                    None if retryable is None else int(retryable),
                    retry_after_seconds,
                    attempt_number,
                    timestamp,
                    quota_scope,
                ),
            )
        self.connection.commit()

    def clear_failure(
        self,
        embedding_space_id: str,
        source_hash: str,
        line_number: int,
    ) -> int:
        self._ensure_writable()
        cursor = self.connection.execute(
            """
            DELETE FROM embedding_failures
            WHERE embedding_space_id = ?
              AND source_chunk_manifest_hash = ? AND line_number = ?
            """,
            (embedding_space_id, source_hash, line_number),
        )
        self.connection.commit()
        return cursor.rowcount

    def failure_count(
        self,
        embedding_space_id: str,
        source_hash: str,
    ) -> int:
        row = self.connection.execute(
            """
            SELECT COUNT(*)
            FROM embedding_failures
            WHERE embedding_space_id = ? AND source_chunk_manifest_hash = ?
            """,
            (embedding_space_id, source_hash),
        ).fetchone()
        return int(row[0])

    def iter_failures(
        self,
        embedding_space_id: str,
        source_hash: str,
    ) -> Iterator[dict[str, Any]]:
        cursor = self.connection.execute(
            """
            SELECT line_number, chunk_id, reason, request_count, retry_count,
                   status_code, sdk_exception_type, provider_message, retryable,
                   retry_after_seconds, attempt_number, failure_timestamp,
                   quota_scope, run_id
            FROM embedding_failures
            WHERE embedding_space_id = ? AND source_chunk_manifest_hash = ?
            ORDER BY line_number
            """,
            (embedding_space_id, source_hash),
        )
        for row in cursor:
            yield dict(row)

    def record_request_attempt(
        self,
        run_id: str,
        chunk_id: str,
        attempt_number: int,
    ) -> None:
        self._ensure_writable()
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO embedding_request_attempts (
                        run_id, chunk_id, attempt_number, started_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    (run_id, chunk_id, attempt_number, utc_now()),
                )
                if cursor.rowcount:
                    updated = connection.execute(
                        """
                        UPDATE embedding_runs
                        SET api_request_count = api_request_count + 1,
                            retry_count = retry_count + ?,
                            updated_at = ?
                        WHERE run_id = ?
                        """,
                        (int(attempt_number > 1), utc_now(), run_id),
                    )
                    if updated.rowcount != 1:
                        raise ValueError(f"Embedding run not found: {run_id}")
        finally:
            connection.close()

    def run_item_counts(
        self,
        run_id: str,
        embedding_space_id: str,
        source_hash: str,
    ) -> dict[str, int]:
        rows = self.connection.execute(
            """
            SELECT last_outcome, COUNT(*) AS count
            FROM embeddings
            WHERE embedding_space_id = ? AND last_seen_run_id = ?
            GROUP BY last_outcome
            """,
            (embedding_space_id, run_id),
        ).fetchall()
        counts = {str(row["last_outcome"]): int(row["count"]) for row in rows}
        return {
            "completed": counts.get("completed", 0),
            "skipped": counts.get("skipped", 0),
            "failed": self.failure_count(embedding_space_id, source_hash),
        }

    def latest_run(self) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM embedding_runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row is not None else None

    def run_record(self, run_id: str) -> dict[str, Any] | None:
        row = self.connection.execute(
            "SELECT * FROM embedding_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def actual_tokens_for_run(
        self,
        embedding_space_id: str,
        run_id: str,
    ) -> dict[str, int]:
        columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(embeddings)")
        }
        outcome_filter = (
            "AND (last_outcome = 'completed' OR last_outcome IS NULL)"
            if "last_outcome" in columns
            else ""
        )
        row = self.connection.execute(
            f"""
            SELECT COALESCE(SUM(actual_tokens), 0) AS total,
                   COUNT(actual_tokens) AS available_count
            FROM embeddings
            WHERE embedding_space_id = ? AND last_seen_run_id = ?
              {outcome_filter}
            """,
            (embedding_space_id, run_id),
        ).fetchone()
        return {
            "count": int(row["total"]),
            "available_count": int(row["available_count"]),
        }

    def statistics(self, fallback_total: int | None = None) -> dict[str, Any]:
        run = self.latest_run()
        space = None
        if run is not None:
            space_id = str(run["embedding_space_id"])
            source_hash = str(run["source_chunk_manifest_hash"])
            total = int(run["total_chunks"])
            run_id = str(run["run_id"])
        else:
            row = self.connection.execute(
                """
                SELECT embedding_space_id FROM embedding_spaces
                ORDER BY created_at DESC LIMIT 1
                """
            ).fetchone()
            space_id = str(row[0]) if row is not None else None
            source_hash = ""
            total = fallback_total or 0
            run_id = ""

        validation = self.validate_all()
        embedding_columns = {
            row["name"]
            for row in self.connection.execute("PRAGMA table_info(embeddings)")
        }
        outcome_filter = (
            "AND (last_outcome = 'completed' OR last_outcome IS NULL)"
            if "last_outcome" in embedding_columns
            else ""
        )
        if space_id is not None:
            space = self.connection.execute(
                """
                SELECT model_name, output_dimension
                FROM embedding_spaces WHERE embedding_space_id = ?
                """,
                (space_id,),
            ).fetchone()

        space_rows = 0
        stale = 0
        invalid_for_space = 0
        duplicates = int(validation["duplicate_chunk_embeddings"])
        if space_id is not None:
            counts = self.connection.execute(
                """
                SELECT COUNT(*) AS stored,
                       SUM(CASE WHEN is_stale = 1 THEN 1 ELSE 0 END) AS stale
                FROM embeddings WHERE embedding_space_id = ?
                """,
                (space_id,),
            ).fetchone()
            space_rows = int(counts["stored"] or 0)
            stale = int(counts["stale"] or 0)
            invalid_for_space = sum(
                1
                for item in validation["invalid_vectors"]
                if item["embedding_space_id"] == space_id
            )
            duplicates = int(
                self.connection.execute(
                    """
                    SELECT COUNT(*) FROM (
                        SELECT chunk_id FROM embeddings
                        WHERE embedding_space_id = ?
                        GROUP BY chunk_id HAVING COUNT(*) > 1
                    )
                    """,
                    (space_id,),
                ).fetchone()[0]
            )

        completed = int(run["completed_embeddings"]) if run else 0
        skipped = int(run["skipped_embeddings"]) if run else 0
        failures = self.failure_count(space_id, source_hash) if space_id else 0
        if run is not None and "last_outcome" in embedding_columns:
            outcome_rows = self.connection.execute(
                """
                SELECT last_outcome, COUNT(*) AS count
                FROM embeddings
                WHERE embedding_space_id = ? AND last_seen_run_id = ?
                GROUP BY last_outcome
                """,
                (space_id, run_id),
            ).fetchall()
            outcomes = {
                str(row["last_outcome"]): int(row["count"]) for row in outcome_rows
            }
            outcome_completed = outcomes.get("completed", 0)
            outcome_skipped = outcomes.get("skipped", 0)
            if outcome_completed + outcome_skipped > 0 or completed + skipped == 0:
                completed = outcome_completed
                skipped = outcome_skipped

        stored = completed + skipped
        if run is None:
            stored = max(0, space_rows - stale)
        pending = max(0, total - stored - failures)
        actual_tokens = {"count": 0, "available_count": 0}
        if space_id is not None:
            token_row = self.connection.execute(
                f"""
                SELECT COALESCE(SUM(actual_tokens), 0) AS total,
                       COUNT(actual_tokens) AS available_count
                FROM embeddings
                WHERE embedding_space_id = ?
                  AND (? = '' OR last_seen_run_id = ?)
                  {outcome_filter}
                """,
                (space_id, run_id, run_id),
            ).fetchone()
            actual_tokens = {
                "count": int(token_row["total"]),
                "available_count": int(token_row["available_count"]),
            }
        result: dict[str, Any] = {
            "total_chunks": total,
            "stored_embeddings": stored,
            "valid_embeddings": max(0, space_rows - invalid_for_space),
            "storage_rows": space_rows,
            "completed_embeddings": completed,
            "newly_generated_embeddings": completed,
            "skipped_embeddings": skipped,
            "failed_embeddings": failures,
            "pending_embeddings": pending,
            "stale_embeddings": stale,
            "duplicate_embeddings": duplicates,
            "api_request_count": int(run["api_request_count"]) if run else 0,
            "retry_count": int(run["retry_count"]) if run else 0,
            "effective_concurrency": (
                run.get("effective_concurrency") if run else None
            ),
            "min_request_interval_seconds": (
                run.get("min_request_interval_seconds") if run else None
            ),
            "latest_run_status": run["status"] if run else None,
            "run_status": run["status"] if run else None,
            "run_id": run["run_id"] if run else None,
            "start_time": run["started_at"] if run else None,
            "completion_time": run["completed_at"] if run else None,
            "duration_seconds": float(run["duration_seconds"]) if run else 0.0,
            "actual_tokens": actual_tokens,
            "last_checkpoint": (
                {
                    "line_number": int(run["last_line_number"]),
                    "updated_at": run["updated_at"],
                }
                if run
                else None
            ),
            "model_name": space["model_name"] if space else None,
            "output_dimension": int(space["output_dimension"]) if space else None,
            "embedding_space_id": space_id,
            "source_chunk_manifest_hash": source_hash or None,
            "integrity_check": validation["integrity_check"],
            "invalid_vectors": invalid_for_space,
        }
        return result

    def mark_stale_embeddings(
        self,
        embedding_space_id: str,
        run_id: str,
    ) -> int:
        self._ensure_writable()
        cursor = self.connection.execute(
            """
            UPDATE embeddings SET is_stale = 1
            WHERE embedding_space_id = ?
              AND (last_seen_run_id IS NULL OR last_seen_run_id != ?)
            """,
            (embedding_space_id, run_id),
        )
        self.connection.commit()
        return cursor.rowcount

    def summary(self, embedding_space_id: str) -> dict[str, int]:
        row = self.connection.execute(
            """
            SELECT COUNT(*) AS count,
                   SUM(CASE WHEN is_stale = 1 THEN 1 ELSE 0 END) AS stale
            FROM embeddings WHERE embedding_space_id = ?
            """,
            (embedding_space_id,),
        ).fetchone()
        return {
            "stored_embeddings": int(row["count"] or 0),
            "stale_embeddings": int(row["stale"] or 0),
        }

    def validate_all(self) -> dict[str, Any]:
        integrity = self.connection.execute("PRAGMA integrity_check").fetchone()[0]
        rows = self.connection.execute(
            """
            SELECT e.embedding_space_id, e.chunk_id, e.vector_blob, e.dimension,
                   s.output_dimension, s.model_name, e.model_name AS row_model
            FROM embeddings e
            LEFT JOIN embedding_spaces s
              ON s.embedding_space_id = e.embedding_space_id
            ORDER BY e.embedding_space_id, e.chunk_id
            """
        )
        invalid: list[dict[str, str]] = []
        dimension_counts: dict[str, int] = {}
        embedding_count = 0
        for row in rows:
            embedding_count += 1
            space_id = row["embedding_space_id"]
            dimension_counts[str(row["dimension"])] = (
                dimension_counts.get(str(row["dimension"]), 0) + 1
            )
            reason = None
            if row["output_dimension"] is None:
                reason = "Embedding space metadata is missing."
            elif row["dimension"] != row["output_dimension"]:
                reason = "Stored vector dimension differs from its embedding space."
            elif row["model_name"] != row["row_model"]:
                reason = "Stored model differs from its embedding space."
            else:
                try:
                    deserialize_vector(row["vector_blob"], row["dimension"])
                except (
                    EmbeddingValidationError,
                    TypeError,
                    ValueError,
                    struct.error,
                ) as exc:
                    reason = str(exc)
            if reason:
                invalid.append(
                    {
                        "embedding_space_id": space_id,
                        "chunk_id": row["chunk_id"],
                        "reason": reason,
                    }
                )

        duplicates = self.connection.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT embedding_space_id, chunk_id, COUNT(*) AS count
                FROM embeddings
                GROUP BY embedding_space_id, chunk_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        return {
            "integrity_check": integrity,
            "embedding_count": embedding_count,
            "valid_embedding_count": embedding_count - len(invalid),
            "duplicate_chunk_embeddings": int(duplicates),
            "dimension_counts": dimension_counts,
            "invalid_vectors": invalid,
            "valid": integrity == "ok" and not duplicates and not invalid,
        }

    def _ensure_writable(self) -> None:
        if self.read_only:
            raise RuntimeError("Embedding database was opened read-only.")
