import json
import math
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors
from pydantic import SecretStr

from github_graphrag.config import Settings
from github_graphrag.embeddings import cli as cli_module
from github_graphrag.embeddings import pipeline as pipeline_module
from github_graphrag.embeddings.cli import _read_stats
from github_graphrag.embeddings.client import (
    EmbeddingCancelledError,
    EmbeddingQuotaPausedError,
    EmbeddingRequestError,
    EmbeddingResult,
    EmbeddingValidationError,
    GeminiEmbeddingClient,
    RateLimitCoordinator,
    validate_vector_values,
)
from github_graphrag.embeddings.formatting import format_document, format_query
from github_graphrag.embeddings.pipeline import EmbeddingPipeline
from github_graphrag.embeddings.storage import (
    EmbeddingStore,
    deserialize_vector,
    serialize_vector,
)


def _unit_vector(dimension=4):
    return [1 / math.sqrt(dimension)] * dimension


def _response(values=None, actual_tokens=None):
    usage = (
        SimpleNamespace(total_token_count=actual_tokens)
        if actual_tokens is not None
        else None
    )
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=values or _unit_vector())],
        usage_metadata=usage,
    )


def _daily_quota_error(
    metric="generativelanguage.googleapis.com/generate_requests_per_day",
):
    return errors.APIError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded for this project.",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {
                                "quotaMetric": metric,
                                "quotaId": "GenerateRequestsPerDayPerProject",
                            }
                        ],
                    }
                ],
            }
        },
    )


class FakeModels:
    def __init__(self, responses=None):
        self.responses = list(responses or [])
        self.calls = []

    def embed_content(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0) if self.responses else _response()
        if isinstance(response, BaseException):
            raise response
        return response


class FakeClient:
    def __init__(self, responses=None):
        self.models = FakeModels(responses)


def _settings(**overrides):
    values = {
        "_env_file": None,
        "gemini_api_key": SecretStr("fake-test-key"),
        "gemini_embedding_model": "gemini-embedding-2",
        "gemini_embedding_dimension": 4,
        "gemini_embedding_max_concurrency": 2,
        "gemini_embedding_max_retries": 0,
        "gemini_embedding_request_timeout": 1.0,
        "gemini_embedding_query_task": "search result",
    }
    values.update(overrides)
    return Settings(**values)


def _chunk(chunk_id, content="def answer():\n    return 42", **overrides):
    record = {
        "chunk_id": chunk_id,
        "content": content,
        "source_type": "code",
        "file_path": "src/example.py",
        "start_line": 1,
        "end_line": 2,
        "part_index": 0,
        "total_parts": 1,
        "estimated_tokens": 12,
        "language": "python",
        "entity_type": "function",
        "entity_name": "answer",
        "qualified_name": "example.answer",
    }
    record.update(overrides)
    return record


def _write_chunks(directory: Path, records):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "chunks.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return path


def test_code_and_documentation_formatting_preserves_source_and_context():
    source = "def run():\n    return 'unchanged'"
    code = format_document(_chunk("code-1", content=source), "demo-repo")
    assert code == (
        "title: demo-repo | example.answer | function | python | "
        "src/example.py | text: " + source
    )

    docs = format_document(
        {
            "content": "# Usage\n\nInstall the package.",
            "source_type": "documentation",
            "file_path": "docs/guide.md",
            "section_title": "Usage",
            "section_path": ["Guide", "Usage"],
        },
        "demo-repo",
    )
    assert docs == (
        "title: demo-repo | Usage | docs/guide.md | "
        "text: # Usage\n\nInstall the package."
    )


def test_query_formatting_uses_supported_task_instructions():
    assert format_query("find the dispatcher", "code retrieval") == (
        "task: code retrieval | query: find the dispatcher"
    )
    assert format_query("search the docs", "general document search") == (
        "task: search result | query: search the docs"
    )
    with pytest.raises(ValueError, match="Query task"):
        format_query("find code", "classification")
    with pytest.raises(ValueError, match="non-empty"):
        format_query("  ")


def test_settings_defaults_and_configurable_embedding_environment(monkeypatch):
    monkeypatch.setenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-2")
    monkeypatch.setenv("GEMINI_EMBEDDING_DIMENSION", "512")
    monkeypatch.setenv("GEMINI_EMBEDDING_MAX_CONCURRENCY", "7")
    monkeypatch.setenv("GEMINI_EMBEDDING_MAX_RETRIES", "5")
    monkeypatch.setenv("GEMINI_EMBEDDING_REQUEST_TIMEOUT", "45")
    monkeypatch.setenv("GEMINI_EMBEDDING_MIN_REQUEST_INTERVAL", "0.25")
    monkeypatch.setenv("GEMINI_EMBEDDING_RETRY_BACKOFF_BASE_SECONDS", "2")
    monkeypatch.setenv("GEMINI_EMBEDDING_RETRY_BACKOFF_MAX_SECONDS", "8")
    monkeypatch.setenv("GEMINI_EMBEDDING_QUOTA_PAUSE_EXIT_NONZERO", "true")
    settings = Settings(_env_file=None)
    assert settings.gemini_embedding_dimension == 512
    assert settings.embedding_dimension == 512
    assert settings.gemini_embedding_max_concurrency == 7
    assert settings.gemini_embedding_max_retries == 5
    assert settings.gemini_embedding_request_timeout == 45
    assert settings.gemini_embedding_min_request_interval == 0.25
    assert settings.gemini_embedding_retry_backoff_base_seconds == 2
    assert settings.gemini_embedding_retry_backoff_max_seconds == 8
    assert settings.gemini_embedding_quota_pause_exit_nonzero

    monkeypatch.delenv("GEMINI_EMBEDDING_DIMENSION")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "768")
    assert Settings(_env_file=None).gemini_embedding_dimension == 768
    assert (
        Settings(_env_file=None, embedding_dimension=256).gemini_embedding_dimension
        == 256
    )
    assert Settings(_env_file=None).gemini_embedding_max_concurrency == 7


def test_settings_default_to_conservative_bounded_concurrency():
    settings = Settings(_env_file=None)
    assert settings.gemini_embedding_max_concurrency == 1
    with pytest.raises(ValueError):
        Settings(_env_file=None, gemini_embedding_max_concurrency=0)
    with pytest.raises(ValueError):
        Settings(_env_file=None, gemini_embedding_max_concurrency=33)
    with pytest.raises(ValueError):
        Settings(_env_file=None, gemini_embedding_min_request_interval=-0.1)
    with pytest.raises(ValueError):
        Settings(_env_file=None, gemini_embedding_dimension=0)
    with pytest.raises(ValueError):
        Settings(_env_file=None, gemini_embedding_request_timeout=0)
    with pytest.raises(ValueError):
        Settings(
            _env_file=None,
            gemini_embedding_retry_backoff_max_seconds=0.5,
            gemini_embedding_retry_backoff_base_seconds=1,
        )


def test_embedding_sdk_client_uses_timeout_without_hidden_retries(monkeypatch):
    import github_graphrag.clients.gemini as gemini_module

    created = {}

    def fake_client(**kwargs):
        created.update(kwargs)
        return SimpleNamespace()

    gemini_module.get_gemini_embedding_client.cache_clear()
    monkeypatch.setattr(gemini_module, "get_settings", lambda: _settings())
    monkeypatch.setattr(gemini_module.genai, "Client", fake_client)
    try:
        gemini_module.get_gemini_embedding_client()
    finally:
        gemini_module.get_gemini_embedding_client.cache_clear()

    assert created["http_options"].timeout == 1000
    assert created["http_options"].retry_options.attempts == 1


def test_client_parses_response_and_requests_configured_dimension():
    sdk_client = FakeClient([_response(actual_tokens=19)])
    result = GeminiEmbeddingClient(
        dimension=4,
        client=sdk_client,
    ).embed_document("title: example | text: content")

    assert result.dimension == 4
    assert result.model_name == "gemini-embedding-2"
    assert result.task == "document"
    assert result.actual_tokens == 19
    assert sdk_client.models.calls[0]["config"].output_dimensionality == 4
    assert sdk_client.models.calls[0]["config"].task_type is None
    assert isinstance(sdk_client.models.calls[0]["contents"], str)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([1.0, 0.0], "dimension mismatch"),
        ([float("nan"), 0.0, 0.0, 0.0], "non-finite"),
        ([float("inf"), 0.0, 0.0, 0.0], "non-finite"),
        ([], "empty"),
        ([0.0, 0.0, 0.0, 0.0], "zero vector"),
        ([1.0, 1.0, 1.0, 1.0], "unit-normalized"),
    ],
)
def test_vector_validation_rejects_malformed_values(values, message):
    with pytest.raises(EmbeddingValidationError, match=message):
        validate_vector_values(values, 4)


def test_client_rejects_missing_or_multiple_response_vectors():
    client = GeminiEmbeddingClient(dimension=4)
    with pytest.raises(EmbeddingValidationError, match="exactly one"):
        client.validate_embedding(SimpleNamespace(embeddings=[]))
    with pytest.raises(EmbeddingValidationError, match="exactly one"):
        client.validate_embedding(
            SimpleNamespace(embeddings=[_response().embeddings[0]] * 2)
        )
    with pytest.raises(EmbeddingValidationError, match="numeric"):
        validate_vector_values([True, 0.0, 0.0, 0.0], 4)


def test_embed_documents_makes_independent_requests():
    sdk_client = FakeClient([_response(), _response()])
    client = GeminiEmbeddingClient(dimension=4, client=sdk_client)
    results = client.embed_documents(["first", "second"])
    assert len(results) == 2
    assert len(sdk_client.models.calls) == 2
    assert [call["contents"] for call in sdk_client.models.calls] == [
        "first",
        "second",
    ]


def test_client_retries_transient_rate_limit_and_honors_retry_after():
    response = SimpleNamespace(headers={"Retry-After": "150"})
    api_error = errors.APIError(429, {}, response=response)
    sdk_client = FakeClient([api_error, _response()])
    now = [0.0]
    coordinator = RateLimitCoordinator(
        clock=lambda: now[0],
        wait=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    result = GeminiEmbeddingClient(
        dimension=4,
        max_retries=1,
        client=sdk_client,
        random_value=lambda low, high: 0,
        rate_limit_coordinator=coordinator,
    ).embed_document("text")
    assert result.retry_count == 1
    assert result.request_count == 2
    assert now[0] == 150.0


def test_client_stops_after_configured_retry_limit():
    sdk_client = FakeClient(
        [errors.APIError(503, {}) for _ in range(4)]
    )
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=2,
        client=sdk_client,
        sleep=lambda seconds: None,
        random_value=lambda low, high: 0,
    )

    with pytest.raises(EmbeddingRequestError) as exc_info:
        client.embed_document("text")

    assert exc_info.value.status_code == 503
    assert exc_info.value.request_count == 3
    assert exc_info.value.retry_count == 2
    assert len(sdk_client.models.calls) == 3


def test_final_rate_limit_error_preserves_retry_after_seconds():
    response = SimpleNamespace(headers={"Retry-After": "150"})
    provider_error = errors.APIError(429, {}, response=response)
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=0,
        client=FakeClient([provider_error]),
    )

    with pytest.raises(EmbeddingRequestError) as exc_info:
        client.embed_document("text", chunk_id="chunk-429")

    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_after_seconds == 150
    assert exc_info.value.chunk_id == "chunk-429"


@pytest.mark.parametrize(
    ("metric", "scope"),
    [
        (
            "generativelanguage.googleapis.com/generate_requests_per_day",
            "daily_request_quota",
        ),
        (
            "generativelanguage.googleapis.com/generate_tokens_per_day",
            "daily_token_quota",
        ),
    ],
)
def test_daily_quota_error_is_classified_and_never_retried(metric, scope):
    sdk_client = FakeClient([_daily_quota_error(metric), _response()])
    coordinator = RateLimitCoordinator()
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=5,
        client=sdk_client,
        rate_limit_coordinator=coordinator,
    )

    with pytest.raises(EmbeddingRequestError) as exc_info:
        client.embed_document("text", chunk_id="quota-chunk")

    error = exc_info.value
    assert error.daily_quota_exhausted
    assert error.quota_scope == scope
    assert error.status_code == 429
    assert error.retryable is False
    assert error.chunk_id == "quota-chunk"
    assert coordinator.quota_exhausted
    assert len(sdk_client.models.calls) == 1
    with pytest.raises(EmbeddingQuotaPausedError):
        client.embed_document("must not reach API")
    assert len(sdk_client.models.calls) == 1


def test_429_without_daily_quota_metadata_remains_temporary_rate_limit():
    sdk_client = FakeClient(
        [
            errors.APIError(
                429,
                {
                    "error": {
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Requests per minute limit exceeded.",
                        "details": [
                            {
                                "quotaMetric": (
                                    "generativelanguage.googleapis.com/"
                                    "generate_requests_per_minute"
                                )
                            }
                        ],
                    }
                },
            ),
            _response(),
        ]
    )
    now = [0.0]
    coordinator = RateLimitCoordinator(
        clock=lambda: now[0],
        wait=lambda seconds: now.__setitem__(0, now[0] + seconds),
    )
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=1,
        client=sdk_client,
        random_value=lambda low, high: 0,
        rate_limit_coordinator=coordinator,
    )

    result = client.embed_document("text")

    assert result.retry_count == 1
    assert result.request_count == 2
    assert not coordinator.quota_exhausted
    assert len(sdk_client.models.calls) == 2


def test_configurable_retry_backoff_caps_exponential_delay():
    delays = []
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=3,
        client=FakeClient(
            [errors.APIError(503, {}), errors.APIError(503, {}), _response()]
        ),
        sleep=delays.append,
        random_value=lambda low, high: 0,
        retry_backoff_base_seconds=2,
        retry_backoff_max_seconds=3,
    )

    result = client.embed_document("text")

    assert result.retry_count == 2
    assert delays == [2, 3]


@pytest.mark.parametrize(
    ("status", "retryable"),
    [
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (429, True),
        (500, True),
        (503, True),
    ],
)
def test_api_errors_preserve_safe_structured_classification(status, retryable):
    provider_error = errors.APIError(
        status,
        {"message": "resource limit reached"},
    )
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=0,
        client=FakeClient([provider_error]),
    )

    with pytest.raises(EmbeddingRequestError) as exc_info:
        client.embed_document("private source")

    error = exc_info.value
    assert error.status_code == status
    assert error.sdk_exception_type == type(provider_error).__name__
    assert error.retryable is retryable
    assert error.attempt_number == 1
    assert error.chunk_id is None
    assert error.failure_timestamp
    assert "resource limit reached" in (error.provider_message or "")


def test_client_redacts_credentials_and_request_content_from_provider_message():
    provider_error = errors.APIError(
        400,
        {
            "message": (
                "private source; API_KEY=AIza"
                "012345678901234567890123456789012345"
            )
        },
    )
    client = GeminiEmbeddingClient(
        dimension=4,
        client=FakeClient([provider_error]),
    )

    with pytest.raises(EmbeddingRequestError) as exc_info:
        client.embed_document("private source")

    message = exc_info.value.provider_message or ""
    assert "private source" not in message
    assert "AIza" not in message
    assert "[REDACTED]" in message


def test_client_retries_network_timeout_and_reports_final_attempt():
    sdk_client = FakeClient(
        [
            httpx.ReadTimeout("sensitive URL detail"),
            _response(),
        ]
    )
    delays = []
    result = GeminiEmbeddingClient(
        dimension=4,
        max_retries=1,
        client=sdk_client,
        sleep=delays.append,
        random_value=lambda low, high: 0,
    ).embed_document("text")

    assert result.request_count == 2
    assert result.retry_count == 1
    assert delays == [1.0]


def test_client_classifies_exhausted_network_timeout():
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=0,
        client=FakeClient([httpx.ReadTimeout("private connection detail")]),
    )

    with pytest.raises(EmbeddingRequestError) as exc_info:
        client.embed_document("text")

    error = exc_info.value
    assert error.status_code is None
    assert error.sdk_exception_type == "ReadTimeout"
    assert error.retryable
    assert error.attempt_number == 1
    assert "private connection detail" not in str(error)


def test_client_wraps_unknown_provider_errors_without_retrying():
    sdk_client = FakeClient([ValueError("bad payload: private source")])
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=3,
        client=sdk_client,
    )

    with pytest.raises(EmbeddingRequestError) as exc_info:
        client.embed_document("private source")

    error = exc_info.value
    assert error.sdk_exception_type == "ValueError"
    assert error.retryable is False
    assert error.request_count == 1
    assert error.retry_count == 0
    assert "private source" not in (error.provider_message or "")


def test_shared_rate_limit_cooldown_blocks_other_workers():
    coordinator = RateLimitCoordinator()
    coordinator.extend_cooldown(0.08)
    entered = threading.Event()

    def request_worker():
        coordinator.before_request()
        entered.set()

    worker = threading.Thread(target=request_worker)
    worker.start()
    assert not entered.wait(0.02)
    assert entered.wait(0.5)
    worker.join(timeout=0.5)
    assert not worker.is_alive()


def test_rate_limit_wait_cancellation_unblocks_workers():
    coordinator = RateLimitCoordinator()
    coordinator.extend_cooldown(10)
    cancelled = threading.Event()

    def request_worker():
        try:
            coordinator.before_request()
        except EmbeddingCancelledError:
            cancelled.set()

    worker = threading.Thread(target=request_worker)
    worker.start()
    coordinator.cancel()
    assert cancelled.wait(0.5)
    worker.join(timeout=0.5)
    assert not worker.is_alive()


def test_client_does_not_retry_permanent_api_errors_or_log_credentials():
    sdk_client = FakeClient([errors.APIError(401, {"message": "secret"})])
    client = GeminiEmbeddingClient(dimension=4, max_retries=3, client=sdk_client)
    with pytest.raises(EmbeddingRequestError, match="HTTP 401") as exc_info:
        client.embed_document("private source")
    assert exc_info.value.request_count == 1
    assert exc_info.value.retry_count == 0
    assert "secret" not in str(exc_info.value)
    assert len(sdk_client.models.calls) == 1


def test_vector_binary_encoding_is_little_endian_float32():
    vector = tuple(_unit_vector())
    encoded = serialize_vector(vector)
    assert len(encoded) == 4 * len(vector)
    assert deserialize_vector(encoded, 4) == pytest.approx(vector, abs=1e-7)
    with pytest.raises(ValueError, match="byte length"):
        deserialize_vector(encoded[:-1], 4)


def test_legacy_database_migration_preserves_vectors_and_failure_history(tmp_path):
    database = tmp_path / "legacy.sqlite3"
    vector = tuple(_unit_vector())
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE embedding_spaces (
                embedding_space_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                output_dimension INTEGER NOT NULL,
                document_format_version TEXT NOT NULL,
                query_format_version TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE embeddings (
                embedding_space_id TEXT NOT NULL,
                chunk_id TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                vector_blob BLOB NOT NULL,
                dimension INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                file_path TEXT NOT NULL,
                language TEXT,
                source_type TEXT NOT NULL,
                entity_name TEXT,
                estimated_tokens INTEGER,
                actual_tokens INTEGER,
                created_at TEXT NOT NULL,
                last_seen_run_id TEXT,
                is_stale INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (embedding_space_id, chunk_id)
            );
            CREATE TABLE embedding_runs (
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
                resumed_from_run_id TEXT
            );
            CREATE TABLE embedding_failures (
                embedding_space_id TEXT NOT NULL,
                source_chunk_manifest_hash TEXT NOT NULL,
                line_number INTEGER NOT NULL,
                chunk_id TEXT,
                reason TEXT NOT NULL,
                request_count INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (
                    embedding_space_id,
                    source_chunk_manifest_hash,
                    line_number
                )
            );
            """
        )
        connection.execute(
            "INSERT INTO embedding_spaces VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("space", "gemini-embedding-2", 4, "1", "1", "{}", "now"),
        )
        connection.execute(
            """
            INSERT INTO embeddings (
                embedding_space_id, chunk_id, content_hash, vector_blob,
                dimension, model_name, file_path, source_type, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "space",
                "existing-chunk",
                "content-hash",
                serialize_vector(vector),
                4,
                "gemini-embedding-2",
                "src/example.py",
                "code",
                "now",
            ),
        )
        connection.execute(
            "INSERT INTO embedding_failures VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("space", "source-hash", 2, "failed-chunk", "HTTP 429", 4, 3, "now"),
        )

    with EmbeddingStore(database) as store:
        existing, reason = store.get_embedding(
            "space",
            "existing-chunk",
            "content-hash",
            "gemini-embedding-2",
            4,
        )
        history = store.connection.execute(
            "SELECT chunk_id, reason, quota_scope FROM embedding_failure_history"
        ).fetchone()

    assert reason is None
    assert existing == pytest.approx(vector, abs=1e-7)
    assert history["chunk_id"] == "failed-chunk"
    assert history["reason"] == "HTTP 429"
    assert history["quota_scope"] is None


def test_dry_run_streams_and_reports_without_creating_embedding_artifacts(tmp_path):
    directory = tmp_path / "processed"
    records = [
        _chunk("one"),
        _chunk("two", source_type="documentation", language=None),
    ]
    _write_chunks(directory, records)

    report = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    ).run(directory, dry_run=True)

    assert report["total_chunks"] == 2
    assert report["code_chunks"] == 1
    assert report["documentation_chunks"] == 1
    assert report["valid_unique_chunks"] == 2
    assert report["estimated_token_distribution"]
    assert report["api_request_count"] == 0
    assert report["run_status"] == "dry_run"
    assert not (directory / "embeddings.sqlite3").exists()
    assert not (directory / "embedding_manifest.json").exists()


def test_pipeline_persists_vectors_and_incrementally_skips_unchanged_chunks(
    tmp_path,
):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one"), _chunk("two")])
    sdk_client = FakeClient()
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=sdk_client),
        settings=_settings(),
    )

    first = pipeline.run(directory)
    second = pipeline.run(directory)

    assert first["completed_embeddings"] == 2
    assert first["skipped_embeddings"] == 0
    assert second["completed_embeddings"] == 0
    assert second["skipped_embeddings"] == 2
    assert len(sdk_client.models.calls) == 2
    assert (directory / "embeddings.sqlite3").is_file()
    assert (directory / "embedding_manifest.json").is_file()
    assert first["stored_embeddings"] == 2
    assert first["storage_size_bytes"] == (
        directory / "embeddings.sqlite3"
    ).stat().st_size
    validation = pipeline.validate_stored_embeddings(directory)
    assert validation["integrity_check"] == "ok"
    assert validation["embedding_count"] == 2
    assert validation["duplicate_chunk_embeddings"] == 0
    assert validation["valid"]


def test_actual_token_report_excludes_vectors_skipped_in_the_current_run(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one")])
    first = EmbeddingPipeline(
        client=GeminiEmbeddingClient(
            dimension=4,
            client=FakeClient([_response(actual_tokens=19)]),
        ),
        settings=_settings(),
    ).run(directory)
    second_client = FakeClient()
    second = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=second_client),
        settings=_settings(),
    ).run(directory)

    assert first["actual_tokens"] == {"count": 19, "available_count": 1}
    assert second["skipped_embeddings"] == 1
    assert second["actual_tokens"] == {"count": 0, "available_count": 0}
    assert not second_client.models.calls


def test_daily_quota_pauses_saves_checkpoint_and_resume_preserves_vectors(
    tmp_path,
):
    directory = tmp_path / "repo"
    chunks_path = _write_chunks(directory, [_chunk("existing")])
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )
    initial = pipeline.run(directory)
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        original_vector = connection.execute(
            "SELECT vector_blob FROM embeddings WHERE chunk_id = 'existing'"
        ).fetchone()[0]

    chunks_path.write_text(
        "\n".join(
            json.dumps(record)
            for record in (
                _chunk("existing"),
                _chunk("quota", content="daily quota failure"),
                _chunk("pending", content="not submitted"),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    quota_client = FakeClient([_daily_quota_error()])
    paused = EmbeddingPipeline(
        client=GeminiEmbeddingClient(
            dimension=4,
            max_retries=5,
            client=quota_client,
        ),
        settings=_settings(gemini_embedding_max_concurrency=1),
    ).run(directory)

    assert initial["embedding_space_id"] == paused["embedding_space_id"]
    assert paused["run_status"] == "quota_exhausted"
    assert paused["total_chunks"] == 3
    assert paused["stored_embeddings"] == 1
    assert paused["newly_generated_embeddings"] == 0
    assert paused["skipped_embeddings"] == 1
    assert paused["failed_embeddings"] == 1
    assert paused["pending_embeddings"] == 1
    assert paused["stale_embeddings"] == 0
    assert paused["last_checkpoint"]["line_number"] == 3
    assert paused["api_request_count"] == 1
    assert len(quota_client.models.calls) == 1
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        quota_run = connection.execute(
            """
            SELECT status, api_request_count, retry_count, pending_embeddings
            FROM embedding_runs ORDER BY started_at DESC LIMIT 1
            """
        ).fetchone()
        failure = connection.execute(
            """
            SELECT quota_scope FROM embedding_failures
            WHERE chunk_id = 'quota'
            """
        ).fetchone()
        vector_after_pause = connection.execute(
            "SELECT vector_blob FROM embeddings WHERE chunk_id = 'existing'"
        ).fetchone()[0]
    assert quota_run == ("quota_exhausted", 1, 0, 1)
    assert failure == ("daily_request_quota",)
    assert vector_after_pause == original_vector
    failures_jsonl = [
        json.loads(line)
        for line in (directory / "embedding_failures.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(failures_jsonl) == 1
    assert failures_jsonl[0]["quota_scope"] == "daily_request_quota"
    stats = _read_stats(directory)
    assert stats["statistics_source"] == "sqlite"
    assert stats["run_status"] == "quota_exhausted"
    assert stats["stored_embeddings"] == 1
    assert stats["failed_embeddings"] == 1
    assert stats["pending_embeddings"] == 1

    recovery_client = FakeClient([_response(), _response()])
    recovered = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=recovery_client),
        settings=_settings(gemini_embedding_max_concurrency=1),
    ).run(directory, resume=True)

    assert recovered["resumed"]
    assert recovered["run_status"] == "completed"
    assert recovered["stored_embeddings"] == 3
    assert recovered["newly_generated_embeddings"] == 2
    assert recovered["skipped_embeddings"] == 1
    assert recovered["failed_embeddings"] == 0
    assert recovered["pending_embeddings"] == 0
    assert len(recovery_client.models.calls) == 2
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        vectors = connection.execute(
            "SELECT chunk_id, vector_blob FROM embeddings ORDER BY chunk_id"
        ).fetchall()
        active_failures = connection.execute(
            "SELECT count(*) FROM embedding_failures"
        ).fetchone()[0]
        history = connection.execute(
            "SELECT quota_scope FROM embedding_failure_history WHERE chunk_id = 'quota'"
        ).fetchone()
    assert len(vectors) == 3
    assert vectors[0][0] == "existing"
    assert vectors[0][1] == original_vector
    assert active_failures == 0
    assert history == ("daily_request_quota",)
    assert pipeline.validate_stored_embeddings(directory)["valid"]


def test_daily_quota_pause_finishes_already_inflight_successful_request(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(
        directory,
        [
            _chunk("quota", content="daily quota failure"),
            _chunk("success", content="inflight success"),
            _chunk("pending", content="not submitted"),
        ],
    )
    barrier = threading.Barrier(2)

    class ConcurrentModels:
        def __init__(self):
            self.calls = []
            self.lock = threading.Lock()

        def embed_content(self, **kwargs):
            with self.lock:
                self.calls.append(kwargs)
            barrier.wait(timeout=2)
            if "daily quota failure" in kwargs["contents"]:
                raise _daily_quota_error()
            return _response()

    models = ConcurrentModels()
    result = EmbeddingPipeline(
        client=GeminiEmbeddingClient(
            dimension=4,
            max_retries=3,
            client=SimpleNamespace(models=models),
        ),
        settings=_settings(gemini_embedding_max_concurrency=2),
    ).run(directory)

    assert result["run_status"] == "quota_exhausted"
    assert result["newly_generated_embeddings"] == 1
    assert result["failed_embeddings"] == 1
    assert result["pending_embeddings"] == 1
    assert len(models.calls) == 2
    validation = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    ).validate_stored_embeddings(directory)
    assert validation["embedding_count"] == 1
    assert validation["valid"]


def test_stats_use_sqlite_and_atomically_reconcile_a_stale_manifest(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one"), _chunk("two")])
    EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(gemini_embedding_max_concurrency=2),
    ).run(directory)
    manifest_path = directory / "embedding_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "total_chunks": 2,
                "stored_embeddings": 0,
                "valid_embeddings": 0,
                "failed_embeddings": 0,
                "pending_embeddings": 2,
                "run_status": "running",
            }
        ),
        encoding="utf-8",
    )

    stats = _read_stats(directory)
    reconciled = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert stats["statistics_source"] == "sqlite"
    assert stats["manifest_discrepancy"]["detected"]
    assert stats["total_chunks"] == 2
    assert stats["stored_embeddings"] == stats["valid_embeddings"] == 2
    assert stats["failed_embeddings"] == 0
    assert stats["pending_embeddings"] == 0
    assert stats["api_request_count"] == 2
    assert stats["effective_concurrency"] == 2
    assert stats["run_status"] == "completed"
    assert reconciled["stored_embeddings"] == 2
    assert reconciled["run_status"] == "completed"


def test_changed_content_and_force_rebuild_regenerate_vectors(tmp_path):
    directory = tmp_path / "repo"
    chunks_path = _write_chunks(directory, [_chunk("one"), _chunk("two")])
    sdk_client = FakeClient()
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=sdk_client),
        settings=_settings(),
    )
    pipeline.run(directory)
    chunks_path.write_text(
        json.dumps(_chunk("one", content="changed")) + "\n"
        + json.dumps(_chunk("two"))
        + "\n",
        encoding="utf-8",
    )

    changed = pipeline.run(directory)
    rebuilt = pipeline.run(directory, force_rebuild=True)

    assert changed["completed_embeddings"] == 1
    assert changed["skipped_embeddings"] == 1
    assert rebuilt["completed_embeddings"] == 2
    assert len(sdk_client.models.calls) == 5
    assert pipeline.validate_stored_embeddings(directory)["embedding_count"] == 2


def test_failed_changed_chunk_preserves_old_vector_but_marks_it_stale(tmp_path):
    directory = tmp_path / "repo"
    chunks_path = _write_chunks(directory, [_chunk("one")])
    first_client = FakeClient()
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=first_client),
        settings=_settings(),
    )
    pipeline.run(directory)
    chunks_path.write_text(
        json.dumps(_chunk("one", content="changed source")) + "\n",
        encoding="utf-8",
    )
    failing = EmbeddingPipeline(
        client=GeminiEmbeddingClient(
            dimension=4,
            client=FakeClient([errors.APIError(400, {})]),
        ),
        settings=_settings(),
    )

    result = failing.run(directory)

    assert result["failed_embeddings"] == 1
    assert result["stale_content_changes"] == 1
    assert result["stored_embeddings"] == 0
    assert result["storage_rows"] == 1
    assert result["stale_embeddings"] == 1
    assert len(first_client.models.calls) == 1


def test_model_or_dimension_configuration_creates_a_separate_embedding_space(
    tmp_path,
):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one")])
    first = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    )
    second_settings = _settings(gemini_embedding_dimension=8)
    second = EmbeddingPipeline(
        client=GeminiEmbeddingClient(
            dimension=8,
            client=FakeClient([_response([1 / math.sqrt(8)] * 8)]),
        ),
        settings=second_settings,
    )
    assert first.embedding_space_id != second.embedding_space_id
    first.run(directory)
    second.run(directory)
    assert second.validate_stored_embeddings(directory)["embedding_count"] == 2


def test_model_name_change_creates_a_distinct_embedding_space(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one")])
    first = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    )
    second_settings = _settings(gemini_embedding_model="another-embedding-model")
    second = EmbeddingPipeline(
        client=GeminiEmbeddingClient(
            model_name="another-embedding-model",
            dimension=4,
            client=FakeClient(),
        ),
        settings=second_settings,
    )
    first.run(directory)
    second.run(directory)
    assert first.embedding_space_id != second.embedding_space_id
    assert second.validate_stored_embeddings(directory)["embedding_count"] == 2


def test_pipeline_respects_configured_bounded_concurrency(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk(f"chunk-{index}") for index in range(6)])
    lock = threading.Lock()
    active = 0
    max_active = 0

    class TrackingEmbedder:
        def embed_document(self, text):
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.03)
            with lock:
                active -= 1
            return EmbeddingResult(
                vector=tuple(_unit_vector()),
                model_name="gemini-embedding-2",
                dimension=4,
                task="document",
            )

    EmbeddingPipeline(
        client=TrackingEmbedder(),
        settings=_settings(gemini_embedding_max_concurrency=2),
    ).run(directory)
    assert max_active == 2


def test_duplicate_invalid_and_oversized_chunks_are_recorded_not_embedded(tmp_path):
    directory = tmp_path / "repo"
    oversized = _chunk("large", content="x" * 33000)
    invalid = _chunk("invalid", content="")
    _write_chunks(
        directory,
        [_chunk("duplicate"), _chunk("duplicate"), oversized, invalid],
    )
    sdk_client = FakeClient()
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=sdk_client),
        settings=_settings(),
    )

    result = pipeline.run(directory)

    assert result["total_chunks"] == 4
    assert result["duplicate_chunk_ids"] == 1
    assert result["oversized_chunks"] == 1
    assert result["invalid_records"] == 2
    assert result["failed_embeddings"] == 3
    assert result["completed_embeddings"] == 1
    assert len(sdk_client.models.calls) == 1
    failure_lines = (directory / "embedding_failures.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(failure_lines) == 3
    assert all("x" * 100 not in line for line in failure_lines)


def test_limited_processing_leaves_pending_chunks_and_resume_retries_failures(
    tmp_path,
):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one"), _chunk("two"), _chunk("three")])
    transient_permanent = errors.APIError(400, {"message": "do not persist"})
    sdk_client = FakeClient([_response(), transient_permanent, _response()])
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(
            dimension=4,
            max_retries=0,
            client=sdk_client,
        ),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )

    limited = pipeline.run(directory, limit=1)
    failed = pipeline.run(directory, limit=2)

    assert limited["completed_embeddings"] == 1
    assert limited["pending_embeddings"] == 2
    assert failed["failed_embeddings"] == 1
    failure_path = directory / "embedding_failures.jsonl"
    failures = [
        json.loads(line)
        for line in failure_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(failures) == 1
    assert failures[0]["chunk_id"] == "two"
    assert failures[0]["status_code"] == 400
    assert failures[0]["attempt_number"] == 1
    assert failures[0]["failure_timestamp"]
    resumed = pipeline.run(directory, limit=2, resume=True)
    assert resumed["resumed"]
    assert resumed["completed_embeddings"] == 1
    assert resumed["pending_embeddings"] == 1
    assert len(sdk_client.models.calls) == 3
    assert not failure_path.exists()
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        active_failures = connection.execute(
            "SELECT count(*) FROM embedding_failures"
        ).fetchone()[0]
        historical_failures = connection.execute(
            "SELECT count(*) FROM embedding_failure_history"
        ).fetchone()[0]
    assert active_failures == 0
    assert historical_failures == 1


def test_max_api_calls_limits_submitted_requests(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(
        directory,
        [
            _chunk("c1", content="chunk one"),
            _chunk("c2", content="chunk two"),
            _chunk("c3", content="chunk three"),
        ],
    )
    client = FakeClient()
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=client),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )
    result = pipeline.run(directory, max_api_calls=2)
    assert result["run_status"] == "partial"
    assert result["stored_embeddings"] == 2
    assert len(client.models.calls) == 2


def test_max_api_calls_with_resume_continues_from_checkpoint(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(
        directory,
        [
            _chunk("c1", content="chunk one"),
            _chunk("c2", content="chunk two"),
            _chunk("c3", content="chunk three"),
        ],
    )
    client1 = FakeClient()
    pipeline1 = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=client1),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )
    result1 = pipeline1.run(directory, max_api_calls=1)
    assert result1["stored_embeddings"] == 1
    assert len(client1.models.calls) == 1

    client2 = FakeClient()
    pipeline2 = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=client2),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )
    result2 = pipeline2.run(directory, max_api_calls=1, resume=True)
    assert result2["resumed"]
    assert result2["stored_embeddings"] == 2
    assert len(client2.models.calls) == 1


def test_interrupted_run_resumes_from_persisted_successful_embeddings(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one"), _chunk("two")])

    class InterruptingEmbedder:
        def __init__(self):
            self.calls = 0

        def embed_document(self, text):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated process interruption")
            return EmbeddingResult(
                vector=tuple(_unit_vector()),
                model_name="gemini-embedding-2",
                dimension=4,
                task="document",
            )

        def embed_query(self, query, task):
            raise NotImplementedError

    interrupted = EmbeddingPipeline(
        client=InterruptingEmbedder(),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )
    with pytest.raises(RuntimeError, match="simulated process interruption"):
        interrupted.run(directory)

    sdk_client = FakeClient()
    resumed = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=sdk_client),
        settings=_settings(gemini_embedding_max_concurrency=1),
    ).run(directory, resume=True)

    assert resumed["resumed"]
    assert resumed["completed_embeddings"] == 1
    assert resumed["skipped_embeddings"] == 1
    assert resumed["pending_embeddings"] == 0
    assert len(sdk_client.models.calls) == 1


def test_resume_recovers_legacy_running_run_and_preserves_vector_checkpoint(
    tmp_path,
):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("already-embedded")])
    initial_client = FakeClient()
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=initial_client),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )
    initial = pipeline.run(directory)
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        original_vector = connection.execute(
            "SELECT vector_blob FROM embeddings WHERE chunk_id = ?",
            ("already-embedded",),
        ).fetchone()[0]
        connection.execute(
            """
            UPDATE embedding_runs
            SET status = 'running', api_request_count = 17, retry_count = 6,
                last_line_number = 1, pending_embeddings = 0
            WHERE run_id = ?
            """,
            (initial["run_id"],),
        )

    resume_client = FakeClient()
    resumed = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=resume_client),
        settings=_settings(gemini_embedding_max_concurrency=1),
    ).run(directory, resume=True)

    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        old_run = connection.execute(
            """
            SELECT status, api_request_count, retry_count, last_line_number,
                   pending_embeddings
            FROM embedding_runs WHERE run_id = ?
            """,
            (initial["run_id"],),
        ).fetchone()
        new_run = connection.execute(
            """
            SELECT resumed_from_run_id, status, completed_embeddings,
                   skipped_embeddings, failed_embeddings, pending_embeddings,
                   api_request_count, retry_count
            FROM embedding_runs WHERE run_id = ?
            """,
            (resumed["run_id"],),
        ).fetchone()
        rows = connection.execute(
            "SELECT count(*), min(vector_blob) FROM embeddings "
            "WHERE chunk_id = 'already-embedded'"
        ).fetchone()

    assert resumed["resumed"]
    assert resumed["run_id"] != initial["run_id"]
    assert resumed["embedding_space_id"] == initial["embedding_space_id"]
    assert resumed["source_chunk_manifest_hash"] == initial["source_chunk_manifest_hash"]
    assert old_run == ("interrupted", 17, 6, 1, 0)
    assert new_run == (
        initial["run_id"],
        "completed",
        0,
        1,
        0,
        0,
        0,
        0,
    )
    assert resumed["stored_embeddings"] == 1
    assert resumed["skipped_embeddings"] == 1
    assert resumed["api_request_count"] == 0
    assert not resume_client.models.calls
    assert rows == (1, original_vector)


def test_keyboard_interrupt_marks_run_and_manifest_interrupted(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one"), _chunk("two")])

    class InterruptingEmbedder:
        def __init__(self):
            self.calls = 0

        def embed_document(self, text):
            self.calls += 1
            if self.calls == 2:
                raise KeyboardInterrupt
            return EmbeddingResult(
                vector=tuple(_unit_vector()),
                model_name="gemini-embedding-2",
                dimension=4,
                task="document",
            )

    pipeline = EmbeddingPipeline(
        client=InterruptingEmbedder(),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )
    with pytest.raises(KeyboardInterrupt):
        pipeline.run(directory)

    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        run = connection.execute(
            """
            SELECT status, completed_embeddings, failed_embeddings,
                   pending_embeddings
            FROM embedding_runs ORDER BY started_at DESC LIMIT 1
            """
        ).fetchone()
    manifest = json.loads(
        (directory / "embedding_manifest.json").read_text(encoding="utf-8")
    )

    assert run == ("interrupted", 1, 0, 1)
    assert manifest["run_status"] == "interrupted"
    assert manifest["stored_embeddings"] == 1
    assert manifest["pending_embeddings"] == 1


def test_keyboard_interrupt_during_retry_wait_persists_request_checkpoint(
    tmp_path,
):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one")])

    def interrupt_wait(seconds):
        raise KeyboardInterrupt

    coordinator = RateLimitCoordinator(wait=interrupt_wait)
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=1,
        client=FakeClient([errors.APIError(429, {}), _response()]),
        rate_limit_coordinator=coordinator,
    )
    pipeline = EmbeddingPipeline(
        client=client,
        settings=_settings(gemini_embedding_max_concurrency=1),
    )

    with pytest.raises(KeyboardInterrupt):
        pipeline.run(directory)

    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        run = connection.execute(
            """
            SELECT status, api_request_count, retry_count, pending_embeddings
            FROM embedding_runs ORDER BY started_at DESC LIMIT 1
            """
        ).fetchone()
    assert run == ("interrupted", 1, 0, 1)
    assert pipeline.validate_stored_embeddings(directory)["embedding_count"] == 0


def test_keyboard_interrupt_after_vector_commit_recovers_checkpoint(
    tmp_path,
    monkeypatch,
):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one")])
    original_store_embedding = EmbeddingStore.store_embedding

    def interrupt_after_commit(self, *args, **kwargs):
        original_store_embedding(self, *args, **kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(EmbeddingStore, "store_embedding", interrupt_after_commit)
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(gemini_embedding_max_concurrency=1),
    )

    with pytest.raises(KeyboardInterrupt):
        pipeline.run(directory)

    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        run = connection.execute(
            """
            SELECT status, completed_embeddings, pending_embeddings
            FROM embedding_runs ORDER BY started_at DESC LIMIT 1
            """
        ).fetchone()
    assert run == ("interrupted", 1, 0)
    assert pipeline.validate_stored_embeddings(directory)["embedding_count"] == 1


def test_interrupted_run_retains_failure_and_resume_resolves_it(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("failed"), _chunk("interrupted")])
    client = GeminiEmbeddingClient(
        dimension=4,
        max_retries=0,
        client=FakeClient(
            [errors.APIError(400, {"message": "invalid request"}), KeyboardInterrupt()]
        ),
    )
    pipeline = EmbeddingPipeline(
        client=client,
        settings=_settings(gemini_embedding_max_concurrency=1),
    )

    with pytest.raises(KeyboardInterrupt):
        pipeline.run(directory)

    failures_path = directory / "embedding_failures.jsonl"
    failures = [
        json.loads(line)
        for line in failures_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(failures) == 1
    assert failures[0]["chunk_id"] == "failed"
    assert failures[0]["status_code"] == 400
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        history_before = connection.execute(
            "SELECT count(*) FROM embedding_failure_history"
        ).fetchone()[0]

    recovered_client = FakeClient()
    resumed = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=recovered_client),
        settings=_settings(gemini_embedding_max_concurrency=1),
    ).run(directory, resume=True)

    assert resumed["run_status"] == "completed"
    assert resumed["stored_embeddings"] == 2
    assert len(recovered_client.models.calls) == 2
    assert not failures_path.exists()
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        active_failures = connection.execute(
            "SELECT count(*) FROM embedding_failures"
        ).fetchone()[0]
        history_after = connection.execute(
            "SELECT count(*) FROM embedding_failure_history"
        ).fetchone()[0]
    assert active_failures == 0
    assert history_before == history_after == 1


def test_scan_failures_are_written_before_scan_interruption(
    tmp_path,
    monkeypatch,
):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one")])

    def interrupt_after_invalid_record(path):
        yield 1, {"chunk_id": "invalid"}, None
        raise KeyboardInterrupt

    monkeypatch.setattr(
        pipeline_module,
        "_jsonl_records",
        interrupt_after_invalid_record,
    )
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    )

    with pytest.raises(KeyboardInterrupt):
        pipeline.run(directory)

    failure_path = directory / "embedding_failures.jsonl"
    failures = [
        json.loads(line)
        for line in failure_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(failures) == 1
    assert failures[0]["chunk_id"] == "invalid"
    with sqlite3.connect(directory / "embeddings.sqlite3") as connection:
        failure_count = connection.execute(
            "SELECT count(*) FROM embedding_failures"
        ).fetchone()[0]
        run_count = connection.execute(
            "SELECT count(*) FROM embedding_runs"
        ).fetchone()[0]
    assert failure_count == 1
    assert run_count == 0


def test_successful_full_run_marks_disappeared_chunks_stale_not_deleted(tmp_path):
    directory = tmp_path / "repo"
    chunks_path = _write_chunks(directory, [_chunk("one"), _chunk("two")])
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    )
    pipeline.run(directory)
    chunks_path.write_text(json.dumps(_chunk("one")) + "\n", encoding="utf-8")

    result = pipeline.run(directory)
    validation = pipeline.validate_stored_embeddings(directory)

    assert result["stale_embeddings_marked"] == 1
    assert validation["embedding_count"] == 2
    assert result["stale_embeddings"] == 1


def test_corrupt_stored_vector_is_reported_then_regenerated(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [_chunk("one"), _chunk("two")])
    sdk_client = FakeClient()
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=sdk_client),
        settings=_settings(),
    )
    pipeline.run(directory)
    database = directory / "embeddings.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE embeddings SET vector_blob = 'not-a-binary-vector' "
            "WHERE chunk_id = 'one'"
        )
        connection.execute(
            "UPDATE embeddings SET vector_blob = X'00' WHERE chunk_id = 'two'"
        )

    before = pipeline.validate_stored_embeddings(directory)
    after = pipeline.run(directory)

    assert before["valid"] is False
    assert {item["chunk_id"] for item in before["invalid_vectors"]} == {
        "one",
        "two",
    }
    assert after["corrupt_existing_records_regenerated"] == 2
    assert pipeline.validate_stored_embeddings(directory)["valid"]
    assert len(sdk_client.models.calls) == 4


def test_empty_repository_creates_a_valid_empty_manifest(tmp_path):
    directory = tmp_path / "empty-repo"
    _write_chunks(directory, [])
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    )
    result = pipeline.run(directory)
    assert result["total_chunks"] == 0
    assert result["completed_embeddings"] == 0
    assert result["pending_embeddings"] == 0
    assert result["run_status"] == "completed"
    assert pipeline.validate_stored_embeddings(directory)["valid"]


def test_query_embedding_returns_validated_vector_and_task():
    sdk_client = FakeClient([_response(actual_tokens=8)])
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=sdk_client),
        settings=_settings(),
    )
    result = pipeline.embed_query("where is dispatching?", "code retrieval")
    assert result.dimension == 4
    assert result.task == "code retrieval"
    assert len(result.vector) == 4
    assert sdk_client.models.calls[0]["contents"] == (
        "task: code retrieval | query: where is dispatching?"
    )


def test_query_task_defaults_to_configured_setting():
    sdk_client = FakeClient([_response()])
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=sdk_client),
        settings=_settings(gemini_embedding_query_task="code retrieval"),
    )
    assert pipeline.embed_query("find source").task == "code retrieval"


def test_pipeline_rejects_nonpositive_limits_and_conflicting_modes(tmp_path):
    directory = tmp_path / "repo"
    _write_chunks(directory, [])
    pipeline = EmbeddingPipeline(
        client=GeminiEmbeddingClient(dimension=4, client=FakeClient()),
        settings=_settings(),
    )
    with pytest.raises(ValueError, match="positive"):
        pipeline.run(directory, limit=0)
    with pytest.raises(ValueError, match="cannot be used"):
        pipeline.run(directory, resume=True, force_rebuild=True)


def test_cli_exposes_required_embedding_operations():
    from github_graphrag.embeddings.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(["--repository", "processed", "--dry-run"])
    assert args.dry_run
    args = parser.parse_args(["--repository", "processed", "--limit", "5"])
    assert args.limit == 5
    args = parser.parse_args(["--repository", "processed", "--resume"])
    assert args.resume
    args = parser.parse_args(["--repository", "processed", "--stats"])
    assert args.stats
    args = parser.parse_args(["--repository", "processed", "--validate-stored"])
    assert args.validate_stored


def test_cli_reports_daily_quota_pause_and_respects_exit_configuration(
    monkeypatch,
    capsys,
):
    class PausedPipeline:
        def __init__(self):
            pass

        def run(self, *args, **kwargs):
            return {
                "run_status": "quota_exhausted",
                "total_chunks": 4,
                "stored_embeddings": 2,
                "newly_generated_embeddings": 1,
                "skipped_embeddings": 1,
                "failed_embeddings": 1,
                "pending_embeddings": 1,
                "api_request_count": 1,
                "actual_tokens": {"count": 10, "available_count": 1},
                "retry_count": 0,
                "effective_concurrency": 1,
                "last_checkpoint": {"line_number": 3},
                "model_name": "gemini-embedding-2",
                "output_dimension": 1536,
            }

    monkeypatch.setattr(cli_module, "EmbeddingPipeline", PausedPipeline)
    monkeypatch.setattr(
        cli_module,
        "get_settings",
        lambda: SimpleNamespace(gemini_embedding_quota_pause_exit_nonzero=True),
    )

    exit_code = cli_module.main(["--repository", "processed", "--resume"])
    captured = capsys.readouterr()

    assert exit_code == 75
    assert "GEMINI DAILY QUOTA EXHAUSTED" in captured.err
    assert "Embedding pipeline paused safely." in captured.err
    assert "Valid embeddings: 2" in captured.err
    assert "No existing embeddings were deleted." in captured.err
    report = json.loads(captured.out)
    assert report["run_status"] == "quota_exhausted"
    assert report["actual_tokens"]["count"] == 10
