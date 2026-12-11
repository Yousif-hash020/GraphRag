import json
from pathlib import Path

import pytest

from github_graphrag.ingestion import repository_processor
from github_graphrag.ingestion.file_scanner import (
    scan_repository_report,
)
from github_graphrag.ingestion.repository_processor import (
    ProcessorOptions,
    process_repository,
)


def _options(max_file_size_bytes: int = 1_000_000) -> ProcessorOptions:
    return ProcessorOptions(
        max_file_size_bytes=max_file_size_bytes,
        code_max_chunk_tokens=256,
        document_max_chunk_tokens=256,
        overlap_tokens=16,
    )


def test_processes_code_documents_and_classifications(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    (repository / "app.py").write_text(
        "def answer():\n    return 42\n",
        encoding="utf-8",
    )
    (repository / "README.md").write_text(
        "# Project\n\nRepository overview.\n",
        encoding="utf-8",
    )
    (repository / "opaque.unknown").write_text(
        "not a supported source",
        encoding="utf-8",
    )
    (repository / "view.vue").write_text(
        "<template><p>Hello</p></template>",
        encoding="utf-8",
    )
    (repository / "binary.py").write_bytes(b"abc\x00def")
    (repository / "oversized.py").write_text(
        "x" * 129,
        encoding="utf-8",
    )
    (repository / "uv.lock").write_text(
        "lockfile data",
        encoding="utf-8",
    )
    excluded = repository / "node_modules"
    excluded.mkdir()
    (excluded / "ignored.py").write_text(
        "def ignored():\n    pass\n",
        encoding="utf-8",
    )

    original_detect_language = repository_processor.detect_language

    def detect_language(file_path: Path) -> str | None:
        if file_path.suffix == ".vue":
            return "unsupported_fixture_language"
        return original_detect_language(file_path)

    monkeypatch.setattr(
        repository_processor,
        "detect_language",
        detect_language,
    )

    result = process_repository(
        repository,
        output_root=tmp_path / "processed",
        options=_options(max_file_size_bytes=128),
    )

    assert result.report["total_discovered_files"] == 7
    assert result.report["processed_code_files"] == 1
    assert result.report["processed_documentation_files"] == 1
    assert result.report["unsupported_files"] == 1
    assert result.report["unknown_extension_files"] == 1
    assert result.report["binary_files"] == 1
    assert result.report["oversized_files"] == 1
    assert result.report["failed_files"] == 0
    assert result.report["skipped_files"] == 5
    assert result.report["excluded_directories"] == 1
    assert result.chunks

    app_entry = result.manifest["files"]["app.py"]
    assert app_entry["processing_status"] == "processed_code"
    assert app_entry["sha256"]
    assert result.manifest["files"]["oversized.py"][
        "processing_status"
    ] == "oversized"
    assert result.manifest["files"]["uv.lock"]["sha256"]
    assert result.manifest["files"]["uv.lock"]["skip_reason"] == (
        "ignored_filename"
    )
    assert (result.output_directory / "chunks.jsonl").read_text(
        encoding="utf-8"
    ).strip()
    assert json.loads(
        (result.output_directory / "report.json").read_text(
            encoding="utf-8"
        )
    )["repository_id"] == result.repository_id


def test_routes_code_and_documentation_and_writes_artifacts(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    (repository / "app.py").write_text(
        "def answer():\n    return 42\n",
        encoding="utf-8",
    )
    (repository / "README.md").write_text(
        "# Project\n\nRepository overview.\n",
        encoding="utf-8",
    )

    result = process_repository(
        repository,
        output_root=tmp_path / "processed",
        options=_options(),
    )

    assert result.report["processed_code_files"] == 1
    assert result.report["processed_documentation_files"] == 1
    assert result.report["code_chunks"] > 0
    assert result.report["documentation_chunks"] > 0
    assert result.report["unique_files"] == 2
    assert result.report["language_capabilities"]["python"][
        "files_parsed"
    ] == 1
    assert result.report["language_capabilities"]["python"][
        "entities_extracted"
    ] == 1
    assert all(
        chunk.file_path in {"app.py", "README.md"}
        for chunk in result.chunks
    )

    chunks_path = result.output_directory / "chunks.jsonl"
    manifest_path = result.output_directory / "file_manifest.json"
    report_path = result.output_directory / "report.json"
    entities_path = result.output_directory / "entities.jsonl"
    relationships_path = result.output_directory / "relationships.jsonl"
    assert chunks_path.is_file()
    assert manifest_path.is_file()
    assert report_path.is_file()
    assert entities_path.is_file()
    assert relationships_path.is_file()

    serialized_chunks = [
        json.loads(line)
        for line in chunks_path.read_text(encoding="utf-8").splitlines()
    ]
    serialized_entities = [
        json.loads(line)
        for line in entities_path.read_text(encoding="utf-8").splitlines()
    ]
    serialized_relationships = [
        json.loads(line)
        for line in relationships_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]
    assert len(serialized_chunks) == len(result.chunks)
    assert all("chunk_id" in chunk for chunk in serialized_chunks)
    assert len(serialized_entities) == 1
    assert serialized_entities[0]["file_path"] == "app.py"
    assert serialized_entities[0]["source_hash"] == result.manifest[
        "files"
    ]["app.py"]["sha256"]
    assert serialized_entities[0]["source_code"].replace(
        "\r\n",
        "\n",
    ) == (
        "def answer():\n    return 42"
    )
    assert len(serialized_relationships) == 1
    assert serialized_relationships[0]["relationship_type"] == "DEFINES"
    assert serialized_relationships[0]["target_entity_id"] == (
        serialized_entities[0]["entity_id"]
    )
    assert result.report["entity_count"] == 1
    assert result.report["relationship_count"] == 1
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["files"][
        "README.md"
    ]["document_format"] == "markdown"


def test_syntax_errors_are_reported_but_processing_continues(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    (repository / "invalid.py").write_text(
        "def invalid(:\n    return 1\n",
        encoding="utf-8",
    )
    (repository / "valid.py").write_text(
        "def valid():\n    return 2\n",
        encoding="utf-8",
    )

    result = process_repository(
        repository,
        output_root=tmp_path / "processed",
        options=_options(),
    )

    assert result.report["processed_code_files"] == 2
    assert result.report["files_with_syntax_errors"] == ["invalid.py"]
    assert result.manifest["files"]["invalid.py"][
        "processing_status"
    ] == "processed_code_with_syntax_errors"
    assert any(chunk.file_path == "valid.py" for chunk in result.chunks)


def test_symlinks_are_not_followed(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    target = repository / "target.py"
    target.write_text(
        "def target():\n    return 1\n",
        encoding="utf-8",
    )
    link = repository / "linked.py"

    try:
        link.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Symlinks are unavailable: {exc}")

    result = process_repository(
        repository,
        output_root=tmp_path / "processed",
        options=_options(),
    )

    assert result.report["skipped_symlinks"] == 1
    assert result.report["total_discovered_files"] == 1
    assert all(chunk.file_path != "linked.py" for chunk in result.chunks)


def test_scanner_uses_configurable_file_size_limit(
    tmp_path: Path,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    (repository / "small.py").write_text("x=1\n", encoding="utf-8")
    (repository / "large.py").write_text(
        "x = 123\n",
        encoding="utf-8",
    )

    result = scan_repository_report(
        repository,
        max_file_size_bytes=5,
    )

    assert result.scanned_files == 2
    assert result.excluded_files == 1
    assert [file.relative_path for file in result.files] == ["small.py"]


def test_continues_after_file_processing_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    (repository / "broken.py").write_text(
        "def broken():\n    return None\n",
        encoding="utf-8",
    )
    (repository / "working.py").write_text(
        "def working():\n    return 1\n",
        encoding="utf-8",
    )

    original_parse_source = repository_processor.parse_source

    def parse_source(
        source: str | bytes,
        language: str,
        file_path: Path | None = None,
    ):
        if file_path and file_path.name == "broken.py":
            raise RuntimeError("intentional parse failure")
        return original_parse_source(source, language, file_path)

    monkeypatch.setattr(
        repository_processor,
        "parse_source",
        parse_source,
    )

    result = process_repository(
        repository,
        output_root=tmp_path / "processed",
        options=_options(),
    )

    assert result.report["failed_files"] == 1
    assert result.report["processed_code_files"] == 1
    assert result.manifest["files"]["broken.py"][
        "processing_status"
    ] == "failed"
    assert result.manifest["files"]["working.py"][
        "processing_status"
    ] == "processed_code"
    assert result.report["error_details"][0]["message"] == (
        "intentional parse failure"
    )


def test_unreadable_file_is_reported_without_stopping_processing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    (repository / "unreadable.py").write_text(
        "def unavailable():\n    return 0\n",
        encoding="utf-8",
    )
    (repository / "readable.py").write_text(
        "def available():\n    return 1\n",
        encoding="utf-8",
    )

    original_read_and_hash = repository_processor._read_and_hash

    def read_and_hash(file_path: Path, max_file_size_bytes: int):
        if file_path.name == "unreadable.py":
            raise PermissionError("intentional read failure")
        return original_read_and_hash(file_path, max_file_size_bytes)

    monkeypatch.setattr(
        repository_processor,
        "_read_and_hash",
        read_and_hash,
    )

    result = process_repository(
        repository,
        output_root=tmp_path / "processed",
        options=_options(),
    )

    assert result.report["unreadable_files"] == 1
    assert result.report["processed_code_files"] == 1
    assert result.manifest["files"]["unreadable.py"][
        "processing_status"
    ] == "unreadable"


def test_incremental_processing_reuses_unchanged_files_and_reports_stale_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    changed_file = repository / "changed.py"
    deleted_file = repository / "deleted.py"
    changed_file.write_text(
        "def value():\n    return 1\n",
        encoding="utf-8",
    )
    deleted_file.write_text(
        "def removed():\n    return 2\n",
        encoding="utf-8",
    )
    output_root = tmp_path / "processed"

    initial = process_repository(
        repository,
        output_root=output_root,
        options=_options(),
    )
    old_ids = {
        chunk.chunk_id
        for chunk in initial.chunks
        if chunk.file_path in {"changed.py", "deleted.py"}
    }

    unchanged_file = repository / "unchanged.py"
    unchanged_file.write_text(
        "def stable():\n    return 3\n",
        encoding="utf-8",
    )
    process_repository(
        repository,
        output_root=output_root,
        options=_options(),
    )

    changed_file.write_text(
        "def value():\n    return 10\n",
        encoding="utf-8",
    )
    deleted_file.unlink()

    original_parse_source = repository_processor.parse_source

    def parse_source(
        source: str | bytes,
        language: str,
        file_path: Path | None = None,
    ):
        assert file_path is None or file_path.name != "unchanged.py"
        return original_parse_source(source, language, file_path)

    monkeypatch.setattr(
        repository_processor,
        "parse_source",
        parse_source,
    )

    result = process_repository(
        repository,
        output_root=output_root,
        options=_options(),
    )

    assert result.report["files_unchanged"] == 1
    assert result.report["files_modified"] == ["changed.py"]
    assert result.report["files_deleted"] == ["deleted.py"]
    assert set(result.report["stale_chunk_ids"]) == old_ids
    assert all(chunk.file_path != "deleted.py" for chunk in result.chunks)


def test_full_rebuild_reprocesses_unchanged_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = tmp_path / "source-repository"
    repository.mkdir()
    (repository / "app.py").write_text(
        "def answer():\n    return 42\n",
        encoding="utf-8",
    )
    output_root = tmp_path / "processed"
    process_repository(
        repository,
        output_root=output_root,
        options=_options(),
    )

    original_parse_source = repository_processor.parse_source
    parse_count = 0

    def parse_source(
        source: str | bytes,
        language: str,
        file_path: Path | None = None,
    ):
        nonlocal parse_count
        parse_count += 1
        return original_parse_source(source, language, file_path)

    monkeypatch.setattr(
        repository_processor,
        "parse_source",
        parse_source,
    )

    result = process_repository(
        repository,
        output_root=output_root,
        options=_options(),
        full_rebuild=True,
    )

    assert parse_count == 1
    assert result.report["full_rebuild"] is True
    assert result.report["files_unchanged"] == 0


def test_artifact_writes_preserve_existing_file_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "report.json"
    destination.write_text("previous\n", encoding="utf-8")

    def fail_replace(source: Path, target: Path) -> None:
        raise OSError("intentional replace failure")

    monkeypatch.setattr(repository_processor.os, "replace", fail_replace)

    with pytest.raises(OSError, match="intentional replace failure"):
        repository_processor._atomic_write_text(
            destination,
            "new\n",
        )

    assert destination.read_text(encoding="utf-8") == "previous\n"
    assert list(tmp_path.glob("*.tmp")) == []
