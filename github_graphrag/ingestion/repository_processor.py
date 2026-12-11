import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from github_graphrag.chunking.ast_chunker import chunk_code_file
from github_graphrag.chunking.unified_chunk import (
    RepositoryChunk,
    combine_chunks,
    get_chunk_statistics,
)
from github_graphrag.ingestion.file_filter import (
    ALLOWED_ENV_FILES,
    IGNORED_FILENAMES,
    MAX_FILE_SIZE_BYTES,
    SENSITIVE_EXTENSIONS,
    SENSITIVE_FILENAMES,
    is_binary_file,
    should_include_file,
)
from github_graphrag.ingestion.file_scanner import (
    RepositoryFile,
    discover_repository_files,
)
from github_graphrag.parsing.document_chunker import (
    chunk_document_text,
    detect_document_format,
)
from github_graphrag.parsing.entity_extractor import (
    CodeEntity,
    CodeRelationship,
    ImportReference,
    extract_entities,
    get_language_profile,
    normalize_language,
)
from github_graphrag.parsing.language_registry import (
    DOCUMENTATION_EXTENSIONS,
    detect_language,
)
from github_graphrag.parsing.parser import (
    is_language_available,
    parse_source,
)

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
REUSABLE_STATUSES = {
    "processed_code",
    "processed_code_with_syntax_errors",
    "processed_documentation",
    "unsupported_language",
    "unknown_extension",
    "binary",
    "oversized",
    "skipped",
}
PROCESSOR_VERSION = 3


@dataclass(frozen=True)
class ProcessorOptions:
    """Limits and chunk settings for one repository-processing run."""

    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES
    code_max_chunk_tokens: int = 1200
    document_max_chunk_tokens: int = 900
    overlap_tokens: int = 100

    def __post_init__(self) -> None:
        if self.max_file_size_bytes < 0:
            raise ValueError("max_file_size_bytes must be non-negative.")
        if self.code_max_chunk_tokens <= 0:
            raise ValueError("code_max_chunk_tokens must be positive.")
        if self.document_max_chunk_tokens <= 0:
            raise ValueError("document_max_chunk_tokens must be positive.")
        if not 0 <= self.overlap_tokens < min(
            self.code_max_chunk_tokens,
            self.document_max_chunk_tokens,
        ):
            raise ValueError(
                "overlap_tokens must be non-negative and smaller "
                "than both chunk token limits."
            )


@dataclass(frozen=True)
class ProcessingResult:
    """Processed repository artifacts and run statistics."""

    repository_id: str
    output_directory: Path
    chunks: list[RepositoryChunk]
    manifest: dict[str, Any]
    report: dict[str, Any]


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017


def _validate_repository_id(repository_id: str) -> str:
    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",
        repository_id,
    ):
        raise ValueError(
            "repository_id must start with an alphanumeric character "
            "and contain only letters, digits, '.', '_' or '-'."
        )

    return repository_id


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _is_sensitive_file(file_path: Path) -> bool:
    filename = file_path.name.casefold()

    if (
        filename in SENSITIVE_FILENAMES
        or file_path.suffix.casefold() in SENSITIVE_EXTENSIONS
        or filename == ".env"
    ):
        return True

    return (
        filename.startswith(".env.")
        and filename not in ALLOWED_ENV_FILES
    )


def _read_and_hash(
    file_path: Path,
    max_file_size_bytes: int,
) -> tuple[bytes | None, int, str, bytes]:
    """Hash a file in bounded memory and retain content only within the limit."""

    digest = hashlib.sha256()
    content_parts: list[bytes] = []
    sample = bytearray()
    retained_content = True
    total_size = 0

    with file_path.open("rb") as source:
        while True:
            block = source.read(64 * 1024)
            if not block:
                break

            digest.update(block)

            if len(sample) < 8192:
                sample.extend(block[:8192 - len(sample)])

            if retained_content:
                if total_size + len(block) <= max_file_size_bytes:
                    content_parts.append(block)
                else:
                    content_parts.clear()
                    retained_content = False

            total_size += len(block)

    content = b"".join(content_parts) if retained_content else None
    return content, total_size, digest.hexdigest(), bytes(sample)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(text)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            try:
                temporary_path.unlink()
            except OSError:
                LOGGER.warning(
                    "Could not remove temporary artifact file",
                    extra={"temporary_path": str(temporary_path)},
                )


def _write_json(path: Path, value: Any) -> None:
    _atomic_write_text(
        path,
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"Could not read existing file manifest {path}: {exc}"
        ) from exc

    if not isinstance(manifest, dict):
        raise TypeError(f"Invalid file manifest structure: {path}")
    if not isinstance(manifest.get("files", {}), dict):
        raise TypeError(f"Invalid file manifest structure: {path}")

    return manifest


def _chunk_from_payload(payload: dict[str, Any]) -> RepositoryChunk:
    chunk_payload = dict(payload)

    try:
        chunk_payload["section_path"] = tuple(
            chunk_payload.get("section_path", ())
        )
        return RepositoryChunk(**chunk_payload)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid persisted chunk record: {exc}"
        ) from exc


def _load_chunks(path: Path) -> list[RepositoryChunk]:
    if not path.exists():
        return []

    chunks = []
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                    if not isinstance(payload, dict):
                        raise TypeError("chunk record must be an object")
                    chunks.append(_chunk_from_payload(payload))
                except (json.JSONDecodeError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid chunk record at {path}:{line_number}: {exc}"
                    ) from exc
    except OSError as exc:
        raise ValueError(
            f"Could not read existing chunks file {path}: {exc}"
        ) from exc

    return chunks


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    records = []
    try:
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSONL record at {path}:{line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise TypeError(
                        f"JSONL record must be an object at "
                        f"{path}:{line_number}"
                    )
                records.append(record)
    except OSError as exc:
        raise ValueError(f"Could not read JSONL file {path}: {exc}") from exc

    return records


def _to_jsonl_records(records: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        + "\n"
        for record in records
    )


def _entity_payloads(
    entities: list[CodeEntity],
    *,
    repository_id: str,
    relative_path: str,
    source_hash: str,
    profile_name: str,
    generic_fallback_used: bool,
) -> list[dict[str, Any]]:
    payloads = []
    for entity in entities:
        if not entity.entity_id:
            raise ValueError(
                f"Extracted entity has no stable ID: "
                f"{relative_path}:{entity.start_line} {entity.name}"
            )
        payload = asdict(entity)
        payload.update({
            "repository_id": repository_id,
            "file_path": relative_path,
            "source_hash": source_hash,
            "profile_name": profile_name,
            "metadata": {
                "generic_fallback_used": generic_fallback_used,
            },
        })
        payloads.append(payload)

    return payloads


def _find_entity_record(
    name: str,
    entities: list[dict[str, Any]],
) -> dict[str, Any] | None:
    matches = [
        entity
        for entity in entities
        if entity["qualified_name"] == name
    ]
    if not matches:
        simple_name = name.rsplit(".", 1)[-1]
        matches = [
            entity
            for entity in entities
            if entity["name"] == simple_name
        ]
    return matches[0] if len(matches) == 1 else None


def _relationship_payloads(
    relationships: list[CodeRelationship],
    entities: list[dict[str, Any]],
    imports: list[ImportReference],
    *,
    repository_id: str,
    relative_path: str,
    language: str,
    source_hash: str,
    profile_name: str,
) -> list[dict[str, Any]]:
    import_by_line = {
        reference.start_line: reference for reference in imports
    }
    payloads_by_id: dict[str, dict[str, Any]] = {}
    status_priority = {
        "resolved": 0,
        "builtin": 1,
        "external_dependency": 2,
        "unresolved_internal": 3,
        "unknown": 4,
        "unresolved": 5,
    }

    for relationship in relationships:
        source_entity = (
            None
            if relationship.source == relative_path
            else _find_entity_record(relationship.source, entities)
        )
        target_entity = (
            _find_entity_record(relationship.target, entities)
            if relationship.relationship_type != "IMPORTS"
            else None
        )
        reference = (
            import_by_line.get(relationship.start_line)
            if relationship.relationship_type == "IMPORTS"
            else None
        )
        metadata: dict[str, Any] = {
            "profile_name": profile_name,
            "source_hash": source_hash,
            "extraction_resolution_status": (
                relationship.resolution_status
            ),
            "extraction_target_entity_id": (
                target_entity.get("entity_id") if target_entity else None
            ),
            "extraction_target_file": (
                target_entity.get("file_path") if target_entity else None
            ),
            "extraction_target_line": (
                target_entity.get("start_line") if target_entity else None
            ),
        }
        if reference is not None:
            metadata.update({
                "import_type": reference.import_type,
                "imported_items": list(reference.imported_items),
                "import_statement": reference.statement,
            })

        payload: dict[str, Any] = {
            "repository_id": repository_id,
            "source_entity_id": (
                source_entity.get("entity_id") if source_entity else None
            ),
            "source_name": relationship.source,
            "relationship_type": relationship.relationship_type,
            "target_entity_id": (
                target_entity.get("entity_id") if target_entity else None
            ),
            "target_name": relationship.target,
            "source_file": relative_path,
            "target_file": (
                target_entity.get("file_path") if target_entity else None
            ),
            "language": language,
            "source_line": relationship.start_line,
            "target_line": (
                target_entity.get("start_line") if target_entity else None
            ),
            "resolution_status": relationship.resolution_status,
            "evidence": relationship.evidence,
            "metadata": metadata,
        }
        identity = {
            key: payload[key]
            for key in (
                "repository_id",
                "source_name",
                "relationship_type",
                "target_name",
                "source_file",
                "source_line",
                "evidence",
            )
        }
        relationship_id = hashlib.sha256(
            json.dumps(
                identity,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        payload["relationship_id"] = relationship_id

        previous = payloads_by_id.get(relationship_id)
        if previous is None or status_priority.get(
            payload["resolution_status"], 99
        ) < status_priority.get(previous["resolution_status"], 99):
            payloads_by_id[relationship_id] = payload

    return [
        payloads_by_id[relationship_id]
        for relationship_id in sorted(payloads_by_id)
    ]


def _manifest_entry(
    file_info: RepositoryFile,
    *,
    status: str,
    content_hash: str | None,
    file_size_bytes: int | None,
    detected_language: str | None = None,
    document_format: str | None = None,
    chunk_count: int = 0,
    is_binary: bool = False,
    is_oversized: bool = False,
    error: dict[str, str] | None = None,
    skip_reason: str | None = None,
    extraction_summary: dict[str, Any] | None = None,
    unsupported_reason: str | None = None,
) -> dict[str, Any]:
    entry = {
        "relative_path": file_info.relative_path,
        "extension": file_info.extension,
        "detected_language": detected_language,
        "document_format": document_format,
        "file_size_bytes": file_size_bytes,
        "sha256": content_hash,
        "processing_status": status,
        "chunk_count": chunk_count,
        "processed_at": _utc_timestamp(),
        "is_binary": is_binary,
        "is_oversized": is_oversized,
    }

    if error is not None:
        entry["error"] = error
    if skip_reason is not None:
        entry["skip_reason"] = skip_reason
    if extraction_summary is not None:
        entry["extraction_summary"] = extraction_summary
    if unsupported_reason is not None:
        entry["unsupported_reason"] = unsupported_reason

    return entry


def _processing_error(
    path: str,
    stage: str,
    exception: Exception,
) -> dict[str, str]:
    return {
        "path": path,
        "stage": stage,
        "error_type": type(exception).__name__,
        "message": str(exception),
    }


def _build_language_capabilities(
    files: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    capabilities: dict[str, dict[str, Any]] = {}
    metric_fields = (
        "files_parsed",
        "entities_extracted",
        "imports_extracted",
        "calls_extracted",
        "relationships_extracted",
        "chunks_generated",
    )

    for entry in files.values():
        language = entry.get("detected_language")
        if not language:
            continue

        normalized_language = normalize_language(language)
        profile = get_language_profile(normalized_language)
        capability = capabilities.setdefault(
            normalized_language,
            {
                "files_discovered": 0,
                "files_parsed": 0,
                "syntax_error_files": 0,
                "syntax_errors": 0,
                "entities_extracted": 0,
                "imports_extracted": 0,
                "calls_extracted": 0,
                "relationships_extracted": 0,
                "chunks_generated": 0,
                "profile_used": profile.profile_name,
                "generic_fallback_used": profile.generic_fallback,
                "entity_extraction_supported": not profile.generic_fallback,
                "generic_syntax_entity_extraction_supported": (
                    profile.generic_fallback
                ),
                "function_extraction_supported": any(
                    entity_type in {"function", "method"}
                    for entity_type in profile.definitions.values()
                ),
                "class_extraction_supported": any(
                    entity_type in {
                        "class",
                        "interface",
                        "struct",
                        "enum",
                        "trait",
                        "type",
                    }
                    for entity_type in profile.definitions.values()
                ),
                "import_extraction_supported": bool(profile.imports)
                or normalized_language == "ruby",
                "function_and_class_extraction_supported": (
                    any(
                        entity_type in {"function", "method"}
                        for entity_type in profile.definitions.values()
                    )
                    and any(
                        entity_type in {
                            "class",
                            "interface",
                            "struct",
                            "enum",
                            "trait",
                            "type",
                        }
                        for entity_type in profile.definitions.values()
                    )
                ),
                "relationship_extraction_supported": bool(
                    profile.definitions
                    or profile.imports
                    or profile.calls
                    or profile.generic_fallback
                ),
                "call_extraction_supported": bool(profile.calls),
                "unsupported": False,
                "unsupported_reason": None,
                "parser_available": False,
                "syntax_aware_chunking_supported": False,
            },
        )
        capability["files_discovered"] += 1
        summary = entry.get("extraction_summary", {})

        for field_name in metric_fields:
            capability[field_name] += int(
                summary.get(field_name, 0)
            )
        capability["parser_available"] = (
            capability["parser_available"]
            or bool(summary.get("files_parsed", 0))
        )
        capability["syntax_aware_chunking_supported"] = (
            capability["syntax_aware_chunking_supported"]
            or bool(summary.get("files_parsed", 0))
        )

        capability["syntax_error_files"] += int(
            summary.get("syntax_errors", 0) > 0
        )
        capability["syntax_errors"] += int(
            summary.get("syntax_errors", 0)
        )
        capability["generic_fallback_used"] = (
            capability["generic_fallback_used"]
            or bool(summary.get("generic_fallback_used", False))
        )
        if summary.get("profile_used"):
            capability["profile_used"] = summary["profile_used"]
        if entry.get("processing_status") == "unsupported_language":
            capability["unsupported"] = True
            capability["unsupported_reason"] = entry.get(
                "unsupported_reason"
            )

    return dict(sorted(capabilities.items()))


def _to_jsonl(chunks: list[RepositoryChunk]) -> str:
    return "".join(
        json.dumps(
            asdict(chunk),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
        for chunk in chunks
    )


def process_repository(
    repository_path: Path,
    repository_id: str | None = None,
    *,
    output_root: Path | None = None,
    options: ProcessorOptions | None = None,
    full_rebuild: bool = False,
) -> ProcessingResult:
    """Process source and documentation files into persisted unified chunks."""

    started_at = time.perf_counter()
    repository_path = Path(repository_path).resolve()

    if not repository_path.exists() or not repository_path.is_dir():
        raise ValueError(
            f"Invalid repository directory: {repository_path}"
        )

    selected_id = _validate_repository_id(
        repository_id or repository_path.name
    )
    selected_options = options or ProcessorOptions()
    selected_output_root = Path(
        output_root or PROJECT_ROOT / "data" / "processed"
    ).resolve()
    output_directory = (selected_output_root / selected_id).resolve()

    if _is_within(output_directory, repository_path):
        raise ValueError(
            "Processing artifacts must be saved outside the cloned repository."
        )

    manifest_path = output_directory / "file_manifest.json"
    chunks_path = output_directory / "chunks.jsonl"
    report_path = output_directory / "report.json"
    entities_path = output_directory / "entities.jsonl"
    relationships_path = output_directory / "relationships.jsonl"

    try:
        previous_manifest = _load_manifest(manifest_path)
    except ValueError:
        if not full_rebuild:
            raise
        LOGGER.warning(
            "Ignoring an unreadable manifest during full rebuild",
            extra={"manifest_path": str(manifest_path)},
            exc_info=True,
        )
        previous_manifest = {}

    if (
        not full_rebuild
        and manifest_path.exists()
        and not chunks_path.exists()
    ):
        raise ValueError(
            f"Existing manifest has no matching chunks file: {manifest_path}. "
            "Run with full_rebuild=True to regenerate artifacts."
        )
    previous_chunks = _load_chunks(chunks_path)
    previous_files = previous_manifest.get("files", {})
    previous_options = previous_manifest.get("processing_options")
    current_options = asdict(selected_options)
    may_reuse = (
        not full_rebuild
        and previous_manifest.get("processor_version")
        == PROCESSOR_VERSION
        and previous_manifest.get("repository_id") == selected_id
        and previous_manifest.get("repository_path")
        == str(repository_path)
        and previous_options == current_options
        and entities_path.is_file()
        and relationships_path.is_file()
    )

    previous_chunks_by_file: dict[str, list[RepositoryChunk]] = defaultdict(list)
    for chunk in previous_chunks:
        previous_chunks_by_file[chunk.file_path].append(chunk)

    previous_entities_by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    previous_relationships_by_file: dict[
        str, list[dict[str, Any]]
    ] = defaultdict(list)
    if may_reuse:
        for entity in _load_jsonl_records(entities_path):
            file_path = entity.get("file_path")
            if not isinstance(file_path, str):
                raise TypeError(
                    f"Persisted entity is missing file_path: {entities_path}"
                )
            previous_entities_by_file[file_path].append(entity)
        for relationship in _load_jsonl_records(relationships_path):
            file_path = relationship.get("source_file")
            if not isinstance(file_path, str):
                raise TypeError(
                    "Persisted relationship is missing source_file: "
                    f"{relationships_path}"
                )
            previous_relationships_by_file[file_path].append(relationship)

    if not full_rebuild:
        for path, entry in previous_files.items():
            if not isinstance(entry, dict):
                raise TypeError(
                    f"Invalid manifest entry for repository file: {path}"
                )
            expected_chunk_count = entry.get("chunk_count", 0)
            if (
                not isinstance(expected_chunk_count, int)
                or expected_chunk_count < 0
            ):
                raise ValueError(
                    f"Invalid chunk count in manifest entry: {path}"
                )
            if len(previous_chunks_by_file.get(path, ())) != expected_chunk_count:
                raise ValueError(
                    f"Manifest/chunk artifact mismatch for {path}. "
                    "Run with full_rebuild=True to regenerate artifacts."
                )

    discovery = discover_repository_files(repository_path)
    manifest_files: dict[str, dict[str, Any]] = {}
    reused_chunks: list[RepositoryChunk] = []
    generated_code_chunks = []
    generated_document_chunks = []
    entities_by_file: dict[str, list[dict[str, Any]]] = {}
    relationships_by_file: dict[str, list[dict[str, Any]]] = {}
    errors: list[dict[str, str]] = []
    detected_languages: set[str] = set()
    syntax_error_paths: list[str] = []
    reprocessed_files = 0
    unchanged_files = 0
    added_paths: list[str] = []
    modified_paths: list[str] = []
    current_paths = {
        file.relative_path for file in discovery.files
    }
    current_paths.update(
        path for path, _ in discovery.unreadable_paths
    )

    for relative_path, message in discovery.unreadable_paths:
        error = {
            "path": relative_path,
            "stage": "discovery",
            "error_type": "OSError",
            "message": message,
        }
        errors.append(error)
        manifest_files[relative_path] = {
            "relative_path": relative_path,
            "extension": Path(relative_path).suffix.lower(),
            "detected_language": None,
            "document_format": None,
            "file_size_bytes": None,
            "sha256": None,
            "processing_status": "unreadable",
            "chunk_count": 0,
            "processed_at": _utc_timestamp(),
            "is_binary": False,
            "is_oversized": False,
            "error": error,
        }

    for relative_path, message in discovery.unreadable_directories:
        errors.append({
            "path": relative_path,
            "stage": "discovery",
            "error_type": "OSError",
            "message": message,
        })

    for file_info in discovery.files:
        relative_path = file_info.relative_path
        previous_entry = previous_files.get(relative_path)

        if _is_sensitive_file(file_info.absolute_path):
            if previous_entry is None:
                added_paths.append(relative_path)
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="skipped",
                content_hash=None,
                file_size_bytes=file_info.size_bytes,
                skip_reason="sensitive_file_policy",
            )
            continue

        try:
            content, actual_size, content_hash, sample = _read_and_hash(
                file_info.absolute_path,
                selected_options.max_file_size_bytes,
            )
        except OSError as exc:
            error = _processing_error(
                relative_path,
                "read",
                exc,
            )
            errors.append(error)
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="unreadable",
                content_hash=None,
                file_size_bytes=file_info.size_bytes,
                error=error,
            )
            LOGGER.warning(
                "Repository file is unreadable",
                extra={
                    "repository_id": selected_id,
                    "relative_path": relative_path,
                    "error_type": type(exc).__name__,
                },
            )
            continue

        detected_language = (
            None
            if file_info.extension in DOCUMENTATION_EXTENSIONS
            else detect_language(file_info.absolute_path)
        )
        if detected_language:
            detected_languages.add(detected_language)

        oversized = actual_size > selected_options.max_file_size_bytes
        binary = is_binary_file(file_info.absolute_path, sample=sample)
        existing_hash = (
            previous_entry.get("sha256")
            if isinstance(previous_entry, dict)
            else None
        )
        previous_status = (
            previous_entry.get("processing_status")
            if isinstance(previous_entry, dict)
            else None
        )

        if (
            may_reuse
            and isinstance(previous_entry, dict)
            and existing_hash == content_hash
            and previous_status in REUSABLE_STATUSES
        ):
            manifest_files[relative_path] = previous_entry
            reused_chunks.extend(
                previous_chunks_by_file.get(relative_path, ())
            )
            entities_by_file[relative_path] = previous_entities_by_file.get(
                relative_path,
                [],
            )
            relationships_by_file[relative_path] = (
                previous_relationships_by_file.get(relative_path, [])
            )
            unchanged_files += 1
            if previous_entry.get("detected_language"):
                detected_languages.add(
                    previous_entry["detected_language"]
                )
            if previous_status == "processed_code_with_syntax_errors":
                syntax_error_paths.append(relative_path)
            if previous_entry.get("processing_status") in {
                "processed_code",
                "processed_code_with_syntax_errors",
            } and previous_entry.get("detected_language"):
                detected_languages.add(
                    previous_entry["detected_language"]
                )
            continue

        if previous_entry is None:
            added_paths.append(relative_path)
        elif existing_hash != content_hash:
            modified_paths.append(relative_path)
        reprocessed_files += 1

        if file_info.absolute_path.name.casefold() in IGNORED_FILENAMES:
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="skipped",
                content_hash=content_hash,
                file_size_bytes=actual_size,
                skip_reason="ignored_filename",
            )
            continue

        if binary:
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="binary",
                content_hash=content_hash,
                file_size_bytes=actual_size,
                detected_language=detected_language,
                is_binary=True,
                is_oversized=oversized,
            )
            continue

        if oversized:
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="oversized",
                content_hash=content_hash,
                file_size_bytes=actual_size,
                detected_language=detected_language,
                is_oversized=True,
            )
            continue

        document_format = None

        if file_info.extension in DOCUMENTATION_EXTENSIONS:
            document_format = detect_document_format(
                file_info.absolute_path
            )
        if document_format is None and detected_language is None:
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="unknown_extension",
                content_hash=content_hash,
                file_size_bytes=actual_size,
            )
            continue

        if (
            document_format is not None
            or detected_language is not None
        ) and not should_include_file(
            file_info.absolute_path,
            repository_path,
            max_file_size_bytes=selected_options.max_file_size_bytes,
            allow_unlisted_extension=detected_language is not None,
            binary_sample=sample,
        ):
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="skipped",
                content_hash=content_hash,
                file_size_bytes=actual_size,
                detected_language=detected_language,
                document_format=document_format,
                skip_reason="file_filter",
            )
            continue

        if document_format is not None:
            try:
                text = content.decode(
                    "utf-8-sig",
                    errors="replace",
                )
                document_chunks = chunk_document_text(
                    text=text,
                    file_path=relative_path,
                    document_format=document_format,
                    max_chunk_tokens=(
                        selected_options.document_max_chunk_tokens
                    ),
                    overlap_tokens=selected_options.overlap_tokens,
                )
                generated_document_chunks.extend(document_chunks)
                manifest_files[relative_path] = _manifest_entry(
                    file_info,
                    status="processed_documentation",
                    content_hash=content_hash,
                    file_size_bytes=actual_size,
                    document_format=document_format,
                    chunk_count=len(document_chunks),
                )
            except Exception as exc:
                error = _processing_error(
                    relative_path,
                    "documentation_chunking",
                    exc,
                )
                errors.append(error)
                manifest_files[relative_path] = _manifest_entry(
                    file_info,
                    status="failed",
                    content_hash=content_hash,
                    file_size_bytes=actual_size,
                    document_format=document_format,
                    error=error,
                )
                LOGGER.exception(
                    "Failed to process repository documentation",
                    extra={
                        "repository_id": selected_id,
                        "relative_path": relative_path,
                    },
                )
            continue

        normalized_language = normalize_language(detected_language)
        profile = get_language_profile(normalized_language)
        if not is_language_available(normalized_language):
            unsupported_reason = (
                "Tree-sitter grammar is not available in the installed "
                f"language pack: {normalized_language}"
            )
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="unsupported_language",
                content_hash=content_hash,
                file_size_bytes=actual_size,
                detected_language=detected_language,
                extraction_summary={
                    "profile_used": profile.profile_name,
                    "generic_fallback_used": profile.generic_fallback,
                    "files_parsed": 0,
                    "syntax_errors": 0,
                    "entities_extracted": 0,
                    "imports_extracted": 0,
                    "calls_extracted": 0,
                    "relationships_extracted": 0,
                    "chunks_generated": 0,
                },
                unsupported_reason=unsupported_reason,
            )
            continue

        parsed = None
        try:
            parsed = parse_source(
                source=content,
                language=detected_language,
                file_path=Path(relative_path),
            )
            extraction = extract_entities(parsed)
            code_chunks = chunk_code_file(
                parsed=parsed,
                extraction=extraction,
                relative_path=relative_path,
                max_chunk_tokens=(
                    selected_options.code_max_chunk_tokens
                ),
                overlap_tokens=selected_options.overlap_tokens,
            )
            generated_code_chunks.extend(code_chunks)
            entities_by_file[relative_path] = _entity_payloads(
                extraction.entities,
                repository_id=selected_id,
                relative_path=relative_path,
                source_hash=content_hash,
                profile_name=extraction.profile_name,
                generic_fallback_used=(
                    extraction.generic_fallback_used
                ),
            )
            relationships_by_file[relative_path] = (
                _relationship_payloads(
                    extraction.relationships,
                    entities_by_file[relative_path],
                    extraction.imports,
                    repository_id=selected_id,
                    relative_path=relative_path,
                    language=normalize_language(detected_language),
                    source_hash=content_hash,
                    profile_name=extraction.profile_name,
                )
            )
            extraction_summary = {
                "profile_used": extraction.profile_name,
                "generic_fallback_used": (
                    extraction.generic_fallback_used
                ),
                "files_parsed": 1,
                "syntax_errors": int(parsed.has_error),
                "entities_extracted": len(extraction.entities),
                "imports_extracted": len(extraction.imports),
                "calls_extracted": len(extraction.calls),
                "relationships_extracted": len(
                    extraction.relationships
                ),
                "chunks_generated": len(code_chunks),
            }

            if parsed.has_error:
                syntax_error_paths.append(relative_path)
                status = "processed_code_with_syntax_errors"
            else:
                status = "processed_code"

            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status=status,
                content_hash=content_hash,
                file_size_bytes=actual_size,
                detected_language=detected_language,
                chunk_count=len(code_chunks),
                extraction_summary=extraction_summary,
            )
        except Exception as exc:
            extraction_summary = {
                "profile_used": profile.profile_name,
                "generic_fallback_used": profile.generic_fallback,
                "files_parsed": int(parsed is not None),
                "syntax_errors": int(
                    parsed is not None and parsed.has_error
                ),
                "entities_extracted": 0,
                "imports_extracted": 0,
                "calls_extracted": 0,
                "relationships_extracted": 0,
                "chunks_generated": 0,
            }
            error = _processing_error(
                relative_path,
                "code_processing",
                exc,
            )
            errors.append(error)
            manifest_files[relative_path] = _manifest_entry(
                file_info,
                status="failed",
                content_hash=content_hash,
                file_size_bytes=actual_size,
                detected_language=detected_language,
                error=error,
                extraction_summary=extraction_summary,
            )
            LOGGER.exception(
                "Failed to process repository source file",
                extra={
                    "repository_id": selected_id,
                    "relative_path": relative_path,
                },
            )

    newly_generated_chunks = combine_chunks(
        code_chunks=generated_code_chunks,
        document_chunks=generated_document_chunks,
    )
    chunks = reused_chunks + newly_generated_chunks
    chunks.sort(
        key=lambda chunk: (
            chunk.file_path.casefold(),
            chunk.start_line,
            chunk.source_type,
            chunk.qualified_name or chunk.section_title or "",
        )
    )

    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError(
            "Duplicate chunk IDs found in the complete repository collection."
        )

    entity_records = sorted(
        (
            entity
            for records in entities_by_file.values()
            for entity in records
        ),
        key=lambda entity: (
            entity["file_path"].casefold(),
            entity["start_line"],
            entity["entity_type"],
            entity["qualified_name"],
            entity["entity_id"],
        ),
    )
    entity_ids = [entity["entity_id"] for entity in entity_records]
    if len(entity_ids) != len(set(entity_ids)):
        raise ValueError("Duplicate entity IDs found in repository output.")
    relationship_records = sorted(
        (
            relationship
            for records in relationships_by_file.values()
            for relationship in records
        ),
        key=lambda relationship: (
            relationship["source_file"].casefold(),
            relationship["source_line"],
            relationship["relationship_type"],
            relationship["source_name"],
            relationship["target_name"],
            relationship["relationship_id"],
        ),
    )
    relationship_ids = [
        relationship["relationship_id"]
        for relationship in relationship_records
    ]
    if len(relationship_ids) != len(set(relationship_ids)):
        raise ValueError(
            "Duplicate relationship IDs found in repository output."
        )

    deleted_paths = sorted(
        set(previous_files) - current_paths
    )
    current_chunk_ids = set(chunk_ids)
    stale_chunk_ids = sorted(
        chunk.chunk_id
        for chunk in previous_chunks
        if chunk.chunk_id not in current_chunk_ids
    )

    for path in deleted_paths:
        LOGGER.info(
            "Repository file was deleted",
            extra={
                "repository_id": selected_id,
                "relative_path": path,
            },
        )

    for entry in manifest_files.values():
        if entry.get("detected_language"):
            detected_languages.add(entry["detected_language"])

    chunk_statistics = get_chunk_statistics(chunks)
    status_counts = Counter(
        entry.get("processing_status", "unknown")
        for entry in manifest_files.values()
    )
    files_by_status: dict[str, list[str]] = defaultdict(list)
    for path, entry in sorted(manifest_files.items()):
        files_by_status[entry.get("processing_status", "unknown")].append(
            path
        )

    language_capabilities = _build_language_capabilities(
        manifest_files
    )
    processed_languages = sorted(
        language
        for language, capability in language_capabilities.items()
        if capability["files_parsed"] > 0
    )
    document_formats = sorted({
        entry["document_format"]
        for entry in manifest_files.values()
        if entry.get("document_format")
        and entry.get("processing_status") == "processed_documentation"
    })
    duration = time.perf_counter() - started_at

    manifest = {
        "schema_version": 1,
        "processor_version": PROCESSOR_VERSION,
        "repository_id": selected_id,
        "repository_path": str(repository_path),
        "generated_at": _utc_timestamp(),
        "processing_options": current_options,
        "files": dict(sorted(manifest_files.items())),
    }
    report = {
        "schema_version": 1,
        "repository_id": selected_id,
        "repository_path": str(repository_path),
        "total_discovered_files": (
            len(discovery.files) + len(discovery.unreadable_paths)
        ),
        "processed_code_files": (
            status_counts["processed_code"]
            + status_counts["processed_code_with_syntax_errors"]
        ),
        "processed_documentation_files": status_counts[
            "processed_documentation"
        ],
        "unsupported_files": status_counts["unsupported_language"],
        "unknown_extension_files": status_counts["unknown_extension"],
        "binary_files": sum(
            bool(entry.get("is_binary"))
            for entry in manifest_files.values()
        ),
        "oversized_files": sum(
            bool(entry.get("is_oversized"))
            for entry in manifest_files.values()
        ),
        "unreadable_files": status_counts["unreadable"],
        "failed_files": status_counts["failed"],
        "files_with_syntax_errors": sorted(syntax_error_paths),
        "syntax_error_file_count": len(syntax_error_paths),
        "skipped_files": sum(
            status_counts[status]
            for status in (
                "skipped",
                "unsupported_language",
                "unknown_extension",
                "binary",
                "oversized",
                "unreadable",
            )
        ),
        "skipped_symlinks": len(discovery.skipped_symlink_paths),
        "skipped_symlink_paths": discovery.skipped_symlink_paths,
        "excluded_directories": discovery.excluded_directories,
        "code_chunks": chunk_statistics["code_chunks"],
        "documentation_chunks": chunk_statistics[
            "documentation_chunks"
        ],
        "total_chunks": chunk_statistics["total_chunks"],
        "entity_count": len(entity_records),
        "relationship_count": len(relationship_records),
        "unique_files": chunk_statistics["unique_files"],
        "estimated_tokens": chunk_statistics[
            "total_estimated_tokens"
        ],
        "languages_detected": sorted(detected_languages),
        "languages_processed": processed_languages,
        "language_capabilities": language_capabilities,
        "documentation_formats": document_formats,
        "processing_duration_seconds": round(duration, 6),
        "files_reprocessed": reprocessed_files,
        "files_unchanged": unchanged_files,
        "files_added": sorted(added_paths),
        "files_modified": sorted(modified_paths),
        "files_deleted": deleted_paths,
        "stale_chunk_ids": stale_chunk_ids,
        "full_rebuild": full_rebuild,
        "files_by_status": dict(sorted(files_by_status.items())),
        "error_details": errors,
    }

    chunks_jsonl = _to_jsonl(chunks)
    _atomic_write_text(
        entities_path,
        _to_jsonl_records(entity_records),
    )
    _atomic_write_text(
        relationships_path,
        _to_jsonl_records(relationship_records),
    )
    _atomic_write_text(chunks_path, chunks_jsonl)
    _write_json(manifest_path, manifest)
    _write_json(report_path, report)

    LOGGER.info(
        "Repository processing completed",
        extra={
            "repository_id": selected_id,
            "total_discovered_files": report["total_discovered_files"],
            "total_chunks": report["total_chunks"],
            "failed_files": report["failed_files"],
            "processing_duration_seconds": report[
                "processing_duration_seconds"
            ],
        },
    )

    return ProcessingResult(
        repository_id=selected_id,
        output_directory=output_directory,
        chunks=chunks,
        manifest=manifest,
        report=report,
    )
