from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from github_graphrag.config import get_settings
from github_graphrag.embeddings.pipeline import EmbeddingPipeline
from github_graphrag.embeddings.storage import EmbeddingStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate resumable Gemini Embedding 2 vectors."
    )
    parser.add_argument(
        "--repository",
        required=True,
        help="Path to a processed repository containing chunks.jsonl.",
    )
    parser.add_argument(
        "--limit",
        type=_positive_integer,
        help="Process at most this many valid, unique chunks.",
    )
    parser.add_argument(
        "--max-api-calls",
        type=_positive_integer,
        help="Stop after issuing at most this many API requests.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report chunks without calling Gemini or writing artifacts.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a matching interrupted or failed checkpoint.",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Regenerate selected vectors even when valid embeddings exist.",
    )
    operations = parser.add_mutually_exclusive_group()
    operations.add_argument(
        "--stats",
        action="store_true",
        help="Show the last manifest or stored embedding statistics.",
    )
    operations.add_argument(
        "--validate-stored",
        action="store_true",
        help="Validate SQLite integrity and all stored vector records.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and args.force_rebuild:
        parser.error("--resume and --force-rebuild cannot be combined.")
    if args.stats:
        result = _read_stats(Path(args.repository))
        exit_code = 0
    elif args.validate_stored:
        with EmbeddingStore(
            Path(args.repository) / "embeddings.sqlite3",
            read_only=True,
        ) as store:
            result = store.validate_all()
        exit_code = 0
    else:
        result = EmbeddingPipeline().run(
            args.repository,
            limit=args.limit,
            max_api_calls=args.max_api_calls,
            force_rebuild=args.force_rebuild,
            dry_run=args.dry_run,
            resume=args.resume,
        )
        exit_code = 0
        if result.get("run_status") == "quota_exhausted":
            print(
                "\n".join(
                    (
                        "GEMINI DAILY QUOTA EXHAUSTED",
                        "Embedding pipeline paused safely.",
                        f"Valid embeddings: {result.get('stored_embeddings', 0)}",
                        f"Failed chunks: {result.get('failed_embeddings', 0)}",
                        f"Pending chunks: {result.get('pending_embeddings', 0)}",
                        "No existing embeddings were deleted.",
                        "Resume after quota becomes available.",
                    )
                ),
                file=sys.stderr,
            )
            if get_settings().gemini_embedding_quota_pause_exit_nonzero:
                exit_code = 75
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return exit_code


def _read_stats(repository: Path) -> dict[str, object]:
    repository = repository.resolve()
    manifest_path = repository / "embedding_manifest.json"
    previous: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError("Could not read embedding manifest.") from exc
        if not isinstance(data, dict):
            raise ValueError("Embedding manifest must contain a JSON object.")
        previous = data

    database_path = repository / "embeddings.sqlite3"
    if not database_path.is_file():
        if previous:
            return {**previous, "statistics_source": "manifest_only"}
        raise FileNotFoundError(f"Embedding database not found: {database_path}")

    with EmbeddingStore(database_path, read_only=True) as store:
        database_stats = store.statistics(
            fallback_total=(
                previous.get("total_chunks")
                if isinstance(previous.get("total_chunks"), int)
                else None
            )
        )

    compared_fields = (
        "total_chunks",
        "stored_embeddings",
        "valid_embeddings",
        "completed_embeddings",
        "skipped_embeddings",
        "failed_embeddings",
        "pending_embeddings",
        "stale_embeddings",
        "duplicate_embeddings",
        "api_request_count",
        "retry_count",
        "run_status",
        "model_name",
        "output_dimension",
        "embedding_space_id",
        "source_chunk_manifest_hash",
    )
    discrepancy_fields = {
        key: {
            "manifest": previous.get(key),
            "database": database_stats.get(key),
        }
        for key in compared_fields
        if previous.get(key) != database_stats.get(key)
    }

    same_source = (
        not previous
        or previous.get("source_chunk_manifest_hash")
        == database_stats.get("source_chunk_manifest_hash")
    )
    result: dict[str, Any] = {
        **(previous if same_source else {}),
        **database_stats,
        "repository_id": previous.get("repository_id", repository.name),
        "statistics_source": "sqlite",
        "manifest_discrepancy": {
            "detected": bool(discrepancy_fields),
            "fields": discrepancy_fields,
        },
    }
    if database_path.exists():
        result["storage_size_bytes"] = database_path.stat().st_size
    if discrepancy_fields:
        _write_json_atomic(manifest_path, result)
    return result


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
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
            temp_name = temporary.name
            json.dump(value, temporary, ensure_ascii=False, indent=2, sort_keys=True)
            temporary.write("\n")
        os.replace(temp_name, path)
    except OSError:
        if temp_name is not None:
            try:
                Path(temp_name).unlink()
            except FileNotFoundError:
                pass
        raise


def _positive_integer(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
