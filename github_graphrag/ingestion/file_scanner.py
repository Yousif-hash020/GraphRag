
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from github_graphrag.ingestion.file_filter import (
    EXCLUDED_DIRS,
    MAX_FILE_SIZE_BYTES,
    should_include_file,
)


@dataclass
class RepositoryFile:
    """Metadata of a supported repository file."""

    relative_path: str
    absolute_path: Path
    extension: str
    size_bytes: int


@dataclass
class RepositoryScanResult:
    """Complete repository scanning statistics."""

    files: list[RepositoryFile]
    scanned_files: int
    excluded_files: int
    included_size_bytes: int
    scanned_size_bytes: int
    skipped_symlinks: int
    unreadable_files: int
    extension_counts: dict[str, int]


@dataclass
class RepositoryDiscoveryResult:
    """All regular files found outside excluded directories."""

    files: list[RepositoryFile]
    unreadable_paths: list[tuple[str, str]]
    unreadable_directories: list[tuple[str, str]]
    skipped_symlink_paths: list[str]
    excluded_directories: int


def discover_repository_files(
    repo_path: Path,
) -> RepositoryDiscoveryResult:
    """Discover regular files without following symlinks or filtering by type."""

    repo_path = Path(repo_path).resolve()

    if not repo_path.exists() or not repo_path.is_dir():
        raise ValueError(
            f"Invalid repository directory: {repo_path}"
        )

    directories = [repo_path]
    files = []
    unreadable_paths = []
    unreadable_directories = []
    skipped_symlink_paths = []
    excluded_directories = 0

    while directories:
        current_path = directories.pop()

        try:
            with os.scandir(current_path) as entries:
                ordered_entries = sorted(
                    entries,
                    key=lambda entry: entry.name.casefold(),
                    reverse=True,
                )
        except OSError as exc:
            relative_path = current_path.relative_to(
                repo_path
            ).as_posix()
            unreadable_directories.append(
                (relative_path or ".", str(exc))
            )
            continue

        for entry in ordered_entries:
            entry_path = Path(entry.path)
            relative_path = entry_path.relative_to(
                repo_path
            ).as_posix()

            try:
                if entry.is_symlink():
                    skipped_symlink_paths.append(
                        relative_path
                    )
                    continue

                if entry.is_dir(follow_symlinks=False):
                    if entry.name.casefold() in EXCLUDED_DIRS:
                        excluded_directories += 1
                    else:
                        directories.append(entry_path)
                    continue

                if not entry.is_file(follow_symlinks=False):
                    continue

                file_stat = entry.stat(
                    follow_symlinks=False
                )

            except OSError as exc:
                unreadable_paths.append(
                    (relative_path, str(exc))
                )
                continue

            files.append(
                RepositoryFile(
                    relative_path=relative_path,
                    absolute_path=entry_path,
                    extension=entry_path.suffix.lower(),
                    size_bytes=file_stat.st_size,
                )
            )

    files.sort(
        key=lambda file: file.relative_path.casefold()
    )
    unreadable_paths.sort(key=lambda item: item[0].casefold())
    unreadable_directories.sort(
        key=lambda item: item[0].casefold()
    )
    skipped_symlink_paths.sort(key=str.casefold)

    return RepositoryDiscoveryResult(
        files=files,
        unreadable_paths=unreadable_paths,
        unreadable_directories=unreadable_directories,
        skipped_symlink_paths=skipped_symlink_paths,
        excluded_directories=excluded_directories,
    )


def scan_repository_report(
    repo_path: Path,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> RepositoryScanResult:

    repo_path = Path(repo_path).resolve()

    if max_file_size_bytes < 0:
        raise ValueError("max_file_size_bytes must be non-negative.")

    discovery = discover_repository_files(repo_path)
    collected_files = []
    excluded_files = 0
    included_size_bytes = 0
    scanned_size_bytes = sum(
        file.size_bytes for file in discovery.files
    )
    extension_counter = Counter()

    for file_info in discovery.files:
        if not should_include_file(
            file_info.absolute_path,
            repo_path,
            max_file_size_bytes=max_file_size_bytes,
        ):
            excluded_files += 1
            continue

        collected_files.append(file_info)
        included_size_bytes += file_info.size_bytes

        extension = file_info.extension or "[no extension]"
        extension_counter[extension] += 1

    return RepositoryScanResult(
        files=collected_files,
        scanned_files=len(discovery.files),
        excluded_files=excluded_files,
        included_size_bytes=included_size_bytes,
        scanned_size_bytes=scanned_size_bytes,
        skipped_symlinks=len(discovery.skipped_symlink_paths),
        unreadable_files=len(discovery.unreadable_paths),
        extension_counts=dict(
            sorted(extension_counter.items())
        ),
    )


def scan_repository(repo_path: Path) -> list[RepositoryFile]:
    """Return only supported repository files."""

    result = scan_repository_report(repo_path)

    return result.files
