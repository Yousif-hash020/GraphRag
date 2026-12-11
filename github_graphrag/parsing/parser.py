
from dataclasses import dataclass
from pathlib import Path
from threading import local
from typing import Any

from tree_sitter_language_pack import Pack

from github_graphrag.parsing.language_registry import (
    detect_language,
)

# Create one shared language pack.
_language_pack = Pack.new()

# Keep parser instances separate per thread.
_parser_state = local()


@dataclass(frozen=True)
class ParsedFile:
    """Result of parsing a source file."""

    file_path: Path | None
    language: str
    source_bytes: bytes
    tree: Any
    root_node_type: str
    has_error: bool


def get_language_parser(language: str):
    """Get or reuse a parser for a programming language."""

    if not hasattr(_parser_state, "parsers"):
        _parser_state.parsers = {}

    if language not in _parser_state.parsers:

        try:
            _parser_state.parsers[language] = (
                _language_pack.parser(language)
            )

        except Exception as exc:
            raise RuntimeError(
                f"Could not initialize {language} parser: {exc}"
            ) from exc

    return _parser_state.parsers[language]


def is_language_available(language: str) -> bool:
    """Return whether the installed language pack provides this grammar."""

    try:
        get_language_parser(language)
    except RuntimeError:
        return False
    return True


def parse_source(
    source: str | bytes,
    language: str,
    file_path: Path | None = None,
) -> ParsedFile:
    """Parse source code and generate a syntax tree."""

    if isinstance(source, str):
        source_bytes = source.encode("utf-8")
    else:
        source_bytes = source

    try:
        source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Source file is not valid UTF-8."
        ) from exc

    parser = get_language_parser(language)

    # New v2 API accepts raw bytes through parse_bytes().
    tree = parser.parse(source_bytes)

    if tree is None:
        raise RuntimeError(
            f"Tree-sitter failed to parse: {file_path or language}"
        )

    root = tree.root_node

    return ParsedFile(
        file_path=file_path,
        language=language,
        source_bytes=source_bytes,
        tree=tree,
        root_node_type=root.type,
        has_error=root.has_error,
    )


def parse_file(file_path: Path) -> ParsedFile:
    """Read and parse a source file."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(file_path)

    language = detect_language(file_path)

    if language is None:
        raise ValueError(
            f"No Tree-sitter language detected: {file_path}"
        )

    source_bytes = file_path.read_bytes()

    return parse_source(
        source=source_bytes,
        language=language,
        file_path=file_path,
    )
