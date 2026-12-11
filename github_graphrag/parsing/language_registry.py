
from pathlib import Path

from tree_sitter_language_pack import detect_language_from_path


# Documentation will be processed separately as text.
DOCUMENTATION_EXTENSIONS = {
    ".md",
    ".rst",
    ".txt",
}


def detect_language(file_path: Path) -> str | None:
    """
    Detect programming or structured-data language
    from the file path.
    """

    file_path = Path(file_path)

    # Documentation is not source-code AST input.
    if file_path.suffix.lower() in DOCUMENTATION_EXTENSIONS:
        return None

    language = detect_language_from_path(
        str(file_path)
    )

    return language
