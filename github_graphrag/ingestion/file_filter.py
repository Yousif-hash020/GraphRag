
from pathlib import Path

# Directories that should never be scanned
EXCLUDED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
    "target",
    "vendor",
    ".next",
    ".nuxt",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    "site-packages",
    "coverage",
}


# Supported programming and documentation files
SUPPORTED_EXTENSIONS = {
    # Python
    ".py", ".pyi",

    # JavaScript / TypeScript
    ".js", ".jsx", ".ts", ".tsx",

    # Other programming languages
    ".java", ".go", ".rs", ".c", ".cpp",
    ".h", ".hpp", ".cs", ".php", ".rb",
    ".swift", ".kt", ".kts", ".scala",

    # Web development
    ".html", ".css", ".scss", ".vue", ".svelte",

    # Configuration
    ".json", ".yaml", ".yml", ".toml",
    ".ini", ".xml", ".properties",

    # Shell and database
    ".sh", ".bash", ".sql",

    # Documentation
    ".md", ".rst", ".txt",
}


# Important files without conventional extensions
SPECIAL_FILENAMES = {
    "dockerfile",
    "makefile",
    "jenkinsfile",
    "procfile",
    "readme",
    "license",
    "changelog",
    "contributing",
    ".gitignore",
    ".dockerignore",
}


# Dependency lockfiles
IGNORED_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "poetry.lock",
    "cargo.lock",
    "go.sum",
}


# Files that may contain credentials or private keys
SENSITIVE_FILENAMES = {
    "credentials.json",
    "service-account.json",
    "service_account.json",
    "secrets.json",
    "secrets.yaml",
    "secrets.yml",
    "secrets.toml",
    "token.json",
    "client_secret.json",
    "id_rsa",
    "id_ed25519",
}


SENSITIVE_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".keystore",
    ".jks",
}


# Safe environment example files
ALLOWED_ENV_FILES = {
    ".env.example",
    ".env.sample",
    ".env.template",
}


# Maximum file size: 1 MB
MAX_FILE_SIZE_BYTES = 1_000_000


def is_binary_file(
    file_path: Path,
    sample: bytes | None = None,
) -> bool:
    """Check whether a file contains binary data."""

    if sample is not None:
        return b"\x00" in sample

    try:
        with file_path.open("rb") as file:
            sample = file.read(8192)

        return b"\x00" in sample

    except OSError:
        return True


def should_include_file(
    file_path: Path,
    repo_root: Path,
    max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
    allow_unlisted_extension: bool = False,
    binary_sample: bytes | None = None,
) -> bool:
    """Determine whether a repository file should be indexed."""

    file_path = Path(file_path)
    repo_root = Path(repo_root)

    if max_file_size_bytes < 0:
        raise ValueError("max_file_size_bytes must be non-negative.")

    try:
        relative_path = file_path.relative_to(repo_root)
    except ValueError:
        return False

    # Exclude symbolic links
    if file_path.is_symlink():
        return False

    # Exclude unwanted directories
    if any(
        part.lower() in EXCLUDED_DIRS
        for part in relative_path.parts[:-1]
    ):
        return False

    filename = file_path.name.lower()

    # Exclude dependency lockfiles
    if filename in IGNORED_FILENAMES:
        return False

    # Exclude sensitive files
    if filename in SENSITIVE_FILENAMES:
        return False

    if file_path.suffix.lower() in SENSITIVE_EXTENSIONS:
        return False

    # Exclude real environment files
    if filename == ".env":
        return False

    if (
        filename.startswith(".env.")
        and filename not in ALLOWED_ENV_FILES
    ):
        return False

    # Check supported extensions
    if (
        filename not in SPECIAL_FILENAMES
        and file_path.suffix.lower() not in SUPPORTED_EXTENSIONS
        and not allow_unlisted_extension
    ):
        return False

    # Check file existence and size
    try:
        if not file_path.is_file():
            return False

        if file_path.stat().st_size > max_file_size_bytes:
            return False

    except OSError:
        return False

    # Exclude binary files
    return not is_binary_file(file_path, sample=binary_sample)
