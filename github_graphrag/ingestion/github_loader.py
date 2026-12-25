
import hashlib
import re
import shutil
from pathlib import Path
from urllib.parse import urlparse

from git import Repo
from git.exc import (
    GitCommandError,
    InvalidGitRepositoryError,
    NoSuchPathError,
)

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Where cloned repositories will be stored
REPOSITORY_DIR = PROJECT_ROOT / "data" / "repositories"


def normalize_github_url(url: str) -> tuple[str, str, str]:
    """
    Validate GitHub URL and extract owner and repository name.
    """

    parsed = urlparse(url.strip())

    if parsed.scheme != "https":
        raise ValueError("Only HTTPS GitHub URLs are supported.")

    if parsed.netloc.lower() != "github.com":
        raise ValueError("Invalid GitHub domain.")

    if parsed.query or parsed.fragment:
        raise ValueError("Query parameters and fragments are not allowed.")

    parts = [
        part for part in parsed.path.strip("/").split("/")
        if part
    ]

    if len(parts) != 2:
        raise ValueError(
            "Invalid URL. Expected: https://github.com/owner/repository"
        )

    owner, repository = parts

    repository = repository.removesuffix(".git")

    for value in (owner, repository):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", value):
            raise ValueError("Invalid owner or repository name.")

        if value in {".", ".."}:
            raise ValueError("Invalid repository path.")

    normalized_url = (
        f"https://github.com/{owner}/{repository}.git"
    )

    return normalized_url, owner, repository


def clone_repository(repository_url: str) -> Path:
    """
    Clone a public GitHub repository locally.
    """

    # Step 1: Validate URL
    normalized_url, owner, repository = normalize_github_url(
        repository_url
    )

    # Step 2: Create repository directory
    REPOSITORY_DIR.mkdir(parents=True, exist_ok=True)

    # Step 3: Generate unique folder name
    url_hash = hashlib.sha256(
        normalized_url.lower().encode("utf-8")
    ).hexdigest()[:10]

    folder_name = (
        f"{owner.lower()}__{repository.lower()}-{url_hash}"
    )

    local_path = REPOSITORY_DIR / folder_name

    # Step 4: Check whether repository already exists
    if local_path.exists():

        try:
            existing_repo = Repo(local_path)
            existing_url = existing_repo.remotes.origin.url

            expected_url = normalized_url.lower().removesuffix(".git")
            actual_url = existing_url.lower().removesuffix(".git")

            if actual_url != expected_url:
                raise RuntimeError(
                    "Existing repository URL does not match."
                )

            if existing_repo.is_dirty(untracked_files=True, submodules=True):
                raise RuntimeError(
                    "Existing repository has uncommitted or untracked changes; "
                    "synchronization was stopped to preserve them."
                )

            if existing_repo.head.is_detached:
                raise RuntimeError(
                    "Existing repository is checked out at a detached revision; "
                    "check out a branch tracking origin before synchronizing."
                )

            branch = existing_repo.active_branch
            tracking_branch = branch.tracking_branch()
            if tracking_branch is None:
                raise RuntimeError(
                    f"Branch '{branch.name}' has no upstream; configure a "
                    "branch tracking origin before synchronizing."
                )
            if tracking_branch.remote_name != "origin":
                raise RuntimeError(
                    f"Branch '{branch.name}' tracks remote "
                    f"'{tracking_branch.remote_name}', not origin."
                )

            try:
                existing_repo.remotes.origin.fetch()
            except (GitCommandError, OSError) as exc:
                raise RuntimeError(
                    f"Could not fetch updates for existing repository: {exc}"
                ) from exc

            try:
                existing_repo.git.merge("--ff-only", tracking_branch.name)
            except GitCommandError as exc:
                raise RuntimeError(
                    f"Could not fast-forward branch '{branch.name}' to "
                    f"'{tracking_branch.name}'; local and remote histories "
                    "may have diverged. No local changes were discarded."
                ) from exc

            print("Repository synchronized with origin.")

            return local_path

        except (
            InvalidGitRepositoryError,
            NoSuchPathError,
            AttributeError,
            IndexError,
        ) as exc:
            raise RuntimeError(
                f"Existing repository directory is invalid: {exc}"
            ) from exc

    # Step 5: Clone repository
    print(f"Cloning repository: {owner}/{repository}")

    try:

        Repo.clone_from(
            normalized_url,
            local_path,
            depth=1,
            single_branch=True,
        )

    except (GitCommandError, OSError) as exc:

        shutil.rmtree(local_path, ignore_errors=True)

        raise RuntimeError(
            f"Repository cloning failed: {exc}"
        ) from exc

    print("Repository cloned successfully!")
    print(f"Local path: {local_path}")

    return local_path
