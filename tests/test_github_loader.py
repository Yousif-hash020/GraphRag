from pathlib import Path

import pytest
from git import Repo
from git.exc import GitCommandError

from github_graphrag.ingestion import github_loader


@pytest.fixture
def repository_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Repo, Repo, Path]:
    remote_path = tmp_path / "remote.git"
    seed_path = tmp_path / "seed"
    seed_path.mkdir()
    seed = Repo.init(seed_path, initial_branch="main")
    with seed.config_writer() as config:
        config.set_value("user", "name", "GraphRAG tests")
        config.set_value("user", "email", "tests@example.invalid")
    (seed_path / "README.md").write_text("first revision\n", encoding="utf-8")
    seed.index.add(["README.md"])
    seed.index.commit("initial revision")

    bare = Repo.init(remote_path, bare=True)
    seed.create_remote("origin", str(remote_path))
    seed.git.push("--set-upstream", "origin", "main")
    bare.git.symbolic_ref("HEAD", "refs/heads/main")

    monkeypatch.setattr(
        github_loader,
        "REPOSITORY_DIR",
        tmp_path / "repositories",
    )
    monkeypatch.setattr(
        github_loader,
        "normalize_github_url",
        lambda _url: (remote_path.as_posix(), "owner", "repo"),
    )
    local_path = github_loader.clone_repository("ignored by test normalizer")
    return seed, Repo(local_path), local_path


def _commit_revision(seed: Repo, message: str, content: str) -> None:
    readme = Path(seed.working_tree_dir) / "README.md"
    readme.write_text(content, encoding="utf-8")
    seed.index.add(["README.md"])
    seed.index.commit(message)
    seed.git.push("origin", "main")


def test_existing_repository_fast_forwards_to_new_remote_commit(
    repository_pair: tuple[Repo, Repo, Path],
) -> None:
    seed, local, local_path = repository_pair
    _commit_revision(seed, "new revision", "second revision\n")

    result = github_loader.clone_repository("ignored by test normalizer")

    assert result == local_path
    assert local.head.commit.hexsha == seed.head.commit.hexsha
    assert (local_path / "README.md").read_text(encoding="utf-8") == "second revision\n"


def test_existing_repository_with_unchanged_remote_is_unchanged(
    repository_pair: tuple[Repo, Repo, Path],
) -> None:
    _seed, local, local_path = repository_pair
    before = local.head.commit.hexsha

    result = github_loader.clone_repository("ignored by test normalizer")

    assert result == local_path
    assert local.head.commit.hexsha == before


def test_existing_repository_with_incorrect_remote_is_rejected(
    repository_pair: tuple[Repo, Repo, Path],
) -> None:
    _seed, local, _local_path = repository_pair
    local.remotes.origin.set_url("https://github.com/another/repository.git")

    with pytest.raises(RuntimeError, match="URL does not match"):
        github_loader.clone_repository("ignored by test normalizer")


def test_existing_repository_with_local_changes_is_preserved(
    repository_pair: tuple[Repo, Repo, Path],
) -> None:
    _seed, local, local_path = repository_pair
    readme = local_path / "README.md"
    readme.write_text("user changes\n", encoding="utf-8")
    before = local.head.commit.hexsha

    with pytest.raises(RuntimeError, match="uncommitted or untracked changes"):
        github_loader.clone_repository("ignored by test normalizer")

    assert local.head.commit.hexsha == before
    assert readme.read_text(encoding="utf-8") == "user changes\n"


def test_fetch_failure_is_reported_without_changing_checkout(
    repository_pair: tuple[Repo, Repo, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed, local, local_path = repository_pair
    before = local.head.commit.hexsha

    def fail_fetch(*_args: object, **_kwargs: object) -> None:
        raise GitCommandError("fetch", 1, stderr="simulated fetch failure")

    monkeypatch.setattr(type(local.remotes.origin), "fetch", fail_fetch)
    with pytest.raises(RuntimeError, match="Could not fetch updates"):
        github_loader.clone_repository("ignored by test normalizer")

    assert local.head.commit.hexsha == before
    assert (local_path / "README.md").read_text(encoding="utf-8") == "first revision\n"


def test_diverged_history_is_not_reset_or_discarded(
    repository_pair: tuple[Repo, Repo, Path],
) -> None:
    seed, local, local_path = repository_pair
    local_readme = local_path / "README.md"
    local_readme.write_text("local committed revision\n", encoding="utf-8")
    local.index.add(["README.md"])
    local.index.commit("local revision")
    local_head = local.head.commit.hexsha

    _commit_revision(seed, "remote revision", "remote revision\n")

    with pytest.raises(RuntimeError, match="may have diverged"):
        github_loader.clone_repository("ignored by test normalizer")

    assert local.head.commit.hexsha == local_head
    assert local_readme.read_text(encoding="utf-8") == "local committed revision\n"
