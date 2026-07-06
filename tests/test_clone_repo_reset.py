import logging
import subprocess
from pathlib import Path

from git import Repo

from hyperagent.utils import clone_repo


def _git(args, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def test_clone_repo_resets_existing_checkout(tmp_path, monkeypatch):
    source_repo = tmp_path / "source"
    source_repo.mkdir()
    _git(["init"], source_repo)
    _git(["config", "user.name", "HyperAgent Tests"], source_repo)
    _git(["config", "user.email", "tests@example.com"], source_repo)

    tracked_file = source_repo / "tracked.txt"
    tracked_file.write_text("original\n", encoding="utf-8")
    _git(["add", "tracked.txt"], source_repo)
    _git(["commit", "-m", "initial"], source_repo)
    commit = _git(["rev-parse", "HEAD"], source_repo)

    clone_root = tmp_path / "clones"
    clone_root.mkdir()
    original_clone_from = Repo.clone_from

    def fake_clone_from(_repo_url, to_path):
        return original_clone_from(str(source_repo), to_path)

    monkeypatch.setattr("hyperagent.utils.Repo.clone_from", fake_clone_from)

    repo_dir = Path(
        clone_repo(
            repo="astropy/astropy",
            commit=commit,
            root_dir=str(clone_root),
            token="fake-token",
            logger=logging.getLogger(__name__),
        )
    )

    (repo_dir / "tracked.txt").write_text("modified\n", encoding="utf-8")
    (repo_dir / "leftover.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")

    clone_repo(
        repo="astropy/astropy",
        commit=commit,
        root_dir=str(clone_root),
        token="fake-token",
        logger=logging.getLogger(__name__),
    )

    assert (repo_dir / "tracked.txt").read_text(encoding="utf-8") == "original\n"
    assert not (repo_dir / "leftover.patch").exists()
    assert _git(["status", "--short"], repo_dir) == ""


def test_clone_repo_reclones_invalid_cached_directory(tmp_path, monkeypatch):
    source_repo = tmp_path / "source"
    source_repo.mkdir()
    _git(["init"], source_repo)
    _git(["config", "user.name", "HyperAgent Tests"], source_repo)
    _git(["config", "user.email", "tests@example.com"], source_repo)

    tracked_file = source_repo / "tracked.txt"
    tracked_file.write_text("original\n", encoding="utf-8")
    _git(["add", "tracked.txt"], source_repo)
    _git(["commit", "-m", "initial"], source_repo)
    commit = _git(["rev-parse", "HEAD"], source_repo)

    clone_root = tmp_path / "clones"
    clone_root.mkdir()
    stale_dir = clone_root / f"repo__astropy__astropy__commit__{commit}"
    stale_dir.mkdir()
    (stale_dir / "dummy.sh").write_text("# stale container artifact\n", encoding="utf-8")

    original_clone_from = Repo.clone_from
    clone_calls = []

    def fake_clone_from(_repo_url, to_path):
        clone_calls.append(to_path)
        return original_clone_from(str(source_repo), to_path)

    monkeypatch.setattr("hyperagent.utils.Repo.clone_from", fake_clone_from)

    repo_dir = Path(
        clone_repo(
            repo="astropy/astropy",
            commit=commit,
            root_dir=str(clone_root),
            token="fake-token",
            logger=logging.getLogger(__name__),
        )
    )

    assert clone_calls == [stale_dir]
    assert (repo_dir / ".git").exists()
    assert not (repo_dir / "dummy.sh").exists()
    assert (repo_dir / "tracked.txt").read_text(encoding="utf-8") == "original\n"
    assert _git(["status", "--short"], repo_dir) == ""
