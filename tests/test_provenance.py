from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from canary_mhw.config import ExperimentConfig
from canary_mhw.provenance import (
    GitStateError,
    WorktreeStatus,
    git_state,
    parse_porcelain,
    write_manifest,
)

requires_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.mark.parametrize(
    ("porcelain", "expected"),
    [
        ("", WorktreeStatus(tracked_files_clean=True, untracked_paths=())),
        (
            "?? results/\n?? docs/figures/\n",
            WorktreeStatus(tracked_files_clean=True, untracked_paths=("results/", "docs/figures/")),
        ),
        (" M src/canary_mhw/cli.py\n", WorktreeStatus(False, ())),
        ("M  README.md\n", WorktreeStatus(False, ())),
        ("R  old.py -> new.py\n?? notes.txt\n", WorktreeStatus(False, ("notes.txt",))),
        (" D configs/smoke.yaml\nUU src/a.py\n", WorktreeStatus(False, ())),
    ],
    ids=["clean", "untracked-only", "modified", "staged", "renamed-and-untracked", "deleted"],
)
def test_parse_porcelain_separates_tracked_changes_from_untracked(
    porcelain: str, expected: WorktreeStatus
) -> None:
    assert parse_porcelain(porcelain) == expected


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@requires_git
def test_git_state_tracks_a_real_repository_through_each_state(tmp_path: Path) -> None:
    _git(tmp_path, "init", "--quiet")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    _git(tmp_path, "add", "code.py")
    _git(tmp_path, "commit", "--quiet", "-m", "initial")
    sha = _git(tmp_path, "rev-parse", "HEAD")

    assert git_state(tmp_path).as_record() == {
        "git_commit": sha,
        "tracked_files_clean": True,
        "untracked_present": False,
        "untracked_paths": [],
    }

    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "table.csv").write_text("a\n", encoding="utf-8")
    untracked = git_state(tmp_path).worktree
    assert untracked == WorktreeStatus(tracked_files_clean=True, untracked_paths=("results/",))

    (tmp_path / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert not git_state(tmp_path).worktree.tracked_files_clean


@requires_git
def test_git_state_fails_loudly_outside_a_checkout() -> None:
    with pytest.raises(GitStateError, match="git checkout"):
        git_state(Path("/"))


def test_git_state_fails_loudly_without_git(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(GitStateError, match="not installed"):
        git_state(tmp_path)


def test_write_manifest_records_the_split_git_fields(
    smoke_config: ExperimentConfig, tmp_path: Path
) -> None:
    config = smoke_config.model_copy(update={"output_dir": tmp_path})
    record = json.loads(write_manifest(config, "unit", {}).read_text(encoding="utf-8"))
    assert {"git_commit", "tracked_files_clean", "untracked_present", "untracked_paths"} <= set(
        record
    )
    assert "git_revision" not in record
