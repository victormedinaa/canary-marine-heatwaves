"""Attribution headers and run manifests written next to every output."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import pandas as pd

from canary_mhw.config import ExperimentConfig

DATASET_PAPER = (
    "Embury, O. et al. (2024). Satellite-based time-series of sea-surface temperature "
    "since 1980 for climate applications. Scientific Data 11, 326. "
    "https://doi.org/10.1038/s41597-024-03147-w"
)
UNTRACKED_PREFIX = "?? "
TRACKED_PACKAGES = ("canary-mhw", "copernicusmarine", "numpy", "pandas", "scipy", "torch", "xarray")


def attribution_lines(config: ExperimentConfig) -> list[str]:
    """Acknowledgement text required by the data licences, one line per item."""
    if config.synthetic is not None and config.source == "synthetic":
        return [
            f"Synthetic data from canary_mhw.synthetic (seed {config.synthetic.seed}).",
            "These values are not observations.",
        ]
    data = config.data
    lines = [
        "Generated using E.U. Copernicus Marine Service Information; "
        f"https://doi.org/{data.product_doi}",
        f"Product: {data.product_title} ({data.product_id}), dataset {data.dataset_id}, "
        f"version {data.dataset_version}.",
        f"ESA SST CCI analysis v3.0, CC BY 4.0. Dataset paper: {DATASET_PAPER}",
    ]
    if config.sample is not None and config.source == "sample":
        lines.append(
            f"Input: the committed sample {config.sample.file.name}, block means of "
            f"{config.sample.coarsen} x {config.sample.coarsen} native cells; "
            "not the native-resolution record."
        )
    return lines


def write_csv(frame: pd.DataFrame, path: Path, config: ExperimentConfig) -> None:
    """Write ``frame`` with the attribution as leading ``#`` comment lines.

    Read it back with ``pandas.read_csv(path, comment="#")``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in attribution_lines(config):
            handle.write(f"# {line}\n")
        frame.to_csv(handle, index=False, float_format="%.4f", lineterminator="\n")


class GitStateError(RuntimeError):
    """Git is missing or the working directory is not inside a git checkout."""


@dataclass(frozen=True)
class WorktreeStatus:
    """Cleanliness of a working tree, split by tracked and untracked entries.

    Attributes
    ----------
    tracked_files_clean
        No tracked file is modified, staged, deleted, renamed or in conflict.
    untracked_paths
        Untracked entries as git reports them; an untracked directory is one entry.
    """

    tracked_files_clean: bool
    untracked_paths: tuple[str, ...]


@dataclass(frozen=True)
class GitState:
    """Commit and working-tree status recorded in every run manifest."""

    commit: str
    worktree: WorktreeStatus

    def as_record(self) -> dict[str, object]:
        """Flat manifest fields: commit, tracked cleanliness and untracked entries."""
        return {
            "git_commit": self.commit,
            "tracked_files_clean": self.worktree.tracked_files_clean,
            "untracked_present": bool(self.worktree.untracked_paths),
            "untracked_paths": list(self.worktree.untracked_paths),
        }


def parse_porcelain(porcelain: str) -> WorktreeStatus:
    """Split ``git status --porcelain=v1`` output into tracked and untracked entries.

    A line starting with ``??`` is untracked; any other non-empty line is a change to
    a tracked file in the index or the working tree.
    """
    lines = [line for line in porcelain.splitlines() if line.strip()]
    untracked = tuple(
        line.removeprefix(UNTRACKED_PREFIX) for line in lines if line.startswith(UNTRACKED_PREFIX)
    )
    return WorktreeStatus(
        tracked_files_clean=len(untracked) == len(lines), untracked_paths=untracked
    )


def _git(repo: Path, *arguments: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *arguments], cwd=repo, capture_output=True, text=True, check=True
        )
    except FileNotFoundError as error:
        raise GitStateError("git is not installed; manifests need it for provenance") from error
    except subprocess.CalledProcessError as error:
        raise GitStateError(
            f"`git {' '.join(arguments)}` failed in {repo}: {error.stderr.strip()}; "
            "run canary-mhw from inside a git checkout of the repository"
        ) from error
    return completed.stdout


def git_state(repo: Path) -> GitState:
    """Commit SHA and working-tree status of the checkout containing ``repo``.

    Raises
    ------
    GitStateError
        If git is not installed or ``repo`` is not inside a git checkout.
    """
    commit = _git(repo, "rev-parse", "HEAD").strip()
    status = _git(repo, "status", "--porcelain=v1", "--untracked-files=normal")
    return GitState(commit=commit, worktree=parse_porcelain(status))


def package_versions() -> dict[str, str]:
    """Installed versions of the packages that affect results."""
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def write_manifest(config: ExperimentConfig, stage: str, extra: dict[str, object]) -> Path:
    """Record config, code revision, versions and stage details as JSON in the output dir."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    path = config.output_dir / f"manifest_{stage}.json"
    record = {
        "stage": stage,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **git_state(Path.cwd()).as_record(),
        "packages": package_versions(),
        "config": json.loads(config.model_dump_json()),
        **extra,
    }
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path
