"""Attribution headers and run manifests written next to every output."""

from __future__ import annotations

import json
import subprocess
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
TRACKED_PACKAGES = ("canary-mhw", "copernicusmarine", "numpy", "pandas", "scipy", "torch", "xarray")


def attribution_lines(config: ExperimentConfig) -> list[str]:
    """Acknowledgement text required by the data licences, one line per item."""
    if config.synthetic is not None and config.source == "synthetic":
        return [
            f"Synthetic data from canary_mhw.synthetic (seed {config.synthetic.seed}).",
            "These values are not observations.",
        ]
    data = config.data
    return [
        "Generated using E.U. Copernicus Marine Service Information; "
        f"https://doi.org/{data.product_doi}",
        f"Product: {data.product_title} ({data.product_id}), dataset {data.dataset_id}, "
        f"version {data.dataset_version}.",
        f"ESA SST CCI analysis v3.0, CC BY 4.0. Dataset paper: {DATASET_PAPER}",
    ]


def write_csv(frame: pd.DataFrame, path: Path, config: ExperimentConfig) -> None:
    """Write ``frame`` with the attribution as leading ``#`` comment lines.

    Read it back with ``pandas.read_csv(path, comment="#")``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for line in attribution_lines(config):
            handle.write(f"# {line}\n")
        frame.to_csv(handle, index=False, float_format="%.4f", lineterminator="\n")


def git_revision(repo: Path) -> str:
    """Current commit SHA, with ``-dirty`` when the tree has uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if status else sha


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
        "git_revision": git_revision(Path.cwd()),
        "packages": package_versions(),
        "config": json.loads(config.model_dump_json()),
        **extra,
    }
    path.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return path
