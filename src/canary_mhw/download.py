"""Download the configured SST subset with the Copernicus Marine toolbox.

One request per calendar year keeps every file small enough to retry. A store
already on disk is skipped when it is complete: it opens, holds the requested
variable, and its time axis has exactly one entry for every requested day. The
toolbox writes into a staging directory under ``raw_dir``; a store is moved
into place only after it passes that check, so an interrupted run never leaves
a partial store at its final path. Credentials come from
``COPERNICUSMARINE_SERVICE_USERNAME`` and ``COPERNICUSMARINE_SERVICE_PASSWORD``.
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import pandas as pd
import xarray as xr

from canary_mhw.config import DataConfig
from canary_mhw.rawfiles import raw_mask_path, raw_year_path

logger = logging.getLogger(__name__)

USERNAME_VARIABLE = "COPERNICUSMARINE_SERVICE_USERNAME"
PASSWORD_VARIABLE = "COPERNICUSMARINE_SERVICE_PASSWORD"
BYTES_PER_VALUE = 4
HASH_CHUNK_BYTES = 1 << 20
STAGING_DIRECTORY = ".partial"


class MissingCredentialsError(RuntimeError):
    """Raised when the Copernicus Marine credentials are not in the environment."""


class IncompleteDownloadError(RuntimeError):
    """Raised when the toolbox returns a store that fails the completeness check."""


@dataclass(frozen=True)
class Credentials:
    """Copernicus Marine account credentials."""

    username: str
    password: str

    @classmethod
    def from_environment(cls, environ: Mapping[str, str]) -> Credentials:
        """Read both variables; raise naming any that is missing or empty."""
        missing = [name for name in (USERNAME_VARIABLE, PASSWORD_VARIABLE) if not environ.get(name)]
        if missing:
            raise MissingCredentialsError(
                f"set {' and '.join(missing)} (see .env.example) to download from Copernicus Marine"
            )
        return cls(environ[USERNAME_VARIABLE], environ[PASSWORD_VARIABLE])

    def __repr__(self) -> str:
        return f"Credentials(username={self.username!r}, password=<hidden>)"


@dataclass(frozen=True)
class SubsetRequest:
    """Keyword arguments for ``copernicusmarine.subset`` (toolbox 2.5.2), minus credentials."""

    dataset_id: str
    dataset_version: str
    variables: list[str]
    minimum_longitude: float
    maximum_longitude: float
    minimum_latitude: float
    maximum_latitude: float
    start_datetime: str
    end_datetime: str
    output_directory: str
    output_filename: str
    file_format: str = "zarr"
    coordinates_selection_method: str = "inside"
    disable_progress_bar: bool = True


class SubsetCall(Protocol):
    """The toolbox ``subset`` function, or a test double with the same keywords."""

    def __call__(self, **kwargs: object) -> object:
        """Run one subset request."""
        ...


def year_request(data: DataConfig, year: int) -> SubsetRequest:
    """Request for one calendar year of the SST variable over the bounding box."""
    path = raw_year_path(data, year)
    return SubsetRequest(
        dataset_id=data.dataset_id,
        dataset_version=data.dataset_version,
        variables=[data.sst_variable],
        minimum_longitude=data.bbox.lon_min,
        maximum_longitude=data.bbox.lon_max,
        minimum_latitude=data.bbox.lat_min,
        maximum_latitude=data.bbox.lat_max,
        start_datetime=f"{year}-01-01T00:00:00",
        end_datetime=f"{year}-12-31T23:59:59",
        output_directory=str(path.parent),
        output_filename=path.name,
    )


def mask_request(data: DataConfig) -> SubsetRequest:
    """Request for the surface-type mask on a single day."""
    path = raw_mask_path(data)
    day = data.mask_date.isoformat()
    return SubsetRequest(
        dataset_id=data.dataset_id,
        dataset_version=data.dataset_version,
        variables=[data.mask_variable],
        minimum_longitude=data.bbox.lon_min,
        maximum_longitude=data.bbox.lon_max,
        minimum_latitude=data.bbox.lat_min,
        maximum_latitude=data.bbox.lat_max,
        start_datetime=f"{day}T00:00:00",
        end_datetime=f"{day}T23:59:59",
        output_directory=str(path.parent),
        output_filename=path.name,
    )


def estimated_bytes(data: DataConfig, grid_step_degrees: float = 0.05) -> int:
    """Uncompressed float32 size of the full SST request, an upper bound for planning."""
    n_lon = round((data.bbox.lon_max - data.bbox.lon_min) / grid_step_degrees) + 1
    n_lat = round((data.bbox.lat_max - data.bbox.lat_min) / grid_step_degrees) + 1
    first = datetime(data.period.first, 1, 1, tzinfo=UTC)
    last = datetime(data.period.last, 12, 31, tzinfo=UTC)
    n_days = (last - first).days + 1
    return n_lon * n_lat * n_days * BYTES_PER_VALUE


def request_target(request: SubsetRequest) -> Path:
    """Final path of the store a request writes."""
    return Path(request.output_directory) / request.output_filename


def requested_days(request: SubsetRequest) -> pd.DatetimeIndex:
    """Every calendar day between the request's start and end datetimes."""
    return pd.date_range(
        pd.Timestamp(request.start_datetime).normalize(),
        pd.Timestamp(request.end_datetime).normalize(),
        freq="D",
    )


def is_complete(path: Path, variable: str, days: pd.DatetimeIndex) -> bool:
    """Whether the store at ``path`` holds ``variable`` with exactly ``days`` on its time axis.

    Only metadata and coordinates are read. A missing, unreadable or truncated
    store is incomplete; the reason is logged.
    """
    if not path.exists():
        return False
    try:
        with xr.open_zarr(path, consolidated=False) as store:
            if variable not in store.data_vars:
                logger.warning("%s lacks variable %s", path, variable)
                return False
            stored = pd.DatetimeIndex(store["time"].to_numpy()).normalize()
    except (OSError, ValueError, KeyError) as error:
        logger.warning("%s is unreadable: %s", path, error)
        return False
    if not stored.equals(days):
        logger.warning("%s covers %d of %d requested days", path, stored.size, days.size)
        return False
    return True


def subset_arguments(request: SubsetRequest, credentials: Credentials) -> dict[str, object]:
    """Keyword arguments for ``subset``: the request fields plus credentials."""
    return asdict(request) | {
        "username": credentials.username,
        "password": credentials.password,
    }


def fetch_into_place(
    request: SubsetRequest, subset: SubsetCall, credentials: Credentials
) -> object:
    """Run ``request`` into a staging directory, check it, then move it to its final path.

    Raises
    ------
    IncompleteDownloadError
        If the staged store fails :func:`is_complete`; the final path is left untouched.
    """
    target = request_target(request)
    staging = target.parent / STAGING_DIRECTORY
    staged = staging / target.name
    if staged.exists():
        shutil.rmtree(staged)
    staging.mkdir(parents=True, exist_ok=True)
    arguments = subset_arguments(request, credentials) | {"output_directory": str(staging)}
    response = subset(**arguments, dry_run=False)
    if not is_complete(staged, request.variables[0], requested_days(request)):
        raise IncompleteDownloadError(f"toolbox output {staged} is incomplete; rerun download")
    if target.exists():
        logger.warning("replacing incomplete %s", target)
        shutil.rmtree(target)
    staged.rename(target)
    staging.rmdir()
    return response


def run_requests(
    requests: list[SubsetRequest],
    subset: SubsetCall,
    credentials_source: Callable[[], Credentials],
    *,
    dry_run: bool,
) -> list[object]:
    """Call ``subset`` once per request whose store is not complete on disk.

    ``credentials_source`` is called only when a request is needed, so a rerun
    over a complete download works without credentials.
    """
    responses = []
    for request in requests:
        target = request_target(request)
        if is_complete(target, request.variables[0], requested_days(request)):
            logger.info("skip complete %s", target)
            continue
        logger.info(
            "request %s %s..%s", request.variables, request.start_datetime, request.end_datetime
        )
        credentials = credentials_source()
        if dry_run:
            responses.append(subset(**subset_arguments(request, credentials), dry_run=True))
            continue
        responses.append(fetch_into_place(request, subset, credentials))
    return responses


def directory_sha256(path: Path) -> str:
    """SHA-256 over the relative paths and bytes of every file under ``path``."""
    digest = hashlib.sha256()
    for file in sorted(p for p in path.rglob("*") if p.is_file()):
        digest.update(file.relative_to(path).as_posix().encode())
        with file.open("rb") as handle:
            while chunk := handle.read(HASH_CHUNK_BYTES):
                digest.update(chunk)
    return digest.hexdigest()


def download_record(data: DataConfig, requests: list[SubsetRequest]) -> dict[str, object]:
    """Dataset identity, grid request, download date and per-file checksums."""
    files = {}
    for request in requests:
        path = request_target(request)
        if path.exists():
            files[path.name] = directory_sha256(path)
    return {
        "product_id": data.product_id,
        "product_doi": data.product_doi,
        "dataset_id": data.dataset_id,
        "dataset_version": data.dataset_version,
        "variables": [data.sst_variable, data.mask_variable],
        "bbox": data.bbox.model_dump(),
        "period": [data.period.first, data.period.last],
        "downloaded_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "sha256": files,
    }


def all_requests(data: DataConfig) -> list[SubsetRequest]:
    """The mask request followed by one request per year of the period."""
    return [mask_request(data), *(year_request(data, y) for y in data.period.years())]


def credentials_from_os() -> Credentials:
    """Credentials from the process environment."""
    return Credentials.from_environment(os.environ)
