"""Readers of the raw SST and surface-type mask that ``prepare`` converts into stores.

Two layouts exist: the per-year Zarr stores that the downloader and the
synthetic generator write, and the single NetCDF file of the committed sample.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import xarray as xr

from canary_mhw.config import DataConfig, ExperimentConfig, SampleConfig

WATER_FLAG = 1
LAND_FLAG = 2
HASH_BLOCK_BYTES = 1 << 20


class RawSource(Protocol):
    """Raw SST in kelvin and the product's surface-type bit mask."""

    def sst_kelvin(self) -> xr.DataArray:
        """SST with dims ``(time, latitude, longitude)`` in kelvin, NaN on land."""
        ...

    def surface_flags(self) -> xr.DataArray:
        """Surface-type bit mask with dims ``(latitude, longitude)``."""
        ...


class ChecksumMismatchError(ValueError):
    """A file's SHA-256 differs from the one recorded next to it."""


def raw_year_path(data: DataConfig, year: int) -> Path:
    """Zarr store holding one calendar year of SST."""
    return data.raw_dir / f"{data.dataset_id}_{year}.zarr"


def raw_mask_path(data: DataConfig) -> Path:
    """Zarr store holding the product's surface-type mask for ``mask_date``."""
    return data.raw_dir / f"{data.dataset_id}_mask.zarr"


@dataclass(frozen=True)
class YearlyZarrSource:
    """One Zarr store per year plus a mask store, as the downloader writes them."""

    data: DataConfig

    def sst_kelvin(self) -> xr.DataArray:
        """Lazily open every year of the configured period as one array in kelvin.

        Raises
        ------
        FileNotFoundError
            Naming the first missing year, with the command that downloads it.
        """
        paths = [raw_year_path(self.data, year) for year in self.data.period.years()]
        missing = [p for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"raw SST not found: {missing[0]} (and {len(missing) - 1} more). "
                "Run `canary-mhw download --config <file>` or `canary-mhw synthesize` first."
            )
        datasets = [xr.open_zarr(p, chunks={}, consolidated=False) for p in paths]
        return xr.concat([d[self.data.sst_variable] for d in datasets], dim="time")

    def surface_flags(self) -> xr.DataArray:
        """The surface-type bit mask, shape ``(latitude, longitude)``."""
        path = raw_mask_path(self.data)
        if not path.exists():
            raise FileNotFoundError(f"raw mask not found: {path}; run the download step first")
        mask = xr.open_zarr(path, consolidated=False)[self.data.mask_variable]
        return mask.isel(time=0, drop=True) if "time" in mask.dims else mask


@dataclass(frozen=True)
class SampleFileSource:
    """The committed NetCDF sample, checked against its recorded SHA-256 before use."""

    data: DataConfig
    sample: SampleConfig

    def sst_kelvin(self) -> xr.DataArray:
        """SST of the sample in kelvin.

        Raises
        ------
        FileNotFoundError
            If the sample or its checksum file is missing.
        ChecksumMismatchError
            If the file does not match its recorded SHA-256.
        """
        return self._open()[self.data.sst_variable]

    def surface_flags(self) -> xr.DataArray:
        """Surface-type flags of the sample, shape ``(latitude, longitude)``."""
        return self._open()[self.data.mask_variable]

    def _open(self) -> xr.Dataset:
        verify_checksum(self.sample.file, self.sample.checksum_file)
        return xr.open_dataset(self.sample.file, chunks={})


def sha256_of(path: Path) -> str:
    """Hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(HASH_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def verify_checksum(path: Path, checksum_file: Path) -> None:
    """Compare ``path`` with the first field of a ``sha256sum``-format file.

    Raises
    ------
    FileNotFoundError
        If either file is missing.
    ChecksumMismatchError
        If the digests differ.
    """
    for required in (path, checksum_file):
        if not required.exists():
            raise FileNotFoundError(f"sample file not found: {required}")
    expected = checksum_file.read_text(encoding="utf-8").split()[0]
    actual = sha256_of(path)
    if actual != expected:
        raise ChecksumMismatchError(f"{path} has SHA-256 {actual}, expected {expected}")


def _sample_source(config: ExperimentConfig) -> RawSource:
    if config.sample is None:
        raise ValueError(f"{config.name} has source 'sample' but no 'sample' section")
    return SampleFileSource(config.data, config.sample)


RAW_SOURCES: dict[str, Callable[[ExperimentConfig], RawSource]] = {
    "copernicus": lambda config: YearlyZarrSource(config.data),
    "synthetic": lambda config: YearlyZarrSource(config.data),
    "sample": _sample_source,
}


def build_raw_source(config: ExperimentConfig) -> RawSource:
    """The raw reader for the config's ``source``."""
    return RAW_SOURCES[config.source](config)
