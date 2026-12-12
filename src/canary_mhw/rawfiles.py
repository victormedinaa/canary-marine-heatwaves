"""Names and reading of the raw per-year files that the downloader writes."""

from __future__ import annotations

from pathlib import Path

import xarray as xr

from canary_mhw.config import DataConfig

WATER_FLAG = 1
LAND_FLAG = 2


def raw_year_path(data: DataConfig, year: int) -> Path:
    """Zarr store holding one calendar year of SST."""
    return data.raw_dir / f"{data.dataset_id}_{year}.zarr"


def raw_mask_path(data: DataConfig) -> Path:
    """Zarr store holding the product's surface-type mask for ``mask_date``."""
    return data.raw_dir / f"{data.dataset_id}_mask.zarr"


def open_raw_sst(data: DataConfig) -> xr.DataArray:
    """Lazily open every year of the configured period as one array in kelvin.

    Raises
    ------
    FileNotFoundError
        Naming the first missing year, with the command that downloads it.
    """
    paths = [raw_year_path(data, year) for year in data.period.years()]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"raw SST not found: {missing[0]} (and {len(missing) - 1} more). "
            "Run `canary-mhw download --config <file>` or `canary-mhw synthesize` first."
        )
    datasets = [xr.open_zarr(p, chunks={}, consolidated=False) for p in paths]
    return xr.concat([d[data.sst_variable] for d in datasets], dim="time")


def open_raw_mask(data: DataConfig) -> xr.DataArray:
    """The surface-type bit mask on the SST grid, shape ``(latitude, longitude)``."""
    path = raw_mask_path(data)
    if not path.exists():
        raise FileNotFoundError(f"raw mask not found: {path}; run the download step first")
    mask = xr.open_zarr(path, consolidated=False)[data.mask_variable]
    return mask.isel(time=0, drop=True) if "time" in mask.dims else mask
