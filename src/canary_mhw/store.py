"""Analysis-ready Zarr stores: native grid for detection, coarse grid for forecasts.

Both stores hold ``sst`` in degC with dims ``(time, latitude, longitude)`` and a
static boolean ``sea`` mask. A cell is sea when the product mask flags it as
water and not land, and its SST is never missing over the period.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from canary_mhw.config import DataConfig
from canary_mhw.rawfiles import LAND_FLAG, WATER_FLAG, open_raw_mask, open_raw_sst
from canary_mhw.regions import Grid

logger = logging.getLogger(__name__)

KELVIN_OFFSET = 273.15
MIN_SEA_FRACTION = 0.5


def sea_mask(flags: xr.DataArray, sst: xr.DataArray) -> xr.DataArray:
    """True where the product flags water, not land, and SST is never missing."""
    bits = flags.fillna(LAND_FLAG).astype(np.int16)
    water = ((bits & WATER_FLAG) > 0) & ((bits & LAND_FLAG) == 0)
    complete = sst.notnull().all("time")
    return (water & complete).rename("sea")


def coarsen_sst(sst: xr.DataArray, sea: xr.DataArray, factor: int) -> xr.Dataset:
    """Block-average sea cells by ``factor`` in both directions.

    A coarse cell is sea when at least half of its native cells are sea; its
    SST is the mean over those sea cells. Trailing rows and columns that do not
    fill a block are dropped.
    """
    window = {"latitude": factor, "longitude": factor}
    masked = sst.where(sea)
    coarse_sst = masked.coarsen(window, boundary="trim").mean()
    coarse_sea = sea.astype(np.float32).coarsen(window, boundary="trim").mean() >= MIN_SEA_FRACTION
    return xr.Dataset({"sst": coarse_sst.where(coarse_sea), "sea": coarse_sea})


def prepare_stores(data: DataConfig, coarsen: int) -> None:
    """Convert raw kelvin files into the native and coarse analysis stores."""
    kelvin = open_raw_sst(data)
    period = slice(f"{data.period.first}-01-01", f"{data.period.last}-12-31")
    sst = (kelvin.sel(time=period) - KELVIN_OFFSET).astype(np.float32).rename("sst")
    sst.attrs = {"units": "degC", "long_name": "analysed SST at 20 cm depth"}
    flags = open_raw_mask(data).reindex_like(sst.isel(time=0, drop=True), method="nearest")
    sea = sea_mask(flags, sst).compute()
    logger.info("sea cells: %d of %d", int(sea.sum()), sea.size)
    chunks = {"time": -1, "latitude": data.spatial_chunk, "longitude": data.spatial_chunk}
    native = xr.Dataset({"sst": sst.where(sea), "sea": sea}).chunk(chunks)
    native.to_zarr(data.store, mode="w", consolidated=False)
    coarse = coarsen_sst(xr.open_zarr(data.store, consolidated=False)["sst"], sea, coarsen)
    coarse.chunk({"time": -1}).to_zarr(data.coarse_store, mode="w", consolidated=False)
    logger.info("wrote %s and %s", data.store, data.coarse_store)


def open_store(path: Path) -> xr.Dataset:
    """Open an analysis store written by :func:`prepare_stores`.

    Raises
    ------
    FileNotFoundError
        If the store does not exist yet.
    """
    if not path.exists():
        raise FileNotFoundError(f"store not found: {path}; run `canary-mhw prepare` first")
    return xr.open_zarr(path, consolidated=False)


def grid_of(store: xr.Dataset) -> Grid:
    """Coordinates and sea mask of a store."""
    return Grid(
        lat=store["latitude"].to_numpy().astype(np.float64),
        lon=store["longitude"].to_numpy().astype(np.float64),
        sea=store["sea"].to_numpy().astype(bool),
    )


def dates_of(store: xr.Dataset) -> pd.DatetimeIndex:
    """Daily dates of a store; raises if any day is missing."""
    dates = pd.DatetimeIndex(store["time"].to_numpy()).normalize()
    expected = pd.date_range(dates[0], dates[-1], freq="D")
    if dates.size != expected.size:
        raise ValueError(f"store has {dates.size} days but the span needs {expected.size}")
    return dates
