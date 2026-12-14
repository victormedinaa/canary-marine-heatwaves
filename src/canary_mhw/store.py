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
from zarr.codecs import BloscCodec

from canary_mhw.config import DataConfig
from canary_mhw.rawfiles import LAND_FLAG, WATER_FLAG, RawSource
from canary_mhw.regions import Grid

logger = logging.getLogger(__name__)

KELVIN_OFFSET = 273.15
MIN_SEA_FRACTION = 0.5
STORE_ZARR_FORMAT = 3
STORE_COMPRESSOR = BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")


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


def raw_celsius(raw: RawSource, data: DataConfig) -> tuple[xr.DataArray, xr.DataArray]:
    """SST in degC over the configured period and its sea mask, both lazy except the mask."""
    period = slice(f"{data.period.first}-01-01", f"{data.period.last}-12-31")
    sst = (raw.sst_kelvin().sel(time=period) - KELVIN_OFFSET).astype(np.float32).rename("sst")
    sst.attrs = {"units": "degC", "long_name": "analysed SST at 20 cm depth"}
    flags = raw.surface_flags().reindex_like(sst.isel(time=0, drop=True), method="nearest")
    return sst, sea_mask(flags, sst).compute()


def prepare_stores(raw: RawSource, data: DataConfig, coarsen: int) -> None:
    """Convert raw kelvin data into the native and coarse analysis stores."""
    sst, sea = raw_celsius(raw, data)
    logger.info("sea cells: %d of %d", int(sea.sum()), sea.size)
    chunks = {"time": -1, "latitude": data.spatial_chunk, "longitude": data.spatial_chunk}
    native = xr.Dataset({"sst": sst.where(sea), "sea": sea}).chunk(chunks)
    write_store(native, data.store)
    coarse = coarsen_sst(xr.open_zarr(data.store, consolidated=False)["sst"], sea, coarsen)
    write_store(coarse.chunk({"time": -1}), data.coarse_store)
    logger.info("wrote %s and %s", data.store, data.coarse_store)


def write_store(dataset: xr.Dataset, path: Path) -> None:
    """Write ``dataset`` as a zarr v3 store with one explicit Blosc codec per variable.

    Variables opened from the toolbox's zarr v2 files carry a numcodecs
    ``Blosc`` compressor and v2 chunk sizes in their encoding, coordinates
    included. zarr 3 rejects a numcodecs codec in a v3 array, so the inherited
    encoding is dropped and every variable gets the zarr 3 ``BloscCodec``.
    """
    encoding = {name: {"compressors": (STORE_COMPRESSOR,)} for name in dataset.variables}
    dataset.drop_encoding().to_zarr(
        path, mode="w", consolidated=False, zarr_format=STORE_ZARR_FORMAT, encoding=encoding
    )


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
