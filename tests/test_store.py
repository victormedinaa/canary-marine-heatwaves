from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numcodecs import Blosc

from canary_mhw.config import DataConfig
from canary_mhw.rawfiles import (
    LAND_FLAG,
    WATER_FLAG,
    YearlyZarrSource,
    raw_mask_path,
    raw_year_path,
)
from canary_mhw.store import KELVIN_OFFSET, open_store, prepare_stores

YEARS = (2001, 2002)
N_LAT = 6
N_LON = 8
LAND_COLUMN = 0
BASE_KELVIN = 290.0


def data_config(tmp_path: Path) -> DataConfig:
    return DataConfig.model_validate(
        {
            "bbox": {"lon_min": -20.0, "lon_max": -19.65, "lat_min": 28.0, "lat_max": 28.25},
            "period": {"first": YEARS[0], "last": YEARS[-1]},
            "raw_dir": tmp_path / "raw",
            "store": tmp_path / "sst.zarr",
            "coarse_store": tmp_path / "coarse.zarr",
            "spatial_chunk": 4,
        }
    )


def toolbox_v2_encoding(dataset: xr.Dataset) -> dict[str, dict[str, object]]:
    blosc = Blosc(cname="lz4", clevel=5, shuffle=Blosc.SHUFFLE)
    return {name: {"compressors": (blosc,)} for name in dataset.variables}


def write_toolbox_like(dataset: xr.Dataset, path: Path) -> None:
    dataset.to_zarr(
        path,
        mode="w",
        consolidated=False,
        zarr_format=2,
        encoding=toolbox_v2_encoding(dataset),
    )


def kelvin_field(year: int) -> xr.DataArray:
    dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    values = BASE_KELVIN + np.arange(dates.size, dtype=np.float32)[:, None, None] / 100
    field = np.broadcast_to(values, (dates.size, N_LAT, N_LON)).copy()
    field[:, :, LAND_COLUMN] = np.nan
    return xr.DataArray(
        field.astype(np.float32),
        dims=("time", "latitude", "longitude"),
        coords={
            "time": dates,
            "latitude": np.linspace(28.0, 28.25, N_LAT, dtype=np.float32),
            "longitude": np.linspace(-20.0, -19.65, N_LON, dtype=np.float32),
        },
    )


@pytest.fixture
def toolbox_raw(tmp_path: Path) -> DataConfig:
    data = data_config(tmp_path)
    data.raw_dir.mkdir(parents=True)
    for year in YEARS:
        write_toolbox_like(
            kelvin_field(year).to_dataset(name=data.sst_variable), raw_year_path(data, year)
        )
    first = kelvin_field(YEARS[0]).isel(time=[0])
    flags = np.full(first.shape, WATER_FLAG, dtype=np.int8)
    flags[..., LAND_COLUMN] = LAND_FLAG
    mask = first.copy(data=flags).to_dataset(name=data.mask_variable)
    write_toolbox_like(mask, raw_mask_path(data))
    return data


def test_prepare_reads_toolbox_v2_blosc_stores_and_round_trips(toolbox_raw: DataConfig) -> None:
    prepare_stores(YearlyZarrSource(toolbox_raw), toolbox_raw, coarsen=2)
    native = open_store(toolbox_raw.store)
    expected = xr.concat([kelvin_field(y) for y in YEARS], dim="time") - KELVIN_OFFSET
    sea = native["sea"].to_numpy()
    assert not sea[:, LAND_COLUMN].any()
    assert sea[:, LAND_COLUMN + 1 :].all()
    np.testing.assert_allclose(
        native["sst"].to_numpy()[:, sea], expected.to_numpy()[:, sea], atol=1e-4
    )
    coarse = open_store(toolbox_raw.coarse_store)
    assert coarse["sst"].shape == (expected.sizes["time"], N_LAT // 2, N_LON // 2)
