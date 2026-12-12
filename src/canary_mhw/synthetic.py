"""Synthetic SST with the schema of the Copernicus Marine L4 product.

The field has a meridional gradient, a cold coastal upwelling strip next to a
continent on the east side, four island cells, a seasonal cycle, a linear
trend, red-noise anomalies at large and local scales, and one injected warm
event in ``injected_event_year``. It exists so that every stage of the pipeline
can run and be tested without credentials; it says nothing about the real ocean.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from canary_mhw.config import DataConfig, SyntheticConfig
from canary_mhw.rawfiles import LAND_FLAG, WATER_FLAG, raw_mask_path, raw_year_path

logger = logging.getLogger(__name__)

KELVIN_OFFSET = 273.15
MEAN_SST_C = 20.5
MERIDIONAL_GRADIENT_C_PER_DEGREE = -0.45
REFERENCE_LATITUDE = 27.0
UPWELLING_COOLING_C = 2.5
UPWELLING_SCALE_DEGREES = 1.0
SEASONAL_AMPLITUDE_C = 2.0
WARMEST_DAY_OF_YEAR = 255
DAYS_PER_YEAR = 365.25
LARGE_SCALE_PERSISTENCE = 0.95
LARGE_SCALE_STD_C = 0.5
LOCAL_PERSISTENCE = 0.8
LOCAL_STD_C = 0.2
EVENT_PEAK_DAY_OF_YEAR = 196
EVENT_WIDTH_DAYS = 20.0
EVENT_CENTRE = (-15.5, 28.5)
EVENT_RADIUS_DEGREES = 4.0
COAST_ANCHOR = (-17.0, 20.5)
COAST_SLOPE_LON_PER_LAT = 7.5 / 13.5
ISLAND_CENTRES = ((-15.6, 28.0), (-16.6, 28.3), (-14.0, 28.4), (-13.6, 29.0))

FloatGrid = npt.NDArray[np.float64]


def cell_centres(low: float, high: float, n: int) -> npt.NDArray[np.float64]:
    """``n`` equally spaced cell centres covering ``[low, high]``."""
    step = (high - low) / n
    return np.asarray(low + step * (np.arange(n) + 0.5), dtype=np.float64)


def synthetic_land(lat: FloatGrid, lon: FloatGrid) -> npt.NDArray[np.bool_]:
    """Continent east of a sloping coastline plus the cells nearest four islands."""
    coast_lon = COAST_ANCHOR[0] + (lat - COAST_ANCHOR[1]) * COAST_SLOPE_LON_PER_LAT
    land = lon[None, :] > coast_lon[:, None]
    for island_lon, island_lat in ISLAND_CENTRES:
        land[np.abs(lat - island_lat).argmin(), np.abs(lon - island_lon).argmin()] = True
    return np.asarray(land)


def _red_noise(
    rng: np.random.Generator, n_days: int, shape: tuple[int, ...], phi: float, std: float
) -> npt.NDArray[np.float64]:
    innovation_std = std * np.sqrt(1.0 - phi**2)
    noise = rng.normal(0.0, innovation_std, size=(n_days, *shape))
    noise[0] *= std / innovation_std
    for t in range(1, n_days):
        noise[t] += phi * noise[t - 1]
    return noise


def synthetic_sst_celsius(
    data: DataConfig, synth: SyntheticConfig, rng: np.random.Generator
) -> xr.DataArray:
    """Daily SST in degC with NaN on land, dims ``(time, latitude, longitude)``."""
    lat = cell_centres(data.bbox.lat_min, data.bbox.lat_max, synth.n_lat)
    lon = cell_centres(data.bbox.lon_min, data.bbox.lon_max, synth.n_lon)
    dates = pd.date_range(f"{data.period.first}-01-01", f"{data.period.last}-12-31", freq="D")
    land = synthetic_land(lat, lon)
    coast_lon = COAST_ANCHOR[0] + (lat - COAST_ANCHOR[1]) * COAST_SLOPE_LON_PER_LAT
    distance = np.clip(coast_lon[:, None] - lon[None, :], 0.0, None)
    mean_field = (
        MEAN_SST_C
        + MERIDIONAL_GRADIENT_C_PER_DEGREE * (lat[:, None] - REFERENCE_LATITUDE)
        - UPWELLING_COOLING_C * np.exp(-distance / UPWELLING_SCALE_DEGREES)
    )
    day = np.asarray(dates.day_of_year, dtype=np.float64)
    seasonal = SEASONAL_AMPLITUDE_C * np.cos(
        2 * np.pi * (day - WARMEST_DAY_OF_YEAR) / DAYS_PER_YEAR
    )
    years_elapsed = np.arange(dates.size) / DAYS_PER_YEAR
    trend = synth.trend_c_per_decade * years_elapsed / 10.0
    large = _red_noise(rng, dates.size, (1, 1), LARGE_SCALE_PERSISTENCE, LARGE_SCALE_STD_C)
    local = _red_noise(rng, dates.size, land.shape, LOCAL_PERSISTENCE, LOCAL_STD_C)
    footprint = np.exp(
        -((lon[None, :] - EVENT_CENTRE[0]) ** 2 + (lat[:, None] - EVENT_CENTRE[1]) ** 2)
        / (2 * EVENT_RADIUS_DEGREES**2)
    )
    event_day = np.where(dates.year == synth.injected_event_year, day, np.inf)
    pulse = np.exp(-0.5 * ((event_day - EVENT_PEAK_DAY_OF_YEAR) / EVENT_WIDTH_DAYS) ** 2)
    sst = (
        mean_field[None]
        + (seasonal + trend)[:, None, None]
        + large
        + local
        + synth.injected_event_peak_c * pulse[:, None, None] * footprint[None]
    )
    sst[:, land] = np.nan
    return xr.DataArray(
        sst.astype(np.float32),
        dims=("time", "latitude", "longitude"),
        coords={"time": dates, "latitude": lat, "longitude": lon},
    )


def write_synthetic_raw(data: DataConfig, synth: SyntheticConfig) -> None:
    """Write per-year SST stores in kelvin and a one-day mask store, like the downloader."""
    rng = np.random.default_rng(synth.seed)
    sst = synthetic_sst_celsius(data, synth, rng)
    data.raw_dir.mkdir(parents=True, exist_ok=True)
    for year in data.period.years():
        kelvin = (sst.sel(time=str(year)) + KELVIN_OFFSET).astype(np.float32)
        kelvin.attrs = {"units": "kelvin", "standard_name": "sea_water_temperature"}
        kelvin.to_dataset(name=data.sst_variable).to_zarr(
            raw_year_path(data, year), mode="w", consolidated=False
        )
    land = sst.isel(time=0).isnull().to_numpy()
    flags = np.where(land, LAND_FLAG, WATER_FLAG).astype(np.int8)
    mask = xr.DataArray(
        flags[None],
        dims=("time", "latitude", "longitude"),
        coords={
            "time": [pd.Timestamp(data.mask_date)],
            "latitude": sst.latitude,
            "longitude": sst.longitude,
        },
    )
    mask.to_dataset(name=data.mask_variable).to_zarr(
        raw_mask_path(data), mode="w", consolidated=False
    )
    logger.info(
        "wrote synthetic raw data for %d years to %s", len(data.period.years()), data.raw_dir
    )
