"""Per-cell marine-heatwave detection over the grid, processed in spatial blocks."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from canary_mhw.climatology import hobday_climatology
from canary_mhw.config import DetectionConfig
from canary_mhw.detection import event_starts, heatwave_days

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.floating]


@dataclass(frozen=True)
class CellBlockResult:
    """Detection summaries for the sea cells of one block.

    Attributes
    ----------
    events_per_year, days_per_year
        Shape ``(n_years, n_cells)``: events by start year and heatwave days.
    in_event
        Shape ``(n_days, n_cells)``: heatwave-day flags.
    anomaly
        Shape ``(n_days, n_cells)``: SST minus climatological mean, degC.
    """

    events_per_year: npt.NDArray[np.int64]
    days_per_year: npt.NDArray[np.int64]
    in_event: npt.NDArray[np.bool_]
    anomaly: FloatArray


def detect_cell_block(
    sst: FloatArray, dates: pd.DatetimeIndex, years: list[int], detection: DetectionConfig
) -> CellBlockResult:
    """Run the Hobday definition independently on every column of ``sst``.

    Parameters
    ----------
    sst
        Shape ``(n_days, n_cells)`` in degC, no NaN.
    years
        Calendar years for the per-year counts, in output row order.
    """
    climatology = hobday_climatology(sst, dates, detection)
    mean, threshold = climatology.on_dates(dates)
    in_event = heatwave_days(
        sst > threshold, min_duration=detection.min_duration_days, max_gap=detection.max_gap_days
    )
    starts = event_starts(in_event)
    year_of_day = np.asarray(dates.year)
    events = np.stack([starts[year_of_day == y].sum(axis=0) for y in years])
    days = np.stack([in_event[year_of_day == y].sum(axis=0) for y in years])
    return CellBlockResult(events, days, in_event, sst - mean)


def detect_cells(
    sst: xr.DataArray,
    sea: npt.NDArray[np.bool_],
    detection: DetectionConfig,
    event_year: int,
    block_size: int,
) -> xr.Dataset:
    """Per-cell event counts per year and the state of each cell during ``event_year``.

    Returns
    -------
    xarray.Dataset
        ``events`` and ``heatwave_days`` with dims ``(year, latitude, longitude)``;
        ``event_year_in_event`` (bool) and ``event_year_anomaly`` (degC) with dims
        ``(time, latitude, longitude)`` restricted to ``event_year``. Land is NaN
        or False.
    """
    dates = pd.DatetimeIndex(sst["time"].to_numpy()).normalize()
    years = sorted(set(dates.year))
    in_year = np.asarray(dates.year == event_year)
    n_lat, n_lon = sea.shape
    events = np.full((len(years), n_lat, n_lon), np.nan, dtype=np.float32)
    days = np.full_like(events, np.nan)
    year_flags = np.zeros((int(in_year.sum()), n_lat, n_lon), dtype=bool)
    year_anomaly = np.full(year_flags.shape, np.nan, dtype=np.float32)
    for i0 in range(0, n_lat, block_size):
        for j0 in range(0, n_lon, block_size):
            block = (slice(i0, i0 + block_size), slice(j0, j0 + block_size))
            block_sea = sea[block]
            if not block_sea.any():
                continue
            values = sst.isel(latitude=block[0], longitude=block[1]).to_numpy()
            result = detect_cell_block(values[:, block_sea], dates, years, detection)
            rows, cols = np.nonzero(block_sea)
            rows, cols = rows + i0, cols + j0
            events[:, rows, cols] = result.events_per_year
            days[:, rows, cols] = result.days_per_year
            year_flags[:, rows, cols] = result.in_event[in_year]
            year_anomaly[:, rows, cols] = result.anomaly[in_year]
        logger.info("cell detection: rows %d-%d of %d done", i0, min(i0 + block_size, n_lat), n_lat)
    coords_2d = {"latitude": sst["latitude"], "longitude": sst["longitude"]}
    return xr.Dataset(
        {
            "events": (("year", "latitude", "longitude"), events),
            "heatwave_days": (("year", "latitude", "longitude"), days),
            "event_year_in_event": (("time", "latitude", "longitude"), year_flags),
            "event_year_anomaly": (("time", "latitude", "longitude"), year_anomaly),
        },
        coords={"year": years, "time": dates[in_year], **coords_2d},
    )


def daily_extent(in_event: xr.DataArray, masks: dict[str, npt.NDArray[np.bool_]]) -> pd.DataFrame:
    """Fraction of each region's sea cells in a heatwave, per day."""
    frame: dict[str, object] = {"date": pd.DatetimeIndex(in_event["time"].to_numpy())}
    flags = in_event.to_numpy()
    for name, mask in masks.items():
        frame[name] = flags[:, mask].mean(axis=1)
    return pd.DataFrame(frame)
