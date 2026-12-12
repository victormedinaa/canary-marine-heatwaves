"""Region-averaged SST series and their marine-heatwave catalogues."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from canary_mhw.climatology import hobday_climatology
from canary_mhw.config import DetectionConfig
from canary_mhw.detection import MarineHeatwave, describe_events, event_spans, heatwave_days
from canary_mhw.regions import Grid, area_weights


@dataclass(frozen=True)
class RegionRecord:
    """Daily series and events of one region.

    ``daily`` has columns ``date, sst, clim_mean, threshold, in_event`` in degC;
    ``events`` has one row per event with the fields of ``MarineHeatwave``.
    """

    name: str
    daily: pd.DataFrame
    events: pd.DataFrame


def regional_mean_series(
    sst: xr.DataArray, grid: Grid, masks: dict[str, npt.NDArray[np.bool_]]
) -> pd.DataFrame:
    """Cosine-latitude weighted mean SST per region and day, one column per region."""
    weights = area_weights(grid)
    lazy = {}
    for name, mask in masks.items():
        w = xr.DataArray(np.where(mask, weights, 0.0), dims=("latitude", "longitude"))
        lazy[name] = (sst.fillna(0.0) * w).sum(("latitude", "longitude")) / float(w.sum())
    computed = xr.Dataset(lazy).compute()
    dates = pd.DatetimeIndex(sst["time"].to_numpy()).normalize()
    return pd.DataFrame({name: computed[name].to_numpy() for name in masks}, index=dates)


def detect_series(name: str, series: pd.Series, detection: DetectionConfig) -> RegionRecord:
    """Hobday climatology, threshold and events for one daily series."""
    dates = pd.DatetimeIndex(series.index)
    values = series.to_numpy(dtype=np.float64)[:, None]
    climatology = hobday_climatology(
        values,
        dates,
        detection,
    )
    mean, threshold = climatology.on_dates(dates)
    in_event = heatwave_days(
        values > threshold,
        min_duration=detection.min_duration_days,
        max_gap=detection.max_gap_days,
    )[:, 0]
    events = describe_events(
        values[:, 0], mean[:, 0], threshold[:, 0], dates, event_spans(in_event)
    )
    daily = pd.DataFrame(
        {
            "date": dates,
            "sst": values[:, 0],
            "clim_mean": mean[:, 0],
            "threshold": threshold[:, 0],
            "in_event": in_event,
        }
    )
    columns = [f.name for f in dataclasses.fields(MarineHeatwave)]
    frame = pd.DataFrame([dataclasses.asdict(e) for e in events], columns=columns)
    return RegionRecord(name=name, daily=daily, events=frame)
