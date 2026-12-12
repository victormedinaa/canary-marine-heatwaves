"""Anomaly cube on the coarse grid, whole-year splits and forecast windows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from canary_mhw.climatology import hobday_climatology
from canary_mhw.config import DetectionConfig, YearRange

FloatArray = npt.NDArray[np.float32]
IndexArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class AnomalyCube:
    """SST anomalies against the baseline climatology on a coarse grid.

    Attributes
    ----------
    anomaly
        Shape ``(n_days, n_lat, n_lon)`` in degC, zero on land.
    clim_mean
        Shape ``(n_days, n_lat, n_lon)``: the climatological mean on each date, zero on land.
    sea
        Shape ``(n_lat, n_lon)``.
    dates
        Daily dates of axis 0.
    """

    anomaly: FloatArray
    clim_mean: FloatArray
    sea: npt.NDArray[np.bool_]
    dates: pd.DatetimeIndex


def build_anomaly_cube(
    sst: npt.NDArray[np.floating],
    sea: npt.NDArray[np.bool_],
    dates: pd.DatetimeIndex,
    detection: DetectionConfig,
) -> AnomalyCube:
    """Subtract the Hobday climatological mean fitted on the baseline years only.

    Parameters
    ----------
    sst
        Shape ``(n_days, n_lat, n_lon)`` in degC; NaN allowed on land only.
    """
    climatology = hobday_climatology(
        sst[:, sea],
        dates,
        detection,
    )
    mean_on_dates, _ = climatology.on_dates(dates)
    clim_mean = np.zeros(sst.shape, dtype=np.float32)
    clim_mean[:, sea] = mean_on_dates
    anomaly = np.zeros(sst.shape, dtype=np.float32)
    anomaly[:, sea] = sst[:, sea] - mean_on_dates
    return AnomalyCube(anomaly, clim_mean, sea, dates)


def window_starts(
    dates: pd.DatetimeIndex, years: YearRange, history: int, max_lead: int
) -> IndexArray:
    """Initialisation indices whose history and all lead days lie inside ``years``.

    Index ``t`` uses days ``t - history + 1 .. t`` as input and ``t + 1 .. t + max_lead``
    as targets.
    """
    inside = np.asarray((dates.year >= years.first) & (dates.year <= years.last))
    t = np.arange(history - 1, dates.size - max_lead)
    span = np.arange(-(history - 1), max_lead + 1)
    ok = inside[t[:, None] + span[None, :]].all(axis=1)
    return np.asarray(t[ok], dtype=np.int64)


def gather_windows(
    anomaly: FloatArray, starts: IndexArray, history: int, max_lead: int
) -> tuple[FloatArray, FloatArray]:
    """History of shape ``(n, history, lat, lon)`` and targets ``(n, max_lead, lat, lon)``."""
    past = starts[:, None] + np.arange(-(history - 1), 1)[None, :]
    future = starts[:, None] + np.arange(1, max_lead + 1)[None, :]
    return anomaly[past], anomaly[future]


@dataclass(frozen=True)
class Normalisation:
    """A single scale for anomalies, estimated on training days only."""

    scale: float

    @classmethod
    def fit(
        cls, anomaly: FloatArray, sea: npt.NDArray[np.bool_], train_days: IndexArray
    ) -> Normalisation:
        """Standard deviation of sea-cell anomalies over ``train_days``.

        Raises
        ------
        ValueError
            If the training anomalies have zero spread.
        """
        values = anomaly[train_days][:, sea]
        scale = float(values.std())
        if scale <= 0:
            raise ValueError("training anomalies have zero spread")
        return cls(scale)
