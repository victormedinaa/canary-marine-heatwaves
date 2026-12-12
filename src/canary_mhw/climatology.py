"""Seasonal climatology and percentile threshold of Hobday et al. (2016).

For every calendar day the climatological mean and the percentile threshold
pool all baseline-year values inside a window of ``2 * half_width + 1`` days
centred on that day (11 days in the paper), then both curves are smoothed with
a circular moving average (31 days, the odd width used by the reference
implementation for the paper's "30-day moving window").

Leap days follow the convention of the reference implementation: calendar days
are numbered on a 366-day year, 29 February is day 60, and its climatology and
threshold are the mean of 28 February and 1 March before smoothing. 29 February
values still enter the windows of neighbouring days.

One deliberate difference: windows are clipped to the baseline years, so the
first and last five days of the baseline never borrow values from outside it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from canary_mhw.config import DetectionConfig

DAYS_IN_CLIMATOLOGICAL_YEAR = 366
FEBRUARY = 2
FEB_28 = 59
FEB_29 = 60

FloatArray = npt.NDArray[np.floating]


@dataclass(frozen=True)
class Climatology:
    """Climatological mean and threshold per calendar day.

    Attributes
    ----------
    mean, threshold
        Shape ``(366, n_cells)`` in the units of the input; row ``d - 1`` holds
        calendar day ``d`` of a leap year.
    """

    mean: FloatArray
    threshold: FloatArray

    def on_dates(self, dates: pd.DatetimeIndex) -> tuple[FloatArray, FloatArray]:
        """Mean and threshold expanded to ``dates``, each of shape ``(len(dates), n_cells)``."""
        rows = day_of_leap_year(dates) - 1
        return self.mean[rows], self.threshold[rows]


def day_of_leap_year(dates: pd.DatetimeIndex) -> npt.NDArray[np.int64]:
    """Day number 1..366 on a leap-year calendar, so 1 March is always day 61."""
    shift = (~dates.is_leap_year) & (dates.month > FEBRUARY)
    return np.asarray(dates.day_of_year, dtype=np.int64) + np.asarray(shift, dtype=np.int64)


def circular_moving_average(values: FloatArray, width: int) -> FloatArray:
    """Centred moving average along axis 0, wrapping around the year.

    Parameters
    ----------
    values
        Shape ``(n_days, ...)``.
    width
        Odd window length in days.
    """
    if width % 2 == 0:
        raise ValueError(f"width must be odd, got {width}")
    half = width // 2
    padded = np.concatenate([values[-half:], values, values[:half]], axis=0) if half else values
    cumulative = np.cumsum(padded, axis=0, dtype=np.float64)
    cumulative = np.concatenate([np.zeros_like(cumulative[:1]), cumulative], axis=0)
    return np.asarray((cumulative[width:] - cumulative[:-width]) / width, dtype=values.dtype)


def hobday_climatology(
    temperature: FloatArray, dates: pd.DatetimeIndex, detection: DetectionConfig
) -> Climatology:
    """Climatology and threshold from the baseline years only.

    Parameters
    ----------
    temperature
        Daily values, shape ``(n_days, n_cells)``, no NaN in the baseline.
    dates
        Consecutive daily dates matching axis 0.
    detection
        Baseline years, window half-width, smoothing width and percentile.

    Raises
    ------
    ValueError
        If the baseline is not fully covered or contains NaN.
    """
    baseline = detection.baseline
    in_baseline = (dates.year >= baseline.first) & (dates.year <= baseline.last)
    baseline_index = np.flatnonzero(in_baseline)
    if baseline_index.size == 0:
        raise ValueError(f"no dates fall in the baseline {baseline.first}-{baseline.last}")
    first, last = int(baseline_index[0]), int(baseline_index[-1])
    if np.isnan(temperature[first : last + 1]).any():
        raise ValueError("baseline temperature contains NaN; mask those cells first")
    day_numbers = day_of_leap_year(dates)
    half_width = detection.window_half_width_days
    offsets = np.arange(-half_width, half_width + 1)
    n_cells = temperature.shape[1]
    mean = np.empty((DAYS_IN_CLIMATOLOGICAL_YEAR, n_cells), dtype=np.float64)
    threshold = np.empty_like(mean)
    for day in range(1, DAYS_IN_CLIMATOLOGICAL_YEAR + 1):
        if day == FEB_29:
            continue
        centres = baseline_index[day_numbers[baseline_index] == day]
        window = (centres[:, None] + offsets[None, :]).ravel()
        window = window[(window >= first) & (window <= last)]
        pooled = temperature[window]
        mean[day - 1] = pooled.mean(axis=0)
        threshold[day - 1] = np.percentile(pooled, detection.percentile, axis=0)
    for curve in (mean, threshold):
        curve[FEB_29 - 1] = 0.5 * (curve[FEB_28 - 1] + curve[FEB_29])
    return Climatology(
        mean=circular_moving_average(mean, detection.smoothing_width_days),
        threshold=circular_moving_average(threshold, detection.smoothing_width_days),
    )
