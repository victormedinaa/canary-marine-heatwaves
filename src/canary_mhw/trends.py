"""Per-decade marine-heatwave statistics and Theil-Sen trends with a block bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from canary_mhw.bootstrap import moving_block_indices, percentile_interval
from canary_mhw.config import TrendConfig

YEARS_PER_DECADE = 10
MIN_TREND_YEARS = 3


@dataclass(frozen=True)
class DecadeBin:
    """Years ``first..last`` inclusive; ``partial`` when fewer than the bin length."""

    label: str
    first: int
    last: int
    partial: bool


def decade_bins(first_year: int, last_year: int, start: int, length: int) -> list[DecadeBin]:
    """Consecutive bins of ``length`` years from ``start`` that overlap the data years."""
    bins = []
    for bin_first in range(start, last_year + 1, length):
        lo, hi = max(bin_first, first_year), min(bin_first + length - 1, last_year)
        if lo > hi:
            continue
        bins.append(DecadeBin(f"{lo}-{hi}", lo, hi, partial=(hi - lo + 1) < length))
    return bins


def annual_metrics(daily: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Per calendar year: events by start year, heatwave days, mean and max intensity.

    Intensities are NaN in years without an event.
    """
    years = pd.DatetimeIndex(daily["date"]).year
    days = daily.groupby(years)["in_event"].sum()
    start_year = pd.DatetimeIndex(events["start"]).year
    grouped = events.groupby(start_year)
    frame = pd.DataFrame(index=pd.Index(sorted(set(years)), name="year"))
    frame["events"] = grouped.size().reindex(frame.index, fill_value=0)
    frame["heatwave_days"] = days.reindex(frame.index, fill_value=0)
    frame["intensity_mean"] = grouped["intensity_mean"].mean().reindex(frame.index)
    frame["intensity_max"] = grouped["intensity_max"].max().reindex(frame.index)
    return frame.reset_index()


def decade_statistics(
    annual: pd.DataFrame, events: pd.DataFrame, bins: list[DecadeBin]
) -> pd.DataFrame:
    """Event count, heatwave days, mean duration and intensities per decade bin."""
    start_year = pd.DatetimeIndex(events["start"]).year
    rows = []
    for b in bins:
        in_bin = annual[(annual["year"] >= b.first) & (annual["year"] <= b.last)]
        chosen = events[(start_year >= b.first) & (start_year <= b.last)]
        n_years = len(in_bin)
        rows.append(
            {
                "decade": b.label,
                "partial": b.partial,
                "n_years": n_years,
                "events": int(in_bin["events"].sum()),
                "events_per_year": float(in_bin["events"].sum()) / n_years,
                "heatwave_days": int(in_bin["heatwave_days"].sum()),
                "heatwave_days_per_year": float(in_bin["heatwave_days"].sum()) / n_years,
                "mean_duration_days": float(chosen["duration_days"].mean())
                if len(chosen)
                else np.nan,
                "mean_intensity_c": float(chosen["intensity_mean"].mean())
                if len(chosen)
                else np.nan,
                "max_intensity_c": float(chosen["intensity_max"].max()) if len(chosen) else np.nan,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Trend:
    """Theil-Sen slope per decade with a percentile block-bootstrap interval."""

    metric: str
    slope_per_decade: float
    ci_low: float
    ci_high: float
    n_years: int
    block_years: int
    bootstrap_samples: int


def theil_sen_trend(
    years: npt.NDArray[np.integer],
    values: npt.NDArray[np.floating],
    metric: str,
    settings: TrendConfig,
    rng: np.random.Generator,
) -> Trend:
    """Theil-Sen slope of ``values`` on ``years`` times ten, NaN years dropped.

    The interval resamples (year, value) pairs in moving blocks of
    ``settings.bootstrap_block_years`` consecutive years to keep inter-annual
    autocorrelation.

    Raises
    ------
    ValueError
        If fewer than three finite years remain.
    """
    keep = np.isfinite(values)
    x, y = np.asarray(years[keep], dtype=float), np.asarray(values[keep], dtype=float)
    if x.size < MIN_TREND_YEARS:
        raise ValueError(f"{metric}: need {MIN_TREND_YEARS} finite years, got {x.size}")
    slope = float(stats.theilslopes(y, x).slope) * YEARS_PER_DECADE
    block_years, samples = settings.bootstrap_block_years, settings.bootstrap_samples
    boot = np.empty(samples)
    for k in range(samples):
        idx = moving_block_indices(x.size, block_years, rng)
        xs, ys = x[idx], y[idx]
        boot[k] = stats.theilslopes(ys, xs).slope * YEARS_PER_DECADE if np.ptp(xs) > 0 else np.nan
    low, high = percentile_interval(boot)
    return Trend(metric, slope, low, high, int(x.size), block_years, samples)
