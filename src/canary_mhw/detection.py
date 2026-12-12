"""Event detection and per-event metrics after Hobday et al. (2016).

A day belongs to a marine heatwave when it lies in a run of at least
``min_duration`` consecutive days above the threshold, or in a gap of at most
``max_gap`` days between two such runs. Runs shorter than ``min_duration`` are
never joined, so ``[5 hot, 1 cool, 2 hot]`` is a five-day event, as in the
paper's worked example.

The masks are vectorised over cells: every array has time on axis 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

BoolArray = npt.NDArray[np.bool_]
FloatArray = npt.NDArray[np.floating]
CATEGORY_NAMES = ("moderate", "strong", "severe", "extreme")
HALF_DAY = 0.5


def run_lengths(flags: BoolArray) -> npt.NDArray[np.int64]:
    """Length of the run of equal values each element belongs to, along axis 0."""
    n = flags.shape[0]
    index = np.arange(n).reshape((n,) + (1,) * (flags.ndim - 1))
    change = np.ones(flags.shape, dtype=bool)
    change[1:] = flags[1:] != flags[:-1]
    run_start = np.maximum.accumulate(np.where(change, index, 0), axis=0)
    change_back = np.ones(flags.shape, dtype=bool)
    change_back[:-1] = flags[:-1] != flags[1:]
    reversed_end = np.maximum.accumulate(np.where(change_back, n - 1 - index, 0)[::-1], axis=0)
    run_end = (n - 1 - reversed_end)[::-1]
    return np.asarray(run_end - run_start + 1, dtype=np.int64)


def _bounded_on_both_sides(flags: BoolArray) -> BoolArray:
    n = flags.shape[0]
    index = np.arange(n).reshape((n,) + (1,) * (flags.ndim - 1))
    seen_before = np.maximum.accumulate(np.where(flags, index, -1), axis=0) >= 0
    seen_after = np.maximum.accumulate(np.where(flags, n - 1 - index, -1)[::-1], axis=0)[::-1] >= 0
    return np.asarray(seen_before & seen_after)


def heatwave_days(exceedance: BoolArray, *, min_duration: int, max_gap: int) -> BoolArray:
    """Days inside a marine heatwave, same shape as ``exceedance``.

    Parameters
    ----------
    exceedance
        True where the temperature is strictly above the threshold.
    """
    long_runs = exceedance & (run_lengths(exceedance) >= min_duration)
    gaps = ~long_runs
    short_gap = gaps & (run_lengths(gaps) <= max_gap) & _bounded_on_both_sides(long_runs)
    return np.asarray(long_runs | short_gap)


def event_starts(in_event: BoolArray) -> BoolArray:
    """True on the first day of each event."""
    starts = in_event.copy()
    starts[1:] &= ~in_event[:-1]
    return starts


def event_spans(in_event: npt.NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Inclusive ``(start, end)`` indices of the events in a 1-D mask."""
    if in_event.ndim != 1:
        raise ValueError(f"expected a 1-D mask, got shape {in_event.shape}")
    padded = np.concatenate([[False], in_event, [False]]).astype(np.int8)
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1) - 1
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


@dataclass(frozen=True)
class MarineHeatwave:
    """Metrics of one event, intensities in degC relative to the climatological mean.

    ``rate_onset`` and ``rate_decline`` follow the reference implementation: the
    event starts half a day before its first day and ends half a day after its
    last, with the anomaly there taken as the mean of the anomalies either side.
    ``category`` follows Hobday et al. (2018): the peak of
    ``(sst - threshold) / (threshold - mean)`` floored, plus one, capped at 4.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    peak: pd.Timestamp
    duration_days: int
    intensity_max: float
    intensity_mean: float
    intensity_cumulative: float
    rate_onset: float
    rate_decline: float
    category: str


def _onset_rate(anomaly: FloatArray, start: int, peak: int) -> float:
    if start == 0:
        return float((anomaly[peak] - anomaly[0]) / max(peak - start, 1))
    edge = HALF_DAY * (anomaly[start] + anomaly[start - 1])
    return float((anomaly[peak] - edge) / (peak - start + HALF_DAY))


def _decline_rate(anomaly: FloatArray, end: int, peak: int) -> float:
    if end == anomaly.size - 1:
        return float((anomaly[peak] - anomaly[end]) / max(end - peak, 1))
    edge = HALF_DAY * (anomaly[end] + anomaly[end + 1])
    return float((anomaly[peak] - edge) / (end - peak + HALF_DAY))


def _category(sst: FloatArray, mean: FloatArray, threshold: FloatArray) -> str:
    normalised = (sst - threshold) / (threshold - mean)
    level = int(np.floor(1.0 + normalised.max()))
    return CATEGORY_NAMES[min(max(level, 1), len(CATEGORY_NAMES)) - 1]


def describe_events(
    sst: FloatArray,
    mean: FloatArray,
    threshold: FloatArray,
    dates: pd.DatetimeIndex,
    spans: list[tuple[int, int]],
) -> list[MarineHeatwave]:
    """Per-event metrics for a single series.

    Parameters
    ----------
    sst, mean, threshold
        Shape ``(n_days,)``: temperature, climatological mean and threshold on ``dates``.
    spans
        Inclusive index spans from :func:`event_spans`.
    """
    anomaly = sst - mean
    events = []
    for start, end in spans:
        segment = anomaly[start : end + 1]
        peak = start + int(np.argmax(segment))
        events.append(
            MarineHeatwave(
                start=dates[start],
                end=dates[end],
                peak=dates[peak],
                duration_days=end - start + 1,
                intensity_max=float(anomaly[peak]),
                intensity_mean=float(segment.mean()),
                intensity_cumulative=float(segment.sum()),
                rate_onset=_onset_rate(anomaly, start, peak),
                rate_decline=_decline_rate(anomaly, end, peak),
                category=_category(
                    sst[start : end + 1], mean[start : end + 1], threshold[start : end + 1]
                ),
            )
        )
    return events
