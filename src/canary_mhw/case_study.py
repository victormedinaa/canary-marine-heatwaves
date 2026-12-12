"""The event of a chosen year, its rank in the record and its spatial extent."""

from __future__ import annotations

import numpy as np
import pandas as pd

RANKED_METRICS = ("duration_days", "intensity_max", "intensity_cumulative")


def events_overlapping(events: pd.DataFrame, year: int) -> pd.DataFrame:
    """Events with at least one day in ``year``."""
    start = pd.DatetimeIndex(events["start"])
    end = pd.DatetimeIndex(events["end"])
    overlaps = (start <= pd.Timestamp(year=year, month=12, day=31)) & (
        end >= pd.Timestamp(year=year, month=1, day=1)
    )
    return events[overlaps]


def ranked_events(events: pd.DataFrame) -> pd.DataFrame:
    """Add ``rank_<metric>`` columns, 1 for the largest value in the record."""
    ranked = events.copy()
    for metric in RANKED_METRICS:
        ranked[f"rank_{metric}"] = events[metric].rank(ascending=False, method="min").astype(int)
    return ranked


def year_event_summary(
    region: str, events: pd.DataFrame, extent: pd.DataFrame, year: int
) -> dict[str, object]:
    """The event of ``year`` with the largest cumulative intensity, with its ranks.

    ``extent`` has a ``date`` column and one column per region holding the
    fraction of the region's cells in a heatwave on that day. When no event
    touches ``year`` the event fields are empty and ``found`` is False.
    """
    ranked = ranked_events(events)
    candidates = events_overlapping(ranked, year)
    in_year = extent[pd.DatetimeIndex(extent["date"]).year == year]
    peak_row = in_year.iloc[int(np.argmax(in_year[region].to_numpy()))] if len(in_year) else None
    summary: dict[str, object] = {
        "region": region,
        "year": year,
        "events_in_record": len(events),
        "events_touching_year": len(candidates),
        "peak_extent_fraction": float(peak_row[region]) if peak_row is not None else float("nan"),
        "peak_extent_date": peak_row["date"] if peak_row is not None else None,
        "found": len(candidates) > 0,
    }
    if not len(candidates):
        return summary
    chosen = candidates.iloc[int(np.argmax(candidates["intensity_cumulative"].to_numpy()))]
    for column in (
        "start",
        "end",
        "peak",
        "duration_days",
        "intensity_max",
        "intensity_mean",
        "intensity_cumulative",
        "rate_onset",
        "rate_decline",
        "category",
    ):
        summary[column] = chosen[column]
    for metric in RANKED_METRICS:
        summary[f"rank_{metric}"] = int(chosen[f"rank_{metric}"])
    return summary
