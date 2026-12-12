from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from canary_mhw.case_study import year_event_summary
from canary_mhw.config import TrendConfig
from canary_mhw.trends import decade_bins, theil_sen_trend


def test_decade_bins_mark_the_partial_decade() -> None:
    bins = decade_bins(1982, 2025, 1982, 10)
    assert [b.label for b in bins] == [
        "1982-1991",
        "1992-2001",
        "2002-2011",
        "2012-2021",
        "2022-2025",
    ]
    assert [b.partial for b in bins] == [False, False, False, False, True]


def test_theil_sen_recovers_a_linear_trend_with_noise_outlier() -> None:
    years = np.arange(1982, 2026)
    values = 0.3 * (years - 1982) + 5.0
    values[10] = 100.0
    trend = theil_sen_trend(
        years, values, "x", TrendConfig(bootstrap_samples=200), np.random.default_rng(0)
    )
    assert trend.slope_per_decade == pytest.approx(3.0)
    assert trend.ci_low <= trend.slope_per_decade <= trend.ci_high
    assert trend.n_years == years.size


def test_year_event_is_ranked_against_the_record() -> None:
    events = pd.DataFrame(
        {
            "start": pd.to_datetime(["2001-06-01", "2023-07-01", "2023-01-02"]),
            "end": pd.to_datetime(["2001-06-20", "2023-08-10", "2023-01-08"]),
            "peak": pd.to_datetime(["2001-06-10", "2023-07-20", "2023-01-05"]),
            "duration_days": [20, 41, 7],
            "intensity_max": [2.0, 1.5, 3.0],
            "intensity_mean": [1.0, 1.0, 2.0],
            "intensity_cumulative": [20.0, 41.0, 14.0],
            "rate_onset": [0.1, 0.1, 0.1],
            "rate_decline": [0.1, 0.1, 0.1],
            "category": ["strong", "moderate", "severe"],
        }
    )
    extent = pd.DataFrame(
        {"date": pd.date_range("2023-01-01", periods=365), "box": np.linspace(0, 1, 365)}
    )
    summary = year_event_summary("box", events, extent, 2023)
    assert summary["start"] == pd.Timestamp("2023-07-01")
    assert summary["rank_duration_days"] == 1
    assert summary["rank_intensity_max"] == 3
    assert summary["events_touching_year"] == 2
    assert summary["peak_extent_fraction"] == pytest.approx(1.0)
