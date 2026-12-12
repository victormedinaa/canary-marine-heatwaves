from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st

from canary_mhw.detection import describe_events, event_spans, heatwave_days, run_lengths


def hot(pattern: list[tuple[int, int]]) -> np.ndarray:
    return np.concatenate([np.full(n, bool(flag)) for flag, n in pattern])


def spans(pattern: list[tuple[int, int]]) -> list[tuple[int, int]]:
    flags = hot(pattern)
    return event_spans(heatwave_days(flags, min_duration=5, max_gap=2))


def test_five_day_exceedance_is_an_event_and_four_is_not() -> None:
    assert spans([(0, 3), (1, 5), (0, 3)]) == [(3, 7)]
    assert spans([(0, 3), (1, 4), (0, 3)]) == []


def test_gap_of_two_days_joins_and_three_does_not() -> None:
    assert spans([(1, 5), (0, 2), (1, 6)]) == [(0, 12)]
    assert spans([(1, 5), (0, 3), (1, 6)]) == [(0, 4), (8, 13)]


def test_short_runs_are_not_joined_to_events() -> None:
    assert spans([(1, 5), (0, 1), (1, 2), (0, 3)]) == [(0, 4)]
    assert spans([(0, 1), (1, 2), (0, 1), (1, 5)]) == [(4, 8)]


def test_event_touching_the_series_edges() -> None:
    assert spans([(1, 6)]) == [(0, 5)]


def test_vectorised_mask_matches_columnwise() -> None:
    rng = np.random.default_rng(0)
    flags = rng.random((400, 7)) > 0.4
    together = heatwave_days(flags, min_duration=5, max_gap=2)
    for j in range(flags.shape[1]):
        alone = heatwave_days(flags[:, j], min_duration=5, max_gap=2)
        np.testing.assert_array_equal(together[:, j], alone)


@given(st.lists(st.booleans(), min_size=1, max_size=60))
def test_run_lengths_match_a_plain_loop(values: list[bool]) -> None:
    flags = np.array(values)
    expected = []
    i = 0
    while i < len(values):
        j = i
        while j < len(values) and values[j] == values[i]:
            j += 1
        expected.extend([j - i] * (j - i))
        i = j
    np.testing.assert_array_equal(run_lengths(flags), expected)


@given(st.lists(st.booleans(), min_size=1, max_size=80))
def test_heatwave_days_only_add_days_inside_gaps(values: list[bool]) -> None:
    flags = np.array(values)
    in_event = heatwave_days(flags, min_duration=5, max_gap=2)
    for start, end in event_spans(in_event):
        assert end - start + 1 >= 5
        assert flags[start]
        assert flags[end]


def test_intensity_metrics_match_hand_computation() -> None:
    dates = pd.date_range("2000-01-01", periods=9, freq="D")
    mean = np.full(9, 20.0)
    threshold = np.full(9, 21.0)
    sst = np.array([20.0, 20.5, 21.5, 22.0, 23.0, 22.5, 21.2, 20.6, 20.0])
    in_event = heatwave_days(sst > threshold, min_duration=5, max_gap=2)
    (event,) = describe_events(sst, mean, threshold, dates, event_spans(in_event))
    anomalies = np.array([1.5, 2.0, 3.0, 2.5, 1.2])
    assert event.start == dates[2]
    assert event.end == dates[6]
    assert event.peak == dates[4]
    assert event.duration_days == 5
    assert event.intensity_max == pytest.approx(3.0)
    assert event.intensity_mean == pytest.approx(anomalies.mean())
    assert event.intensity_cumulative == pytest.approx(anomalies.sum())
    assert event.rate_onset == pytest.approx((3.0 - 0.5 * (1.5 + 0.5)) / 2.5)
    assert event.rate_decline == pytest.approx((3.0 - 0.5 * (1.2 + 0.6)) / 2.5)
    assert event.category == "severe"
