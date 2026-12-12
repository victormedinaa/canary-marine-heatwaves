from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from canary_mhw.climatology import (
    FEB_28,
    FEB_29,
    circular_moving_average,
    day_of_leap_year,
    hobday_climatology,
)

from .conftest import detection


def test_day_of_leap_year_keeps_march_first_on_day_61() -> None:
    dates = pd.DatetimeIndex(["2001-02-28", "2001-03-01", "2004-02-29", "2004-03-01", "2001-12-31"])
    np.testing.assert_array_equal(day_of_leap_year(dates), [59, 61, 60, 61, 366])


def test_climatology_uses_baseline_years_only() -> None:
    dates = pd.date_range("2000-01-01", "2005-12-31", freq="D")
    rng = np.random.default_rng(1)
    sst = rng.normal(20.0, 1.0, size=(dates.size, 2))
    changed = sst.copy()
    changed[dates.year >= 2003] += 50.0
    settings = detection(2000, 2002)
    before = hobday_climatology(sst, dates, settings)
    after = hobday_climatology(changed, dates, settings)
    np.testing.assert_allclose(before.mean, after.mean)
    np.testing.assert_allclose(before.threshold, after.threshold)


def test_leap_day_is_mean_of_neighbours_before_smoothing() -> None:
    dates = pd.date_range("2000-01-01", "2003-12-31", freq="D")
    values = np.asarray(day_of_leap_year(dates), dtype=float)[:, None] ** 2
    clim = hobday_climatology(
        values, dates, detection(2000, 2003, window_half_width_days=0, smoothing_width_days=1)
    )
    feb28, mar1 = clim.mean[FEB_28 - 1, 0], clim.mean[FEB_29, 0]
    assert clim.mean[FEB_29 - 1, 0] == pytest.approx(0.5 * (feb28 + mar1))
    assert feb28 == pytest.approx(59.0**2)


def test_constant_series_gives_constant_climatology_and_threshold() -> None:
    dates = pd.date_range("2000-01-01", "2002-12-31", freq="D")
    clim = hobday_climatology(np.full((dates.size, 3), 18.5), dates, detection(2000, 2002))
    np.testing.assert_allclose(clim.mean, 18.5)
    np.testing.assert_allclose(clim.threshold, 18.5)


def test_threshold_is_above_mean_for_noisy_series() -> None:
    dates = pd.date_range("2000-01-01", "2009-12-31", freq="D")
    sst = np.random.default_rng(2).normal(0.0, 1.0, size=(dates.size, 1))
    clim = hobday_climatology(sst, dates, detection(2000, 2009))
    assert (clim.threshold > clim.mean).all()


def test_nan_in_baseline_is_rejected() -> None:
    dates = pd.date_range("2000-01-01", "2001-12-31", freq="D")
    sst = np.ones((dates.size, 1))
    sst[10, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        hobday_climatology(sst, dates, detection(2000, 2001))


@given(arrays(np.float64, (366, 2), elements=st.floats(-5, 5)), st.sampled_from([1, 3, 31]))
def test_circular_moving_average_preserves_the_annual_mean(values: np.ndarray, width: int) -> None:
    smoothed = circular_moving_average(values, width)
    np.testing.assert_allclose(smoothed.mean(axis=0), values.mean(axis=0), atol=1e-9)
