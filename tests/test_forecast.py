from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from canary_mhw.config import SplitConfig, YearRange
from canary_mhw.forecast.baselines import Climatology, DampedPersistence, Forecaster, Persistence
from canary_mhw.forecast.data import Normalisation, gather_windows, window_starts
from canary_mhw.forecast.evaluate import regime_of

DATES = pd.date_range("2010-01-01", "2014-12-31", freq="D")


def test_overlapping_splits_are_rejected() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        SplitConfig.model_validate(
            {
                "train": {"first": 2010, "last": 2012},
                "validation": {"first": 2012, "last": 2012},
                "test": {"first": 2013, "last": 2014},
            }
        )


def test_windows_stay_inside_their_split_and_are_disjoint() -> None:
    history, lead = 3, 10
    used = {}
    for name, years in {
        "train": YearRange(first=2010, last=2012),
        "validation": YearRange(first=2013, last=2013),
        "test": YearRange(first=2014, last=2014),
    }.items():
        starts = window_starts(DATES, years, history, lead)
        span = starts[:, None] + np.arange(-(history - 1), lead + 1)[None, :]
        assert set(DATES[span.ravel()].year) <= set(years.years())
        used[name] = set(span.ravel())
    assert not used["train"] & used["validation"]
    assert not used["validation"] & used["test"]


def test_normalisation_uses_training_days_only() -> None:
    rng = np.random.default_rng(0)
    anomaly = rng.normal(size=(DATES.size, 2, 2)).astype(np.float32)
    sea = np.ones((2, 2), dtype=bool)
    train = window_starts(DATES, YearRange(first=2010, last=2012), 1, 1)
    before = Normalisation.fit(anomaly, sea, train).scale
    anomaly[DATES.year >= 2013] *= 100.0
    assert Normalisation.fit(anomaly, sea, train).scale == pytest.approx(before)


def test_persistence_is_exact() -> None:
    anomaly = np.arange(DATES.size * 4, dtype=np.float32).reshape(-1, 2, 2)
    starts = np.array([5, 9])
    history, _ = gather_windows(anomaly, starts, 3, 4)
    forecast = Persistence(4).predict(history, DATES[starts])
    for k, t in enumerate(starts):
        for lead in range(4):
            np.testing.assert_array_equal(forecast[k, lead], anomaly[t])


def test_damped_persistence_recovers_ar1_coefficient() -> None:
    rng = np.random.default_rng(1)
    phi = 0.8
    series = np.zeros((20000, 1, 1), dtype=np.float32)
    for t in range(1, series.shape[0]):
        series[t] = phi * series[t - 1] + rng.normal()
    starts = np.arange(1, series.shape[0] - 3)
    fitted = DampedPersistence.fit(series, starts, 3).phi[:, 0, 0]
    np.testing.assert_allclose(fitted, [phi, phi**2, phi**3], atol=0.02)


@pytest.mark.parametrize(
    "forecaster",
    [
        Persistence(4),
        Climatology(4),
        DampedPersistence(np.full((4, 3, 5), 0.5, dtype=np.float32)),
    ],
)
def test_forecaster_contract(forecaster: Forecaster) -> None:
    history = np.random.default_rng(2).normal(size=(6, 3, 3, 5)).astype(np.float32)
    forecast = forecaster.predict(history, DATES[:6])
    assert forecast.shape == (6, 4, 3, 5)
    assert np.isfinite(forecast).all()


def test_heatwave_and_normal_days_partition_verification_days() -> None:
    verification = pd.date_range("2014-01-01", periods=50, freq="D")
    heatwave = pd.DatetimeIndex(["2014-01-05", "2014-01-06", "2013-12-31"])
    on = regime_of(verification, heatwave)
    assert on.sum() == 2
    assert (on | ~on).all()
    assert not (on & ~on).any()
