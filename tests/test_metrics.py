from __future__ import annotations

import numpy as np
import pytest

from canary_mhw.forecast.metrics import daily_anomaly_acc, daily_mse, pooled_mean_acc, rmse


def test_weighted_rmse_matches_hand_computation() -> None:
    weights = np.array([[1.0, 1.0], [3.0, 0.0]])
    forecast = np.array([[[1.0, 2.0], [0.0, 9.0]]])
    observed = np.array([[[0.0, 0.0], [1.0, -9.0]]])
    expected = (1 * 1 + 1 * 4 + 3 * 1) / 5
    assert daily_mse(forecast, observed, weights)[0] == pytest.approx(expected)
    assert rmse(daily_mse(forecast, observed, weights)) == pytest.approx(np.sqrt(expected))


def test_land_cells_never_contribute() -> None:
    weights = np.array([[1.0, 0.0]])
    forecast = np.array([[[1.0, np.nan]], [[2.0, 50.0]]])
    observed = np.array([[[0.0, 7.0]], [[2.0, -50.0]]])
    np.testing.assert_allclose(daily_mse(forecast, observed, weights), [1.0, 0.0])
    acc = daily_anomaly_acc(forecast, observed + 1.0, weights)
    assert np.isfinite(acc).all()


def test_anomaly_acc_matches_hand_computation() -> None:
    weights = np.array([[1.0, 2.0]])
    forecast = np.array([[[1.0, -1.0]]])
    observed = np.array([[[2.0, 1.0]]])
    cross = 1 * 1 * 2 + 2 * (-1) * 1
    norm = np.sqrt((1 + 2 * 1) * (1 * 4 + 2 * 1))
    assert daily_anomaly_acc(forecast, observed, weights)[0] == pytest.approx(cross / norm)


def test_zero_forecast_has_undefined_acc() -> None:
    weights = np.ones((1, 2))
    acc = daily_anomaly_acc(np.zeros((1, 1, 2)), np.ones((1, 1, 2)), weights)
    assert np.isnan(acc[0])


def test_pooled_mean_acc_rewards_the_seasonal_cycle() -> None:
    rng = np.random.default_rng(0)
    days = np.arange(730)
    seasonal = 3.0 * np.cos(2 * np.pi * days / 365.25)
    anomaly = np.zeros(days.size)
    for t in range(1, days.size):
        anomaly[t] = 0.7 * anomaly[t - 1] + rng.normal(0.0, 0.5)
    sst = (20.0 + seasonal + anomaly)[:, None, None] * np.ones((1, 1, 3))
    clim = (20.0 + seasonal)[:, None, None] * np.ones((1, 1, 3))
    lead = 5
    forecast, observed = sst[:-lead], sst[lead:]
    weights = np.ones((1, 3))
    pooled = pooled_mean_acc(forecast, observed, weights)
    anomaly_acc = np.nanmean(
        daily_anomaly_acc(forecast - clim[lead:], observed - clim[lead:], weights)
    )
    assert pooled > 0.9
    assert pooled - anomaly_acc > 0.2
