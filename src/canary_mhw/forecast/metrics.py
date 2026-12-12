"""Area-weighted verification scores, computed per verification day.

All fields have shape ``(n_days, n_lat, n_lon)``; ``weights`` has shape
``(n_lat, n_lon)`` and is zero on land and outside the scored region, so land
never contributes. Anomaly scores follow the WeatherBench convention (Rasp et
al., 2020): anomalies are taken against a climatology fitted on training years,
and the anomaly correlation is uncentred.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating]


def _check(forecast: FloatArray, observed: FloatArray, weights: FloatArray) -> None:
    if forecast.shape != observed.shape or forecast.shape[1:] != weights.shape:
        raise ValueError(
            f"shape mismatch: forecast {forecast.shape}, observed {observed.shape}, "
            f"weights {weights.shape}"
        )
    if weights.sum() <= 0:
        raise ValueError("weights sum to zero; the region has no sea cell")


def _weighted_sum(field: FloatArray, weights: FloatArray) -> FloatArray:
    scored = np.where(weights[None] > 0, field, 0.0)
    return np.asarray((scored * weights[None]).sum(axis=(1, 2)))


def daily_mse(forecast: FloatArray, observed: FloatArray, weights: FloatArray) -> FloatArray:
    """Weighted mean squared error per day, shape ``(n_days,)``, in squared input units."""
    _check(forecast, observed, weights)
    return _weighted_sum((forecast - observed) ** 2, weights) / weights.sum()


def daily_anomaly_acc(
    forecast_anomaly: FloatArray, observed_anomaly: FloatArray, weights: FloatArray
) -> FloatArray:
    """Uncentred anomaly correlation per day; NaN where either field is all zero."""
    _check(forecast_anomaly, observed_anomaly, weights)
    cross = _weighted_sum(forecast_anomaly * observed_anomaly, weights)
    norm = np.sqrt(
        _weighted_sum(forecast_anomaly**2, weights) * _weighted_sum(observed_anomaly**2, weights)
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(norm > 0, cross / norm, np.nan)


def rmse(mse_per_day: FloatArray) -> float:
    """Root of the mean of daily mean squared errors."""
    return float(np.sqrt(np.mean(mse_per_day)))


def pooled_mean_acc(forecast: FloatArray, observed: FloatArray, weights: FloatArray) -> float:
    """Correlation after removing one weighted mean pooled over all days and cells.

    This reproduces the definition used in the earlier version of this
    repository. Applied to full SST fields it rewards the seasonal cycle and the
    mean spatial gradient, which any forecast that keeps them gets right.
    """
    _check(forecast, observed, weights)
    w = np.broadcast_to(weights, forecast.shape)
    sea = w > 0
    f, o, w = forecast[sea], observed[sea], w[sea]
    f_dev = f - np.average(f, weights=w)
    o_dev = o - np.average(o, weights=w)
    return float(np.sum(w * f_dev * o_dev) / np.sqrt(np.sum(w * f_dev**2) * np.sum(w * o_dev**2)))
