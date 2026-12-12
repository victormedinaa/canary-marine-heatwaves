"""Reference anomaly forecasts: persistence, damped persistence and climatology.

Every forecaster maps a history of shape ``(batch, history, lat, lon)`` to
forecasts of shape ``(batch, max_lead, lat, lon)``, in degC anomaly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float32]


class Forecaster(Protocol):
    """Anomaly forecast for leads ``1..max_lead`` days."""

    @property
    def name(self) -> str:
        """Label used in result tables."""
        ...

    def predict(self, history: FloatArray, init_dates: pd.DatetimeIndex) -> FloatArray:
        """Forecast of shape ``(batch, max_lead, lat, lon)``."""
        ...


@dataclass(frozen=True)
class Persistence:
    """Repeat the last observed anomaly at every lead."""

    max_lead: int
    name: str = "persistence"

    def predict(self, history: FloatArray, init_dates: pd.DatetimeIndex) -> FloatArray:
        """Forecast of shape ``(batch, max_lead, lat, lon)``."""
        last = history[:, -1:]
        return np.repeat(last, self.max_lead, axis=1)


@dataclass(frozen=True)
class Climatology:
    """Forecast a zero anomaly, that is the baseline climatology itself."""

    max_lead: int
    name: str = "climatology"

    def predict(self, history: FloatArray, init_dates: pd.DatetimeIndex) -> FloatArray:
        """Forecast of shape ``(batch, max_lead, lat, lon)``."""
        batch, _, n_lat, n_lon = history.shape
        return np.zeros((batch, self.max_lead, n_lat, n_lon), dtype=np.float32)


@dataclass(frozen=True)
class DampedPersistence:
    """Last anomaly times a per-cell, per-lead damping factor ``phi``.

    ``phi`` has shape ``(max_lead, lat, lon)`` and is the least-squares
    regression coefficient of the anomaly at ``t + lead`` on the anomaly at
    ``t`` over training windows, with no intercept.
    """

    phi: FloatArray
    name: str = "damped_persistence"

    @classmethod
    def fit(
        cls, anomaly: FloatArray, starts: npt.NDArray[np.int64], max_lead: int
    ) -> DampedPersistence:
        """Fit ``phi`` on initialisation indices ``starts`` of an anomaly cube.

        ``phi`` is zero where the input anomaly never varies (land).
        """
        last = anomaly[starts].astype(np.float64)
        denominator = (last**2).sum(axis=0)
        phi = np.zeros((max_lead, *anomaly.shape[1:]), dtype=np.float32)
        for lead in range(1, max_lead + 1):
            numerator = (last * anomaly[starts + lead]).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                phi[lead - 1] = np.where(denominator > 0, numerator / denominator, 0.0)
        return cls(phi)

    def predict(self, history: FloatArray, init_dates: pd.DatetimeIndex) -> FloatArray:
        """Forecast of shape ``(batch, max_lead, lat, lon)``."""
        return np.asarray(self.phi[None] * history[:, -1:], dtype=np.float32)
