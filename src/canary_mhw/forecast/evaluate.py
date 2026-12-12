"""Scores per model, region and lead, split into heatwave and normal verification days."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from canary_mhw.bootstrap import moving_block_indices, percentile_interval
from canary_mhw.forecast.baselines import Forecaster
from canary_mhw.forecast.data import AnomalyCube, IndexArray, gather_windows
from canary_mhw.forecast.metrics import daily_anomaly_acc, daily_mse

FloatArray = npt.NDArray[np.floating]
Regime = Literal["heatwave", "normal"]
REFERENCE_MODEL = "persistence"
PREDICTION_BATCH = 256
REGIMES: tuple[Regime, Regime] = ("heatwave", "normal")


@dataclass(frozen=True)
class DailyScores:
    """Per-verification-day scores of one model, region and lead."""

    dates: pd.DatetimeIndex
    mse: FloatArray
    acc: FloatArray


@dataclass(frozen=True)
class Verification:
    """Window starts to verify and the weights of each scored region."""

    starts: IndexArray
    history: int
    max_lead: int
    region_weights: dict[str, npt.NDArray[np.float64]]


def score_forecasters(
    cube: AnomalyCube, forecasters: list[Forecaster], verification: Verification
) -> dict[tuple[str, str, int], DailyScores]:
    """Daily MSE and anomaly ACC keyed by ``(model, region, lead)``."""
    pieces: dict[tuple[str, str, int], list[tuple[FloatArray, FloatArray]]] = {}
    for i in range(0, verification.starts.size, PREDICTION_BATCH):
        starts = verification.starts[i : i + PREDICTION_BATCH]
        history, targets = gather_windows(
            cube.anomaly, starts, verification.history, verification.max_lead
        )
        for forecaster in forecasters:
            forecast = forecaster.predict(history, cube.dates[starts])
            for lead in range(1, verification.max_lead + 1):
                f, o = forecast[:, lead - 1], targets[:, lead - 1]
                for region, weights in verification.region_weights.items():
                    key = (forecaster.name, region, lead)
                    scores = (daily_mse(f, o, weights), daily_anomaly_acc(f, o, weights))
                    pieces.setdefault(key, []).append(scores)
    result = {}
    for (model, region, lead), parts in pieces.items():
        dates = cube.dates[verification.starts + lead]
        mse = np.concatenate([p[0] for p in parts])
        acc = np.concatenate([p[1] for p in parts])
        result[(model, region, lead)] = DailyScores(dates, mse, acc)
    return result


def regime_of(dates: pd.DatetimeIndex, heatwave_dates: pd.DatetimeIndex) -> npt.NDArray[np.bool_]:
    """True where a verification date is a heatwave day of the region."""
    return np.asarray(dates.isin(heatwave_dates))


@dataclass(frozen=True)
class BootstrapSettings:
    """Moving-block bootstrap over verification days."""

    block_days: int
    samples: int
    seed: int


def _bootstrap_draws(
    mse: FloatArray, acc: FloatArray, reference_mse: FloatArray, settings: BootstrapSettings
) -> npt.NDArray[np.float64]:
    rng = np.random.default_rng(settings.seed)
    draws = np.empty((settings.samples, 3))
    for k in range(settings.samples):
        idx = moving_block_indices(mse.size, settings.block_days, rng)
        draws[k] = (
            np.sqrt(mse[idx].mean()),
            np.nanmean(acc[idx]) if np.isfinite(acc[idx]).any() else np.nan,
            1.0 - mse[idx].mean() / reference_mse[idx].mean(),
        )
    return draws


def _summary_row(
    scores: DailyScores,
    reference: DailyScores,
    chosen: npt.NDArray[np.bool_],
    settings: BootstrapSettings,
) -> tuple[dict[str, float], npt.NDArray[np.float64]]:
    mse, acc, ref = scores.mse[chosen], scores.acc[chosen], reference.mse[chosen]
    draws = _bootstrap_draws(mse, acc, ref, settings)
    point = (
        float(np.sqrt(mse.mean())),
        float(np.nanmean(acc)) if np.isfinite(acc).any() else np.nan,
        float(1.0 - mse.mean() / ref.mean()),
    )
    row: dict[str, float] = {"n_days": float(chosen.sum())}
    for j, name in enumerate(("rmse_c", "acc", "skill_vs_persistence")):
        low, high = percentile_interval(draws[:, j])
        row |= {name: point[j], f"{name}_ci_low": low, f"{name}_ci_high": high}
    return row, draws


def skill_tables(
    scores: dict[tuple[str, str, int], DailyScores],
    heatwave_dates: dict[str, pd.DatetimeIndex],
    settings: BootstrapSettings,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-regime scores with 95 percent intervals, and the heatwave-minus-normal RMSE gap.

    The skill score is ``1 - MSE / MSE_persistence`` on the same days. The gap
    interval combines independent bootstrap draws of the two regimes.
    """
    rows, gaps = [], []
    for (model, region, lead), daily in sorted(scores.items()):
        reference = scores[(REFERENCE_MODEL, region, lead)]
        on_heatwave = regime_of(daily.dates, heatwave_dates[region])
        draws_by_regime: dict[str, npt.NDArray[np.float64]] = {}
        rmse_by_regime: dict[str, float] = {}
        for regime, chosen in zip(REGIMES, (on_heatwave, ~on_heatwave), strict=True):
            if chosen.sum() == 0:
                continue
            row, draws = _summary_row(daily, reference, chosen, settings)
            rows.append(
                {"model": model, "region": region, "lead_days": lead, "regime": regime} | row
            )
            draws_by_regime[regime] = draws[:, 0]
            rmse_by_regime[regime] = row["rmse_c"]
        if len(draws_by_regime) == len(REGIMES):
            gap = draws_by_regime["heatwave"] - draws_by_regime["normal"]
            point = rmse_by_regime["heatwave"] - rmse_by_regime["normal"]
            low, high = percentile_interval(gap)
            gaps.append(
                {
                    "model": model,
                    "region": region,
                    "lead_days": lead,
                    "rmse_gap_c": point,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(gaps)
