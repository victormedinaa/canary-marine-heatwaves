"""Forecast-skill experiment and the pooled-mean ACC demonstration."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from canary_mhw.config import ExperimentConfig
from canary_mhw.forecast.baselines import Forecaster
from canary_mhw.forecast.data import AnomalyCube, build_anomaly_cube, window_starts
from canary_mhw.forecast.evaluate import (
    BootstrapSettings,
    Verification,
    score_forecasters,
    skill_tables,
)
from canary_mhw.forecast.metrics import daily_anomaly_acc, pooled_mean_acc
from canary_mhw.forecast.registry import BuildContext, BuiltForecaster, build_forecaster
from canary_mhw.forecast.training import TrainingData
from canary_mhw.pipeline import CoarseInputs, coarse_inputs, output_path, read_result
from canary_mhw.provenance import write_csv, write_manifest

logger = logging.getLogger(__name__)

UNET = "unet"


def training_data(
    config: ExperimentConfig, cube: AnomalyCube, inputs: CoarseInputs
) -> TrainingData:
    """Windows of the train and validation years on the coarse anomaly cube."""
    f = config.forecast
    return TrainingData(
        anomaly=cube.anomaly,
        dates=cube.dates,
        lat=inputs.grid.lat,
        lon=inputs.grid.lon,
        sea=cube.sea,
        weights=inputs.sea_weights,
        train_starts=window_starts(cube.dates, f.splits.train, f.history_days, f.max_lead_days),
        validation_starts=window_starts(
            cube.dates, f.splits.validation, f.history_days, f.max_lead_days
        ),
        history=f.history_days,
        max_lead=f.max_lead_days,
    )


def _training_rows(built: BuiltForecaster, name: str) -> list[dict[str, object]]:
    if built.log is None:
        return []
    log = built.log
    return [
        {
            "model": name,
            "epoch": epoch,
            "train_loss": train,
            "validation_loss": validation,
            "kept": epoch == log.best_epoch,
        }
        for epoch, (train, validation) in enumerate(
            zip(log.train_loss, log.validation_loss, strict=True), start=1
        )
    ]


def build_all(
    config: ExperimentConfig, data: TrainingData
) -> tuple[list[Forecaster], list[dict[str, object]]]:
    """Every configured forecaster; the U-Net once per seed, named ``unet_seed<k>``."""
    forecasters: list[Forecaster] = []
    logs: list[dict[str, object]] = []
    for name in config.forecast.models:
        seeds = config.forecast.unet.seeds if name == UNET else (config.forecast.seed,)
        for seed in seeds:
            built = build_forecaster(name, BuildContext(data, config.forecast, seed))
            forecaster = built.forecaster
            logs.extend(_training_rows(built, forecaster.name))
            forecasters.append(forecaster)
    return forecasters, logs


def seed_summary(skill: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of U-Net scores across seeds."""
    unet = skill[skill["model"].str.startswith(f"{UNET}_seed")]
    if unet.empty:
        return pd.DataFrame()
    grouped = unet.groupby(["region", "lead_days", "regime"])
    stats = grouped[["rmse_c", "acc", "skill_vs_persistence"]].agg(["mean", "std"])
    stats.columns = pd.Index(["_".join(map(str, c)) for c in stats.columns.to_flat_index()])
    return stats.reset_index().assign(model=UNET, n_seeds=grouped.size().to_numpy())


def heatwave_dates_by_region(config: ExperimentConfig) -> dict[str, pd.DatetimeIndex]:
    """Heatwave days of each region's area-mean series, from the detection stage."""
    result = {}
    for region in config.regions:
        daily = read_result(config, f"mhw_daily_{region.name}.csv", ("date",))
        result[region.name] = pd.DatetimeIndex(daily.loc[daily["in_event"].astype(bool), "date"])
    return result


def run_forecast(config: ExperimentConfig) -> None:
    """Train and score every configured model on the test years, by regime."""
    f = config.forecast
    inputs = coarse_inputs(config)
    cube = build_anomaly_cube(inputs.sst, inputs.grid.sea, inputs.dates, config.detection)
    data = training_data(config, cube, inputs)
    forecasters, logs = build_all(config, data)
    test_starts = window_starts(cube.dates, f.splits.test, f.history_days, f.max_lead_days)
    verification = Verification(test_starts, f.history_days, f.max_lead_days, inputs.region_weights)
    scores = score_forecasters(cube, forecasters, verification)
    settings = BootstrapSettings(f.bootstrap_block_days, f.bootstrap_samples, f.seed)
    skill, gaps = skill_tables(scores, heatwave_dates_by_region(config), settings)
    write_csv(skill, output_path(config, "forecast_skill.csv"), config)
    write_csv(gaps, output_path(config, "forecast_regime_gap.csv"), config)
    write_csv(seed_summary(skill), output_path(config, "forecast_unet_seeds.csv"), config)
    write_csv(pd.DataFrame(logs), output_path(config, "forecast_unet_training.csv"), config)
    write_manifest(
        config,
        "forecast",
        {"train_windows": int(data.train_starts.size), "test_windows": int(test_starts.size)},
    )


def acc_definitions(
    cube: AnomalyCube, weights: np.ndarray, starts: np.ndarray, max_lead: int
) -> pd.DataFrame:
    """Absolute-SST persistence scored by the pooled-mean ACC and by the anomaly ACC.

    The absolute SST is rebuilt as anomaly plus climatological mean, so both
    definitions see the same fields. ``weights`` are zero on land.
    """
    filled = cube.anomaly + cube.clim_mean
    rows = []
    for lead in range(1, max_lead + 1):
        forecast, observed = filled[starts], filled[starts + lead]
        clim = cube.clim_mean[starts + lead]
        anomaly_acc = daily_anomaly_acc(forecast - clim, observed - clim, weights)
        rows.append(
            {
                "model": "persistence",
                "lead_days": lead,
                "pooled_mean_acc": pooled_mean_acc(forecast, observed, weights),
                "anomaly_acc": float(np.nanmean(anomaly_acc)),
                "n_days": int(starts.size),
            }
        )
    return pd.DataFrame(rows)


def run_acc_demo(config: ExperimentConfig) -> None:
    """Write both ACC definitions for persistence on the test years of the whole domain."""
    f = config.forecast
    inputs = coarse_inputs(config)
    cube = build_anomaly_cube(inputs.sst, inputs.grid.sea, inputs.dates, config.detection)
    starts = window_starts(cube.dates, f.splits.test, f.history_days, f.max_lead_days)
    table = acc_definitions(cube, inputs.sea_weights, starts, f.max_lead_days)
    write_csv(table, output_path(config, "acc_definitions.csv"), config)
    write_manifest(config, "acc_demo", {"test_windows": int(starts.size)})
