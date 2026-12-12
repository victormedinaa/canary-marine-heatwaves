"""Builds configured forecasters by name from the training data."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from dataclasses import dataclass

from canary_mhw.config import ForecastConfig
from canary_mhw.forecast.baselines import Climatology, DampedPersistence, Forecaster, Persistence
from canary_mhw.forecast.training import TrainingData, TrainingLog, train_unet

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BuildContext:
    """What a builder may use: training data, settings and the seed of this run."""

    data: TrainingData
    config: ForecastConfig
    seed: int


@dataclass(frozen=True)
class BuiltForecaster:
    """A ready forecaster and, for trained models, its training log."""

    forecaster: Forecaster
    log: TrainingLog | None = None


def _persistence(context: BuildContext) -> BuiltForecaster:
    return BuiltForecaster(Persistence(context.data.max_lead))


def _climatology(context: BuildContext) -> BuiltForecaster:
    return BuiltForecaster(Climatology(context.data.max_lead))


def _damped(context: BuildContext) -> BuiltForecaster:
    data = context.data
    return BuiltForecaster(DampedPersistence.fit(data.anomaly, data.train_starts, data.max_lead))


def _unet(context: BuildContext) -> BuiltForecaster:
    forecaster, log = train_unet(context.data, context.config.unet, context.seed)
    logger.info("unet seed %d kept epoch %d", context.seed, log.best_epoch)
    return BuiltForecaster(dataclasses.replace(forecaster, name=f"unet_seed{context.seed}"), log)


BUILDERS: dict[str, Callable[[BuildContext], BuiltForecaster]] = {
    "persistence": _persistence,
    "climatology": _climatology,
    "damped_persistence": _damped,
    "unet": _unet,
}


def build_forecaster(name: str, context: BuildContext) -> BuiltForecaster:
    """Construct the forecaster registered under ``name``.

    Raises
    ------
    KeyError
        If no builder is registered under ``name``.
    """
    if name not in BUILDERS:
        raise KeyError(f"unknown forecaster {name!r}; known: {sorted(BUILDERS)}")
    return BUILDERS[name](context)
