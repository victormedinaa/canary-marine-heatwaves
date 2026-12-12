"""Training loop for the U-Net forecaster with early stopping on validation loss."""

from __future__ import annotations

import copy
import logging
import random
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from canary_mhw.config import UNetConfig
from canary_mhw.forecast.data import IndexArray, Normalisation, gather_windows
from canary_mhw.forecast.unet import EXTRA_CHANNELS, UNet, UNetForecaster, network_inputs

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float32]


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch and ask for deterministic kernels; NumPy uses explicit generators."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


@dataclass(frozen=True)
class TrainingData:
    """Anomaly cube, its grid and the window starts used to train and validate."""

    anomaly: FloatArray
    dates: pd.DatetimeIndex
    lat: npt.NDArray[np.floating]
    lon: npt.NDArray[np.floating]
    sea: npt.NDArray[np.bool_]
    weights: npt.NDArray[np.float64]
    train_starts: IndexArray
    validation_starts: IndexArray
    history: int
    max_lead: int


@dataclass(frozen=True)
class TrainingLog:
    """Per-epoch losses in scaled units and the epoch that was kept."""

    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int


@dataclass(frozen=True)
class _ScaledProblem:
    data: TrainingData
    scale: float
    weights: torch.Tensor
    batch_size: int

    def batch(self, starts: IndexArray) -> tuple[torch.Tensor, torch.Tensor]:
        history, targets = gather_windows(
            self.data.anomaly, starts, self.data.history, self.data.max_lead
        )
        inputs = network_inputs(history, self.data.dates[starts], self.data.sea, self.scale)
        scaled = np.ascontiguousarray(targets / self.scale, dtype=np.float32)
        return inputs, torch.from_numpy(scaled)

    def loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        squared = (prediction - target) ** 2 * self.weights
        return squared.sum() / (self.weights.sum() * prediction.shape[0] * prediction.shape[1])


def _train_epoch(
    network: UNet, optimiser: torch.optim.Optimizer, problem: _ScaledProblem, order: IndexArray
) -> float:
    network.train()
    running = 0.0
    for i in range(0, order.size, problem.batch_size):
        starts = order[i : i + problem.batch_size]
        inputs, targets = problem.batch(starts)
        loss = problem.loss(network(inputs), targets)
        optimiser.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        optimiser.step()
        running += float(loss.detach()) * starts.size
    return running / order.size


def _validation_loss(network: UNet, problem: _ScaledProblem) -> float:
    network.eval()
    starts_all = problem.data.validation_starts
    total = 0.0
    with torch.no_grad():
        for i in range(0, starts_all.size, problem.batch_size):
            starts = starts_all[i : i + problem.batch_size]
            inputs, targets = problem.batch(starts)
            total += float(problem.loss(network(inputs), targets)) * starts.size
    return total / starts_all.size


def train_unet(
    data: TrainingData, config: UNetConfig, seed: int
) -> tuple[UNetForecaster, TrainingLog]:
    """Train on ``train_starts``; keep the weights with the lowest validation loss.

    The normalisation scale comes from training days only. Training stops after
    ``patience_epochs`` epochs without a validation improvement.
    """
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    scale = Normalisation.fit(data.anomaly, data.sea, np.unique(data.train_starts)).scale
    weights = torch.from_numpy(data.weights.astype(np.float32))[None, None]
    problem = _ScaledProblem(data, scale, weights, config.batch_size)
    starts = data.train_starts
    if config.max_train_samples is not None and starts.size > config.max_train_samples:
        starts = np.sort(rng.choice(starts, size=config.max_train_samples, replace=False))
    network = UNet(data.history + EXTRA_CHANNELS, data.max_lead, config.base_channels, config.depth)
    optimiser = torch.optim.AdamW(network.parameters(), lr=config.learning_rate)
    best_state, best_epoch = copy.deepcopy(network.state_dict()), 0
    train_curve: list[float] = []
    validation_curve: list[float] = []
    for epoch in range(1, config.epochs + 1):
        train_curve.append(_train_epoch(network, optimiser, problem, rng.permutation(starts)))
        validation_curve.append(_validation_loss(network, problem))
        logger.info(
            "epoch %d train %.4f validation %.4f", epoch, train_curve[-1], validation_curve[-1]
        )
        if validation_curve[-1] <= min(validation_curve):
            best_state, best_epoch = copy.deepcopy(network.state_dict()), epoch
        elif epoch - best_epoch >= config.patience_epochs:
            break
    network.load_state_dict(best_state)
    forecaster = UNetForecaster(network, data.sea, scale, torch.device("cpu"))
    return forecaster, TrainingLog(train_curve, validation_curve, best_epoch)
