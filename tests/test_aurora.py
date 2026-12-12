from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("aurora")

from canary_mhw.config import AuroraConfig
from canary_mhw.forecast.aurora import (
    AuroraForecaster,
    CheckpointMismatchError,
    PaddedGrid,
    build_aurora,
    merge_checkpoint,
)


def test_merge_accounts_for_every_key() -> None:
    model_state = {
        "encoder.surf_token_embeds.weights.sst_anomaly": torch.zeros(2),
        "backbone.lora_A": torch.zeros(2),
        "backbone.block.weight": torch.zeros(3),
    }
    checkpoint = {
        "encoder.surf_token_embeds.weights.2t": torch.ones(2),
        "backbone.block.weight": torch.ones(3),
    }
    merged, report = merge_checkpoint(model_state, checkpoint)
    assert torch.equal(merged["backbone.block.weight"], torch.ones(3))
    assert report.dropped == ["encoder.surf_token_embeds.weights.2t"]
    assert sorted(report.initialised) == sorted(
        ["encoder.surf_token_embeds.weights.sst_anomaly", "backbone.lora_A"]
    )


@pytest.mark.parametrize(
    ("model_state", "checkpoint"),
    [
        ({"a.weight": torch.zeros(1)}, {"a.weight": torch.zeros(1), "mystery": torch.zeros(1)}),
        ({"a.weight": torch.zeros(1), "b.weight": torch.zeros(1)}, {"a.weight": torch.zeros(1)}),
        ({"a.weight": torch.zeros(1)}, {"a.weight": torch.zeros(2)}),
    ],
)
def test_merge_rejects_unexplained_differences(
    model_state: dict[str, torch.Tensor], checkpoint: dict[str, torch.Tensor]
) -> None:
    with pytest.raises(CheckpointMismatchError):
        merge_checkpoint(model_state, checkpoint)


def test_padded_grid_round_trip() -> None:
    lat, lon = np.linspace(20, 30, 10), np.linspace(-20, -10, 13)
    sea = np.ones((10, 13), dtype=bool)
    grid = PaddedGrid.from_grid(lat, lon, sea)
    fields = np.random.default_rng(0).normal(size=(2, 10, 13)).astype(np.float32)
    padded = grid.to_model(fields)
    assert padded.shape[-2:] == (12, 16)
    assert (torch.diff(grid.lat) < 0).all()
    np.testing.assert_array_equal(grid.from_model(padded), fields)


def test_tiny_stand_in_rolls_out_every_lead() -> None:
    torch.manual_seed(0)
    lat, lon = np.linspace(20, 30, 16), np.linspace(-20, -10, 16)
    sea = np.ones((16, 16), dtype=bool)
    sea[0, 0] = False
    model = build_aurora(AuroraConfig(size="tiny"), scale=0.5)
    forecaster = AuroraForecaster(
        model, PaddedGrid.from_grid(lat, lon, sea), sea, 3, torch.device("cpu")
    )
    history = np.random.default_rng(1).normal(size=(2, 3, 16, 16)).astype(np.float32)
    dates = pd.DatetimeIndex(["2020-01-03", "2020-01-04"])
    forecast = forecaster.predict(history, dates)
    assert forecast.shape == (2, 3, 16, 16)
    assert np.isfinite(forecast).all()
    assert (forecast[:, :, 0, 0] == 0).all()
