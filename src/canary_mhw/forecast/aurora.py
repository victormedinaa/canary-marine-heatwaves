"""Experimental adapter that fine-tunes Aurora (Bodnar et al., 2024) on daily SST anomalies.

It is not part of the headline: it runs only through ``canary-mhw
aurora-experiment`` and its rows are labelled ``aurora_experimental``.

Design, checked against the ``microsoft-aurora==2.0.1`` source:

- SST anomaly enters as a new surface variable ``sst_anomaly`` whose
  normalisation is set through the ``surf_stats`` argument. Its encoder
  embedding and decoder head do not exist in any checkpoint and are trained
  from scratch.
- Aurora 2.0.1 needs at least one atmospheric variable. The adapter feeds a
  zero field for ``t`` at a single 1000 hPa level; it carries no information.
- The model step is set to one day with the ``timestep`` argument, so the lead
  time embedding sees 24 h rather than the pretrained 6 h.
- Pretrained weights are merged into the model's own state dict and loaded with
  ``strict=True``. Every key left out is accounted for: checkpoint weights of
  variables this model does not use are dropped by name, and the only model
  keys allowed to stay at their initial values are the new variable and LoRA.
  Anything else raises.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from canary_mhw.config import EXPERIMENTAL_SUFFIX, AuroraConfig
from canary_mhw.forecast.data import IndexArray, gather_windows

logger = logging.getLogger(__name__)

SST_VARIABLE = "sst_anomaly"
STATIC_VARIABLE = "lsm"
PLACEHOLDER_ATMOS = "t"
PLACEHOLDER_LEVEL_HPA = 1000
HISTORY_STEPS = 2
PATCH_SIZE = 4
STEP = timedelta(days=1)
TINY_ARCHITECTURE: dict[str, Any] = {
    "embed_dim": 32,
    "num_heads": 4,
    "encoder_depths": (1, 1, 1),
    "encoder_num_heads": (2, 2, 2),
    "decoder_depths": (1, 1, 1),
    "decoder_num_heads": (2, 2, 2),
    "window_size": (1, 2, 2),
    "latent_levels": 2,
}
UNUSED_CHECKPOINT_VARIABLES = ("2t", "10u", "10v", "msl", "z", "slt", "u", "v", "q")

FloatArray = npt.NDArray[np.float32]


class CheckpointMismatchError(RuntimeError):
    """Raised when checkpoint and model keys differ in a way the adapter does not expect."""


def build_aurora(config: AuroraConfig, scale: float) -> Any:
    """Aurora configured for one SST-anomaly surface variable and a one-day step.

    ``scale`` is the training-set anomaly standard deviation in degC.
    """
    from aurora import Aurora  # noqa: PLC0415

    architecture = TINY_ARCHITECTURE if config.size == "tiny" else {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The normalisation statics")
        return Aurora(
            surf_vars=(SST_VARIABLE,),
            static_vars=(STATIC_VARIABLE,),
            atmos_vars=(PLACEHOLDER_ATMOS,),
            patch_size=PATCH_SIZE,
            timestep=STEP,
            use_lora=config.use_lora,
            surf_stats={SST_VARIABLE: (0.0, scale)},
            **architecture,
        )


@dataclass(frozen=True)
class MergeReport:
    """Keys dropped from the checkpoint and model keys kept at initial values."""

    dropped: list[str] = field(default_factory=list)
    initialised: list[str] = field(default_factory=list)


def _names_variable(key: str, variables: tuple[str, ...]) -> bool:
    return any(key.endswith(f".{v}") or f".{v}." in key for v in variables)


def merge_checkpoint(
    model_state: dict[str, torch.Tensor], checkpoint: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], MergeReport]:
    """Overlay checkpoint weights on ``model_state`` with every difference accounted for.

    Raises
    ------
    CheckpointMismatchError
        If a checkpoint key belongs to no unused variable and is absent from the
        model, if a model key other than the new variable or LoRA is missing from
        the checkpoint, or if a shared key has a different shape.
    """
    extra = sorted(set(checkpoint) - set(model_state))
    unexplained = [k for k in extra if not _names_variable(k, UNUSED_CHECKPOINT_VARIABLES)]
    if unexplained:
        raise CheckpointMismatchError(f"checkpoint keys unknown to the model: {unexplained[:5]}")
    missing = sorted(set(model_state) - set(checkpoint))
    unexpected = [k for k in missing if SST_VARIABLE not in k and "lora" not in k]
    if unexpected:
        raise CheckpointMismatchError(f"model keys missing from the checkpoint: {unexpected[:5]}")
    shared = set(model_state) & set(checkpoint)
    mismatched = [k for k in shared if model_state[k].shape != checkpoint[k].shape]
    if mismatched:
        raise CheckpointMismatchError(f"shape mismatch for {sorted(mismatched)[:5]}")
    merged = dict(model_state) | {k: checkpoint[k] for k in shared}
    return merged, MergeReport(dropped=extra, initialised=missing)


def load_pretrained(model: Any, config: AuroraConfig) -> MergeReport:
    """Download the pinned checkpoint and load it through :func:`merge_checkpoint`."""
    from aurora.model.compat import _adapt_checkpoint_pretrained  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = hf_hub_download(
        repo_id=config.checkpoint_repo,
        filename=config.checkpoint_name,
        revision=config.checkpoint_revision,
    )
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint = _adapt_checkpoint_pretrained(PATCH_SIZE, checkpoint)
    merged, report = merge_checkpoint(model.state_dict(), checkpoint)
    model.load_state_dict(merged, strict=True)
    logger.info(
        "dropped %d checkpoint keys, %d new keys", len(report.dropped), len(report.initialised)
    )
    return report


@dataclass(frozen=True)
class PaddedGrid:
    """Grid padded to a multiple of the patch size, in Aurora's orientation.

    Aurora wants strictly decreasing latitudes and longitudes in ``[0, 360)``;
    the adapter flips the latitude axis and pads rows and columns at the end.
    """

    lat: torch.Tensor
    lon: torch.Tensor
    land: torch.Tensor
    n_lat: int
    n_lon: int

    @classmethod
    def from_grid(
        cls,
        lat: npt.NDArray[np.floating],
        lon: npt.NDArray[np.floating],
        sea: npt.NDArray[np.bool_],
    ) -> PaddedGrid:
        """Build from ascending ``lat``, ``lon`` in degrees east and the sea mask."""
        n_lat, n_lon = sea.shape
        pad_lat, pad_lon = (-n_lat) % PATCH_SIZE, (-n_lon) % PATCH_SIZE
        dlat, dlon = float(np.diff(lat).mean()), float(np.diff(lon).mean())
        lat_full = np.concatenate([lat, lat[-1] + dlat * np.arange(1, pad_lat + 1)])[::-1]
        lon_full = np.concatenate([lon, lon[-1] + dlon * np.arange(1, pad_lon + 1)]) % 360.0
        land = np.pad(~sea, ((0, pad_lat), (0, pad_lon)), constant_values=True)[::-1]
        return cls(
            torch.from_numpy(lat_full.copy()).float(),
            torch.from_numpy(lon_full.copy()).float(),
            torch.from_numpy(land.astype(np.float32).copy()),
            n_lat,
            n_lon,
        )

    def to_model(self, fields: FloatArray) -> torch.Tensor:
        """``(..., n_lat, n_lon)`` in ascending latitude to padded, flipped tensor."""
        pad = [(0, 0)] * (fields.ndim - 2) + [
            ((-self.n_lat) % PATCH_SIZE, 0),
            (0, (-self.n_lon) % PATCH_SIZE),
        ]
        return torch.from_numpy(np.pad(fields[..., ::-1, :], pad).copy())

    def from_model(self, fields: torch.Tensor) -> FloatArray:
        """Inverse of :meth:`to_model`."""
        array = fields.detach().cpu().numpy()[..., ::-1, :]
        return np.ascontiguousarray(array[..., : self.n_lat, : self.n_lon], dtype=np.float32)


def make_batch(history: FloatArray, init_dates: pd.DatetimeIndex, grid: PaddedGrid) -> Any:
    """Aurora ``Batch`` from the last two days of ``history`` ``(batch, days, lat, lon)``."""
    from aurora import Batch, Metadata  # noqa: PLC0415

    surf = grid.to_model(history[:, -HISTORY_STEPS:])
    return Batch(
        surf_vars={SST_VARIABLE: surf},
        static_vars={STATIC_VARIABLE: grid.land},
        atmos_vars={
            PLACEHOLDER_ATMOS: torch.zeros(surf.shape[0], HISTORY_STEPS, 1, *surf.shape[-2:])
        },
        metadata=Metadata(
            lat=grid.lat,
            lon=grid.lon,
            time=tuple(d.to_pydatetime() for d in init_dates),
            atmos_levels=(PLACEHOLDER_LEVEL_HPA,),
        ),
    )


@dataclass
class AuroraForecaster:
    """Autoregressive daily roll-out of a fine-tuned Aurora."""

    model: Any
    grid: PaddedGrid
    sea: npt.NDArray[np.bool_]
    max_lead: int
    device: torch.device
    name: str = f"aurora{EXPERIMENTAL_SUFFIX}"

    def predict(self, history: FloatArray, init_dates: pd.DatetimeIndex) -> FloatArray:
        """Forecast of shape ``(batch, max_lead, lat, lon)``, zero on land."""
        from aurora import rollout  # noqa: PLC0415

        self.model.eval()
        batch = make_batch(history, init_dates, self.grid).to(self.device)
        with torch.no_grad():
            steps = [
                self.grid.from_model(p.surf_vars[SST_VARIABLE][:, 0])
                for p in rollout(self.model, batch, self.max_lead)
            ]
        forecast = np.stack(steps, axis=1)
        return np.where(self.sea[None, None], forecast, 0.0).astype(np.float32)


@dataclass(frozen=True)
class AuroraTrainingData:
    """Anomaly cube, grid and training windows for one-step fine-tuning."""

    anomaly: FloatArray
    dates: pd.DatetimeIndex
    lat: npt.NDArray[np.floating]
    lon: npt.NDArray[np.floating]
    sea: npt.NDArray[np.bool_]
    train_starts: IndexArray
    scale: float
    max_lead: int


def fine_tune(
    data: AuroraTrainingData, config: AuroraConfig, rng: np.random.Generator
) -> AuroraForecaster:
    """One-step (24 h) fine-tuning on randomly drawn training windows.

    With ``use_lora`` only LoRA weights and the new variable's embedding and head
    are trained; otherwise every parameter is trained.
    """
    device = torch.device(config.device)
    model = build_aurora(config, data.scale)
    if config.size == "pretrained":
        load_pretrained(model, config)
    for name, parameter in model.named_parameters():
        parameter.requires_grad = not config.use_lora or "lora" in name or SST_VARIABLE in name
    model.to(device).train()
    grid = PaddedGrid.from_grid(data.lat, data.lon, data.sea)
    sea_weight = grid.to_model(data.sea.astype(np.float32)).to(device)
    optimiser = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=config.learning_rate
    )
    for step in range(config.train_steps):
        starts = rng.choice(data.train_starts, size=config.batch_size)
        history, targets = gather_windows(data.anomaly, starts, HISTORY_STEPS, 1)
        prediction = model(make_batch(history, data.dates[starts], grid).to(device)).surf_vars[
            SST_VARIABLE
        ][:, 0]
        target = grid.to_model(targets[:, 0]).to(device)
        loss = (((prediction - target) / data.scale) ** 2 * sea_weight).sum() / (
            sea_weight.sum() * len(starts)
        )
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        logger.info("aurora step %d loss %.4f", step + 1, float(loss.detach()))
    return AuroraForecaster(model, grid, data.sea, data.max_lead, device)
