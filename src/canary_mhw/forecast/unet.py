"""A small U-Net that maps recent anomalies to anomalies at every lead at once."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch import nn
from torch.nn import functional

FloatArray = npt.NDArray[np.float32]
DAYS_PER_YEAR = 365.25
EXTRA_CHANNELS = 3


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.GroupNorm(1, out_channels),
        nn.GELU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.GroupNorm(1, out_channels),
        nn.GELU(),
    )


class UNet(nn.Module):
    """Encoder-decoder with skip connections.

    Input ``(batch, in_channels, H, W)``; output ``(batch, out_channels, H, W)``.
    ``H`` and ``W`` are padded internally to a multiple of ``2 ** depth``.
    """

    def __init__(self, in_channels: int, out_channels: int, base_channels: int, depth: int) -> None:
        super().__init__()
        widths = [base_channels * 2**level for level in range(depth + 1)]
        self.depth = depth
        self.down = nn.ModuleList([_conv_block(in_channels, widths[0])])
        self.down.extend(_conv_block(widths[i], widths[i + 1]) for i in range(depth))
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], kernel_size=2, stride=2)
            for i in reversed(range(depth))
        )
        self.merge = nn.ModuleList(
            _conv_block(2 * widths[i], widths[i]) for i in reversed(range(depth))
        )
        self.head = nn.Conv2d(widths[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, in_channels, H, W)`` to ``(batch, out_channels, H, W)``."""
        height, width = x.shape[-2:]
        multiple = 2**self.depth
        pad_h, pad_w = (-height) % multiple, (-width) % multiple
        h = functional.pad(x, (0, pad_w, 0, pad_h))
        skips = []
        for level, block in enumerate(self.down):
            h = block(h if level == 0 else functional.max_pool2d(h, 2))
            skips.append(h)
        for upsample, merge, skip in zip(self.up, self.merge, reversed(skips[:-1]), strict=True):
            h = merge(torch.cat([upsample(h), skip], dim=1))
        out: torch.Tensor = self.head(h)
        return out[..., :height, :width]


def seasonal_channels(init_dates: pd.DatetimeIndex, shape: tuple[int, int]) -> FloatArray:
    """Sine and cosine of the day of year, broadcast to ``(batch, 2, *shape)``."""
    angle = 2 * math.pi * np.asarray(init_dates.day_of_year, dtype=np.float32) / DAYS_PER_YEAR
    phases = np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)
    return np.broadcast_to(phases[:, :, None, None], (len(init_dates), 2, *shape)).copy()


def network_inputs(
    history: FloatArray, init_dates: pd.DatetimeIndex, sea: npt.NDArray[np.bool_], scale: float
) -> torch.Tensor:
    """Scaled history, sea mask and seasonal phase stacked as channels."""
    batch = history.shape[0]
    mask = np.broadcast_to(sea.astype(np.float32), (batch, 1, *sea.shape))
    stacked = np.concatenate(
        [history / scale, mask, seasonal_channels(init_dates, sea.shape)], axis=1
    )
    return torch.from_numpy(np.ascontiguousarray(stacked, dtype=np.float32))


@dataclass
class UNetForecaster:
    """Wraps a trained :class:`UNet` behind the forecaster interface."""

    network: UNet
    sea: npt.NDArray[np.bool_]
    scale: float
    device: torch.device
    name: str = "unet"

    def predict(self, history: FloatArray, init_dates: pd.DatetimeIndex) -> FloatArray:
        """Forecast of shape ``(batch, max_lead, lat, lon)``, zero on land."""
        self.network.eval()
        with torch.no_grad():
            inputs = network_inputs(history, init_dates, self.sea, self.scale).to(self.device)
            out = self.network(inputs).cpu().numpy() * self.scale
        return np.where(self.sea[None, None], out, 0.0).astype(np.float32)
