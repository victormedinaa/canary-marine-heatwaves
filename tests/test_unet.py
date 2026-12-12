from __future__ import annotations

import pytest
import torch

from canary_mhw.forecast.unet import UNet


@pytest.mark.parametrize(("height", "width"), [(12, 12), (13, 17), (60, 60)])
def test_output_shape_matches_input_grid(height: int, width: int) -> None:
    network = UNet(in_channels=6, out_channels=10, base_channels=4, depth=2)
    out = network(torch.zeros(2, 6, height, width))
    assert out.shape == (2, 10, height, width)


def test_gradients_reach_every_parameter() -> None:
    torch.manual_seed(0)
    network = UNet(in_channels=3, out_channels=2, base_channels=4, depth=2)
    network(torch.randn(2, 3, 16, 16)).pow(2).mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in network.parameters())


def test_overfits_a_tiny_batch() -> None:
    torch.manual_seed(0)
    network = UNet(in_channels=2, out_channels=1, base_channels=8, depth=1)
    x, y = torch.randn(4, 2, 8, 8), torch.randn(4, 1, 8, 8)
    optimiser = torch.optim.Adam(network.parameters(), lr=1e-2)
    first = None
    for _ in range(200):
        loss = (network(x) - y).pow(2).mean()
        first = first if first is not None else float(loss.detach())
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    assert float(loss.detach()) < 0.1 * first
