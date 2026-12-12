from __future__ import annotations

import numpy as np

from canary_mhw.regions import BoxSelector, CoastalBandSelector, Grid, largest_land_component


def grid_with_island() -> Grid:
    lat = np.linspace(20.0, 30.0, 41)
    lon = np.linspace(-20.0, -10.0, 41)
    sea = np.ones((41, 41), dtype=bool)
    sea[:, 36:] = False
    sea[20, 10] = False
    return Grid(lat=lat, lon=lon, sea=sea)


def test_box_excludes_land() -> None:
    grid = grid_with_island()
    mask = BoxSelector("all", -20.0, -10.0, 20.0, 30.0).mask(grid)
    assert mask.sum() == grid.sea.sum()


def test_coastal_band_follows_the_continent_not_islands() -> None:
    grid = grid_with_island()
    assert largest_land_component(~grid.sea)[:, 36:].all()
    band = CoastalBandSelector("band", 60.0, 20.0, 30.0).mask(grid)
    assert band[:, 34:36].all()
    assert not band[:, :30].any()
    assert not band[~grid.sea].any()
