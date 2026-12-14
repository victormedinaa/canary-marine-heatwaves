from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from canary_mhw.config import BoxRegion, ExperimentConfig, load_config
from canary_mhw.regions import (
    BoxSelector,
    CoastalBandSelector,
    DifferenceSelector,
    Grid,
    largest_land_component,
    region_masks,
)
from canary_mhw.store import grid_of, open_store

from .conftest import CONFIG_DIR

REAL_CONFIG = CONFIG_DIR / "canary.yaml"
REPO_ROOT = CONFIG_DIR.parent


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


@given(
    lon_min=st.floats(-20.0, -12.0),
    width=st.floats(0.5, 8.0),
    lat_min=st.floats(20.0, 28.0),
    height=st.floats(0.5, 8.0),
)
def test_box_minus_band_is_disjoint_and_partitions_the_box(
    lon_min: float, width: float, lat_min: float, height: float
) -> None:
    grid = grid_with_island()
    box = BoxSelector("box", lon_min, lon_min + width, lat_min, lat_min + height)
    band = CoastalBandSelector("band", 120.0, 21.0, 29.0)
    islands = DifferenceSelector("islands", box, (band,)).mask(grid)
    band_mask = band.mask(grid)
    box_mask = box.mask(grid)
    assert not (islands & band_mask).any()
    assert np.array_equal(islands | (box_mask & band_mask), box_mask)


def unclipped_islands(config: ExperimentConfig) -> BoxSelector:
    region = next(r for r in config.regions if r.name == "canary_islands")
    assert isinstance(region, BoxRegion)
    b = region.bbox
    return BoxSelector("unclipped", b.lon_min, b.lon_max, b.lat_min, b.lat_max)


def assert_islands_and_upwelling_partition(config: ExperimentConfig, grid: Grid) -> None:
    masks = region_masks(config.regions, grid)
    islands, upwelling, box = masks["canary_islands"], masks["upwelling"], masks["canary_box"]
    island_box = unclipped_islands(config).mask(grid)
    assert not (islands & upwelling).any()
    assert np.array_equal(islands | (island_box & upwelling), island_box)
    assert not ((islands | upwelling) & ~box).any()


def test_shipped_regions_are_disjoint_on_a_synthetic_grid() -> None:
    config = load_config(REAL_CONFIG)
    lat = np.arange(19.575, 34.525, 0.25)
    lon = np.arange(-20.95, -5.975, 0.25)
    sea = np.ones((lat.size, lon.size), dtype=bool)
    sea[:, lon > -13.5] = False
    sea[np.ix_((lat > 28.0) & (lat < 28.6), (lon > -16.8) & (lon < -16.2))] = False
    grid = Grid(lat=lat, lon=lon, sea=sea)
    band = region_masks(config.regions, grid)["upwelling"]
    assert (unclipped_islands(config).mask(grid) & band).any()
    assert_islands_and_upwelling_partition(config, grid)


@pytest.mark.skipif(
    not (REPO_ROOT / "data/processed/canary/sst.zarr").exists(),
    reason="the real native store is not built locally",
)
@pytest.mark.parametrize("store_field", ["store", "coarse_store"])
def test_shipped_regions_are_disjoint_on_the_real_grid(store_field: str) -> None:
    config = load_config(REAL_CONFIG)
    grid = grid_of(open_store(REPO_ROOT / getattr(config.data, store_field)))
    assert_islands_and_upwelling_partition(config, grid)


def test_exclusion_of_an_unknown_region_is_rejected() -> None:
    raw = load_config(REAL_CONFIG).model_dump()
    raw["regions"][1]["exclude"] = ("coast",)
    with pytest.raises(ValueError, match="unknown region 'coast'"):
        ExperimentConfig.model_validate(raw)


def test_nested_exclusion_is_rejected() -> None:
    raw = load_config(REAL_CONFIG).model_dump()
    raw["regions"][0]["exclude"] = ("canary_islands",)
    with pytest.raises(ValueError, match="has exclusions itself"):
        ExperimentConfig.model_validate(raw)
