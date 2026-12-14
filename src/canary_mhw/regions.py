"""Sub-region masks on a regular latitude-longitude grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt
from scipy import ndimage

from canary_mhw.config import BoxRegion, CoastalBandRegion, RegionConfig, exclusions

KM_PER_DEGREE_LATITUDE = 111.2
BoolGrid = npt.NDArray[np.bool_]
FloatVector = npt.NDArray[np.floating]


@dataclass(frozen=True)
class Grid:
    """Cell-centre coordinates in degrees and the sea mask, shape ``(n_lat, n_lon)``."""

    lat: FloatVector
    lon: FloatVector
    sea: BoolGrid

    def __post_init__(self) -> None:
        if self.sea.shape != (self.lat.size, self.lon.size):
            raise ValueError(
                f"sea mask {self.sea.shape} does not match {self.lat.size}x{self.lon.size}"
            )


class RegionSelector(Protocol):
    """Selects the sea cells of a named region."""

    @property
    def name(self) -> str:
        """Region name used in result files."""
        ...

    def mask(self, grid: Grid) -> BoolGrid:
        """Boolean mask of shape ``(n_lat, n_lon)``, False on land."""
        ...


@dataclass(frozen=True)
class BoxSelector:
    """Sea cells whose centres fall inside a longitude-latitude box."""

    name: str
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float

    def mask(self, grid: Grid) -> BoolGrid:
        """Boolean mask of shape ``(n_lat, n_lon)``, False on land."""
        lat_ok = (grid.lat >= self.lat_min) & (grid.lat <= self.lat_max)
        lon_ok = (grid.lon >= self.lon_min) & (grid.lon <= self.lon_max)
        return np.asarray(lat_ok[:, None] & lon_ok[None, :] & grid.sea)


@dataclass(frozen=True)
class CoastalBandSelector:
    """Sea cells within ``width_km`` of the largest land component, between two latitudes.

    Distances use a local equirectangular approximation at the mean latitude of
    the grid, which is within about 3 percent over the 15-degree Canary box.
    """

    name: str
    width_km: float
    lat_min: float
    lat_max: float

    def mask(self, grid: Grid) -> BoolGrid:
        """Boolean mask of shape ``(n_lat, n_lon)``, False on land.

        Raises
        ------
        ValueError
            If the grid has no land.
        """
        continent = largest_land_component(~grid.sea)
        dy = abs(float(np.diff(grid.lat).mean())) * KM_PER_DEGREE_LATITUDE
        dx = abs(float(np.diff(grid.lon).mean())) * KM_PER_DEGREE_LATITUDE
        dx *= float(np.cos(np.deg2rad(grid.lat.mean())))
        distance = ndimage.distance_transform_edt(~continent, sampling=(dy, dx))
        lat_ok = (grid.lat >= self.lat_min) & (grid.lat <= self.lat_max)
        return np.asarray((distance <= self.width_km) & grid.sea & lat_ok[:, None])


@dataclass(frozen=True)
class DifferenceSelector:
    """Sea cells of ``base`` that none of the ``excluded`` selectors contains.

    Keeps sub-regions disjoint: the Canary Islands box minus the upwelling band
    has no cell in common with the band, so the two catalogues never share a cell.
    """

    name: str
    base: RegionSelector
    excluded: tuple[RegionSelector, ...]

    def mask(self, grid: Grid) -> BoolGrid:
        """Boolean mask of shape ``(n_lat, n_lon)``, False on land."""
        kept = self.base.mask(grid).copy()
        for selector in self.excluded:
            kept &= ~selector.mask(grid)
        return kept


def largest_land_component(land: BoolGrid) -> BoolGrid:
    """The largest 8-connected land component."""
    labels, count = ndimage.label(land, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        raise ValueError("the grid has no land cells, so no coast can be defined")
    sizes = np.bincount(labels.ravel())[1:]
    return np.asarray(labels == int(np.argmax(sizes)) + 1)


def build_selector(region: RegionConfig) -> RegionSelector:
    """Construct the selector for a configured region, ignoring its exclusions."""
    if isinstance(region, BoxRegion):
        box = region.bbox
        return BoxSelector(region.name, box.lon_min, box.lon_max, box.lat_min, box.lat_max)
    if isinstance(region, CoastalBandRegion):
        return CoastalBandSelector(region.name, region.width_km, region.lat_min, region.lat_max)
    raise TypeError(f"unsupported region config: {type(region).__name__}")


def build_selectors(regions: tuple[RegionConfig, ...]) -> dict[str, RegionSelector]:
    """Selector per region name, with each region's ``exclude`` list subtracted.

    Raises
    ------
    KeyError
        If a region excludes a name that is not configured.
    """
    plain = {r.name: build_selector(r) for r in regions}
    selectors: dict[str, RegionSelector] = {}
    for region in regions:
        excluded = tuple(plain[name] for name in exclusions(region))
        base = plain[region.name]
        selectors[region.name] = (
            DifferenceSelector(region.name, base, excluded) if excluded else base
        )
    return selectors


def region_masks(regions: tuple[RegionConfig, ...], grid: Grid) -> dict[str, BoolGrid]:
    """Mask per region name; raises if a region contains no sea cell."""
    masks = {name: s.mask(grid) for name, s in build_selectors(regions).items()}
    empty = [name for name, mask in masks.items() if not mask.any()]
    if empty:
        raise ValueError(f"regions without sea cells on this grid: {empty}")
    return masks


def area_weights(grid: Grid) -> npt.NDArray[np.float64]:
    """Cosine-latitude weights broadcast to ``(n_lat, n_lon)``, zero on land."""
    weights = np.cos(np.deg2rad(grid.lat))[:, None] * np.ones((1, grid.lon.size))
    return np.where(grid.sea, weights, 0.0)
