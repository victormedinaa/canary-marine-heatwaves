"""Composition root: each stage reads its inputs, runs one analysis and writes results."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from canary_mhw.case_study import year_event_summary
from canary_mhw.catalogue import detect_series, regional_mean_series
from canary_mhw.cells import daily_extent, detect_cells
from canary_mhw.config import ExperimentConfig
from canary_mhw.provenance import attribution_lines, write_csv, write_manifest
from canary_mhw.rawfiles import build_raw_source
from canary_mhw.regions import Grid, area_weights, region_masks
from canary_mhw.store import coarsen_sst, dates_of, grid_of, open_store, prepare_stores
from canary_mhw.trends import (
    annual_metrics,
    decade_bins,
    decade_statistics,
    theil_sen_trend,
)

logger = logging.getLogger(__name__)

TREND_METRICS = ("events", "heatwave_days", "intensity_mean", "intensity_max")


def output_path(config: ExperimentConfig, name: str) -> Path:
    """Path of a named result file in the run's output directory."""
    return config.output_dir / name


def read_result(config: ExperimentConfig, name: str, dates: tuple[str, ...] = ()) -> pd.DataFrame:
    """Read a CSV written by :func:`canary_mhw.provenance.write_csv`.

    Raises
    ------
    FileNotFoundError
        Naming the stage that writes the missing file.
    """
    path = output_path(config, name)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the stage that writes it first")
    return pd.read_csv(path, comment="#", parse_dates=list(dates))


def run_prepare(config: ExperimentConfig) -> None:
    """Build the native and coarse analysis stores from the raw files."""
    prepare_stores(build_raw_source(config), config.data, config.forecast.coarsen)
    write_manifest(config, "prepare", {"store": str(config.data.store)})


def run_detection(config: ExperimentConfig) -> None:
    """Regional catalogues, per-cell summaries and the daily extent in the event year."""
    store = open_store(config.data.store)
    grid = grid_of(store)
    masks = region_masks(config.regions, grid)
    series = regional_mean_series(store["sst"], grid, masks)
    for name in masks:
        record = detect_series(name, series[name], config.detection)
        write_csv(record.daily, output_path(config, f"mhw_daily_{name}.csv"), config)
        write_csv(record.events, output_path(config, f"mhw_events_{name}.csv"), config)
        logger.info("%s: %d events", name, len(record.events))
    _run_cell_detection(config, store)
    write_manifest(config, "detect", {"regions": list(masks)})


def _run_cell_detection(config: ExperimentConfig, store: xr.Dataset) -> None:
    factor = config.detection.map_coarsen
    if factor > 1:
        store = coarsen_sst(store["sst"], store["sea"], factor)
    grid = grid_of(store)
    cells = detect_cells(
        store["sst"], grid.sea, config.detection, config.event_year, config.data.spatial_chunk
    )
    masks = region_masks(config.regions, grid)
    extent = daily_extent(cells["event_year_in_event"], masks)
    write_csv(extent, output_path(config, f"mhw_extent_{config.event_year}.csv"), config)
    summary = cell_summary(cells, config)
    encoding = {name: {"zlib": True, "complevel": 4} for name in summary.data_vars}
    summary.to_netcdf(output_path(config, "mhw_cells.nc"), encoding=encoding)


def cell_summary(cells: xr.Dataset, config: ExperimentConfig) -> xr.Dataset:
    """Per-cell events and heatwave days per decade, and the event-year footprint."""
    years = cells["year"].to_numpy()
    bins = decade_bins(
        int(years[0]), int(years[-1]), config.trends.decade_start, config.trends.decade_length_years
    )
    labels = [b.label for b in bins]
    per_decade = {
        name: xr.concat(
            [cells[name].sel(year=slice(b.first, b.last)).sum("year", min_count=1) for b in bins],
            dim=pd.Index(labels, name="decade"),
        )
        for name in ("events", "heatwave_days")
    }
    in_event = cells["event_year_in_event"]
    sea = cells["events"].notnull().any("year")
    summary = xr.Dataset(
        {
            "events_per_decade": per_decade["events"],
            "heatwave_days_per_decade": per_decade["heatwave_days"],
            "event_year_heatwave_days": in_event.sum("time").where(sea),
            "event_year_max_anomaly_c": cells["event_year_anomaly"].where(in_event).max("time"),
        }
    )
    summary.attrs = {
        "event_year": config.event_year,
        "attribution": " ".join(attribution_lines(config)),
    }
    return summary


def run_trends(config: ExperimentConfig) -> None:
    """Annual metrics, per-decade statistics and Theil-Sen trends per region."""
    rng = np.random.default_rng(config.trends.seed)
    decades, trends, annual_all = [], [], []
    for region in config.regions:
        daily = read_result(config, f"mhw_daily_{region.name}.csv", ("date",))
        events = read_result(config, f"mhw_events_{region.name}.csv", ("start", "end", "peak"))
        annual = annual_metrics(daily, events)
        years = annual["year"].to_numpy()
        bins = decade_bins(
            int(years[0]),
            int(years[-1]),
            config.trends.decade_start,
            config.trends.decade_length_years,
        )
        decades.append(decade_statistics(annual, events, bins).assign(region=region.name))
        annual_all.append(annual.assign(region=region.name))
        for metric in TREND_METRICS:
            trend = theil_sen_trend(
                years,
                annual[metric].to_numpy(dtype=float),
                metric,
                config.trends,
                rng,
            )
            trends.append({"region": region.name} | dataclasses.asdict(trend))
    write_csv(pd.concat(annual_all), output_path(config, "mhw_annual.csv"), config)
    write_csv(pd.concat(decades), output_path(config, "mhw_decades.csv"), config)
    write_csv(pd.DataFrame(trends), output_path(config, "mhw_trends.csv"), config)
    write_manifest(config, "trends", {})


def run_case_study(config: ExperimentConfig) -> None:
    """Summary of the event-year heatwave in every region."""
    extent = read_result(config, f"mhw_extent_{config.event_year}.csv", ("date",))
    rows = []
    for region in config.regions:
        events = read_result(config, f"mhw_events_{region.name}.csv", ("start", "end", "peak"))
        rows.append(year_event_summary(region.name, events, extent, config.event_year))
    write_csv(pd.DataFrame(rows), output_path(config, f"event_{config.event_year}.csv"), config)
    write_manifest(config, "case_study", {})


@dataclasses.dataclass(frozen=True)
class CoarseInputs:
    """Coarse-grid SST, its grid, dates, whole-sea weights and per-region weights."""

    sst: np.ndarray
    grid: Grid
    dates: pd.DatetimeIndex
    sea_weights: np.ndarray
    region_weights: dict[str, np.ndarray]


def coarse_inputs(config: ExperimentConfig) -> CoarseInputs:
    """Load the coarse store and the cosine-latitude weights used for training and scoring."""
    store = open_store(config.data.coarse_store)
    grid = grid_of(store)
    base = area_weights(grid)
    masks = region_masks(config.regions, grid)
    return CoarseInputs(
        sst=store["sst"].to_numpy().astype(np.float32),
        grid=grid,
        dates=dates_of(store),
        sea_weights=base,
        region_weights={name: np.where(mask, base, 0.0) for name, mask in masks.items()},
    )
