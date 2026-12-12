"""Figures generated from the result files into ``docs/figures`` or the run directory."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from canary_mhw.config import EXPERIMENTAL_SUFFIX, ExperimentConfig
from canary_mhw.pipeline import output_path, read_result
from canary_mhw.regions import region_masks
from canary_mhw.store import grid_of, open_store

logger = logging.getLogger(__name__)

SERIES_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
TEXT_SECONDARY = "#666666"
EVENT_SHADE = "#f47230"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "single_hue_blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)
DPI = 150
SKILL_TITLE = (
    "Test-year RMSE by lead: heatwave days (solid), normal days (dashed), 95% block-bootstrap bands"
)


def _style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": TEXT_SECONDARY,
            "axes.labelcolor": "#191919",
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.6,
            "lines.linewidth": 2.0,
            "font.size": 9,
        }
    )


def _save(figure: Figure, directory: Path, name: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    figure.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(figure)
    logger.info("wrote %s", path)
    return path


def regions_map(config: ExperimentConfig, directory: Path) -> Path:
    """Sea mask with every configured region shaded, to check the sub-region bounds."""
    grid = grid_of(open_store(config.data.store))
    masks = region_masks(config.regions, grid)
    figure, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.pcolormesh(
        grid.lon,
        grid.lat,
        np.where(grid.sea, np.nan, 1.0),
        cmap="Greys",
        vmin=0,
        vmax=2,
        shading="nearest",
    )
    handles = []
    for colour, (name, mask) in zip(SERIES_COLOURS, masks.items(), strict=False):
        ax.contour(
            grid.lon, grid.lat, mask.astype(float), levels=[0.5], colors=[colour], linewidths=2.0
        )
        handles.append(Line2D([], [], color=colour, label=name))
    ax.legend(handles=handles, loc="lower left", frameon=False)
    ax.set(
        xlabel="longitude (deg E)",
        ylabel="latitude (deg N)",
        title="Regions on the native grid; land in grey",
    )
    ax.set_aspect("equal")
    ax.grid(False)
    return _save(figure, directory, "regions.png")


def decade_figure(config: ExperimentConfig, directory: Path) -> Path:
    """Heatwave days and events per year in each decade, one bar group per decade."""
    decades = read_result(config, "mhw_decades.csv")
    labels = list(dict.fromkeys(decades["decade"]))
    regions = list(dict.fromkeys(decades["region"]))
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True)
    width = 0.8 / len(regions)
    x = np.arange(len(labels))
    for k, (colour, region) in enumerate(zip(SERIES_COLOURS, regions, strict=False)):
        rows = decades[decades["region"] == region].set_index("decade").reindex(labels)
        for ax, column in zip(axes, ("heatwave_days_per_year", "events_per_year"), strict=True):
            ax.bar(
                x + (k - (len(regions) - 1) / 2) * width,
                rows[column],
                width * 0.92,
                color=colour,
                label=region,
            )
    partial = decades.drop_duplicates("decade").set_index("decade").reindex(labels)["partial"]
    tick_labels = [f"{label}\n(partial)" if bool(partial[label]) else label for label in labels]
    for ax, title in zip(
        axes, ("Heatwave days per year", "Events per year (by start)"), strict=True
    ):
        ax.set_xticks(x, tick_labels)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False)
    figure.suptitle("Marine heatwaves of the area-mean SST, by decade", x=0.01, ha="left")
    return _save(figure, directory, "decades.png")


def _event_year_series(ax: Axes, daily: pd.DataFrame, title: str) -> None:
    in_event = daily["in_event"].astype(bool) & (daily["sst"] > daily["threshold"])
    ax.fill_between(
        daily["date"],
        daily["threshold"],
        daily["sst"],
        where=in_event,
        color=EVENT_SHADE,
        alpha=0.45,
        linewidth=0,
        label="heatwave",
    )
    ax.plot(daily["date"], daily["sst"], color="#191919", linewidth=1.2, label="SST")
    ax.plot(daily["date"], daily["clim_mean"], color=SERIES_COLOURS[0], label="climatology")
    ax.plot(
        daily["date"],
        daily["threshold"],
        color=SERIES_COLOURS[0],
        linestyle="--",
        linewidth=1.2,
        label="90th percentile",
    )
    ax.set_title(title, loc="left")


def _extent_panel(ax: Axes, extent: pd.DataFrame, names: list[str]) -> None:
    for colour, name in zip(SERIES_COLOURS, names, strict=False):
        ax.plot(extent["date"], extent[name], color=colour, label=name)
    ax.set(title="Fraction of cells in a heatwave", ylim=(0, 1))
    ax.tick_params(axis="x", labelrotation=45)
    ax.legend(frameon=False, fontsize=7)


def _footprint_panel(figure: Figure, ax: Axes, cells: xr.Dataset, year: int) -> None:
    days = cells["event_year_heatwave_days"]
    mesh = ax.pcolormesh(
        days["longitude"], days["latitude"], days, cmap=SEQUENTIAL, shading="nearest"
    )
    figure.colorbar(mesh, ax=ax, shrink=0.7, label=f"heatwave days in {year}")
    ax.set(title=f"Per-cell heatwave days, {year}", xlabel="longitude", ylabel="latitude")
    ax.set_aspect("equal")
    ax.grid(False)


def event_figure(config: ExperimentConfig, directory: Path) -> Path:
    """Event-year SST against climatology and threshold per region, plus extent and footprint."""
    year = config.event_year
    names = [r.name for r in config.regions]
    extent = read_result(config, f"mhw_extent_{year}.csv", ("date",))
    figure = plt.figure(figsize=(10, 2.3 * len(names) + 0.5))
    grid = figure.add_gridspec(len(names), 2, width_ratios=(2.2, 1))
    for i, name in enumerate(names):
        daily = read_result(config, f"mhw_daily_{name}.csv", ("date",))
        ax = figure.add_subplot(grid[i, 0])
        title = f"{name}: area-mean SST (degC); peak extent {extent[name].max():.0%} of cells"
        _event_year_series(ax, daily[daily["date"].dt.year == year], title)
        if i == 0:
            ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8)
    _extent_panel(figure.add_subplot(grid[-1, 1]), extent, names)
    map_slot = grid[:-1, 1] if len(names) > 1 else grid[0, 1]
    cells = xr.open_dataset(output_path(config, "mhw_cells.nc"))
    _footprint_panel(figure, figure.add_subplot(map_slot), cells, year)
    figure.tight_layout()
    return _save(figure, directory, f"event_{year}.png")


def _skill_panel(ax: Axes, skill: pd.DataFrame, models: list[str]) -> None:
    for colour, model in zip(SERIES_COLOURS, models, strict=False):
        for regime, style in (("heatwave", "-"), ("normal", "--")):
            rows = skill[(skill["model"] == model) & (skill["regime"] == regime)]
            if rows.empty:
                continue
            ax.plot(
                rows["lead_days"], rows["rmse_c"], style, color=colour, label=f"{model}, {regime}"
            )
            ax.fill_between(
                rows["lead_days"],
                rows["rmse_c_ci_low"],
                rows["rmse_c_ci_high"],
                color=colour,
                alpha=0.12,
                linewidth=0,
            )


def _skill_figure(skill: pd.DataFrame, title: str, directory: Path, name: str) -> Path:
    regions = list(dict.fromkeys(skill["region"]))
    models = list(dict.fromkeys(skill["model"]))
    figure, axes = plt.subplots(
        1, len(regions), figsize=(3.6 * len(regions), 3.3), sharey=True, squeeze=False
    )
    for ax, region in zip(axes[0], regions, strict=True):
        _skill_panel(ax, skill[skill["region"] == region], models)
        ax.set(title=region, xlabel="lead (days)")
    axes[0][0].set_ylabel("RMSE of SST anomaly (degC)")
    axes[0][-1].legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    figure.suptitle(title, x=0.01, y=0.98, ha="left", va="bottom")
    return _save(figure, directory, name)


def _is_experimental(skill: pd.DataFrame) -> pd.Series:
    return skill["model"].str.endswith(EXPERIMENTAL_SUFFIX)


def skill_figure(config: ExperimentConfig, directory: Path) -> Path:
    """RMSE against lead per headline model and region; experimental models are left out."""
    skill = read_result(config, "forecast_skill.csv")
    return _skill_figure(
        skill[~_is_experimental(skill)], SKILL_TITLE, directory, "skill_vs_lead.png"
    )


def experimental_skill_figure(config: ExperimentConfig, directory: Path) -> Path:
    """RMSE against lead including the experimental Aurora rows, titled as experimental.

    Raises
    ------
    ValueError
        If the skill table holds no experimental rows.
    """
    skill = read_result(config, "forecast_skill.csv")
    if not _is_experimental(skill).any():
        raise ValueError("forecast_skill.csv has no experimental rows; run aurora-experiment")
    title = f"Experimental, not part of the headline: {config.forecast.aurora.description}.\n"
    return _skill_figure(
        skill, title + SKILL_TITLE, directory, f"skill_vs_lead_aurora{EXPERIMENTAL_SUFFIX}.png"
    )


def run_figures(config: ExperimentConfig, directory: Path) -> list[Path]:
    """Every headline figure from the result files of ``config``."""
    _style()
    return [
        regions_map(config, directory),
        decade_figure(config, directory),
        event_figure(config, directory),
        skill_figure(config, directory),
    ]
