"""Validated experiment configuration loaded from YAML."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

EXPERIMENTAL_MODELS = frozenset({"aurora"})
EXPERIMENTAL_SUFFIX = "_experimental"


class FrozenModel(BaseModel):
    """Base for immutable configuration sections that reject unknown keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class BoundingBox(FrozenModel):
    """Longitude and latitude bounds in degrees east and north, inclusive."""

    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float

    @model_validator(mode="after")
    def _ordered(self) -> BoundingBox:
        if self.lon_min >= self.lon_max or self.lat_min >= self.lat_max:
            raise ValueError(f"bounding box is empty or inverted: {self}")
        return self


class YearRange(FrozenModel):
    """Whole calendar years, both ends inclusive."""

    first: int
    last: int

    @model_validator(mode="after")
    def _ordered(self) -> YearRange:
        if self.first > self.last:
            raise ValueError(f"year range is inverted: {self.first} > {self.last}")
        return self

    def years(self) -> list[int]:
        """Every year in the range."""
        return list(range(self.first, self.last + 1))

    def __contains__(self, year: object) -> bool:
        return isinstance(year, int) and self.first <= year <= self.last


class DataConfig(FrozenModel):
    """Where the SST comes from and where it is stored.

    The defaults describe the Copernicus Marine product verified on 2026-12-12
    (see ``docs/decisions.md``).
    """

    product_id: str = "SST_GLO_SST_L4_REP_OBSERVATIONS_010_024"
    product_title: str = "ESA SST CCI and C3S reprocessed sea surface temperature analyses"
    product_doi: str = "10.48670/moi-00169"
    dataset_id: str = "ESACCI-GLO-SST-L4-REP-OBS-SST"
    dataset_version: str = "202603"
    sst_variable: str = "analysed_sst"
    mask_variable: str = "mask"
    mask_date: date = date(2000, 1, 1)
    bbox: BoundingBox
    period: YearRange
    raw_dir: Path
    store: Path
    coarse_store: Path
    spatial_chunk: int = Field(default=50, gt=0)


class SyntheticConfig(FrozenModel):
    """Size and seed of the synthetic dataset that mimics the product schema."""

    n_lat: int = Field(gt=4)
    n_lon: int = Field(gt=4)
    seed: int = 0
    trend_c_per_decade: float = 0.2
    injected_event_year: int = 2023
    injected_event_peak_c: float = 2.5


class SampleConfig(FrozenModel):
    """A committed real-data subset cut from the raw files of another config.

    The subset is the ``data`` box and period of the sample config, block-averaged
    by ``coarsen`` in both directions. Its SHA-256 sits next to it in
    ``<file>.sha256``.
    """

    file: Path
    source_config: Path
    coarsen: int = Field(gt=0)

    @property
    def checksum_file(self) -> Path:
        """Path of the ``sha256sum``-format checksum of ``file``."""
        return self.file.with_name(f"{self.file.name}.sha256")


class BoxRegion(FrozenModel):
    """Sea cells inside a longitude-latitude box, minus the cells of any ``exclude`` region.

    ``exclude`` names other configured regions whose cells are removed from the
    box, so that two sub-regions never share a cell.
    """

    kind: Literal["box"] = "box"
    name: str
    bbox: BoundingBox
    exclude: tuple[str, ...] = ()


class CoastalBandRegion(FrozenModel):
    """Sea cells within ``width_km`` of the largest connected land mass.

    The largest land component is the African continent in the Canary box, so
    island coastlines do not count as coast for this band.
    """

    kind: Literal["coastal_band"] = "coastal_band"
    name: str
    width_km: float = Field(gt=0)
    lat_min: float
    lat_max: float


RegionConfig = Annotated[BoxRegion | CoastalBandRegion, Field(discriminator="kind")]


class DetectionConfig(FrozenModel):
    """Marine-heatwave definition of Hobday et al. (2016)."""

    baseline: YearRange
    window_half_width_days: int = Field(default=5, ge=0)
    smoothing_width_days: int = Field(default=31, gt=0)
    percentile: float = Field(default=90.0, gt=0, lt=100)
    min_duration_days: int = Field(default=5, gt=0)
    max_gap_days: int = Field(default=2, ge=0)
    map_coarsen: int = Field(default=1, gt=0)

    @model_validator(mode="after")
    def _odd_smoothing(self) -> DetectionConfig:
        if self.smoothing_width_days % 2 == 0:
            raise ValueError("smoothing_width_days must be odd so the window is centred")
        return self


class TrendConfig(FrozenModel):
    """Decade bins and the block bootstrap used for trend confidence intervals."""

    decade_start: int = 1982
    decade_length_years: int = Field(default=10, gt=0)
    bootstrap_block_years: int = Field(default=3, gt=0)
    bootstrap_samples: int = Field(default=2000, gt=0)
    seed: int = 0


class SplitConfig(FrozenModel):
    """Whole-year forecast splits; they must not overlap."""

    train: YearRange
    validation: YearRange
    test: YearRange

    @model_validator(mode="after")
    def _disjoint(self) -> SplitConfig:
        sets = [set(r.years()) for r in (self.train, self.validation, self.test)]
        if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
            raise ValueError("train, validation and test years overlap")
        return self


class UNetConfig(FrozenModel):
    """Size and optimisation settings of the small U-Net forecaster."""

    base_channels: int = Field(default=16, gt=0)
    depth: int = Field(default=2, gt=0)
    epochs: int = Field(default=8, gt=0)
    batch_size: int = Field(default=32, gt=0)
    learning_rate: float = Field(default=1e-3, gt=0)
    patience_epochs: int = Field(default=2, gt=0)
    max_train_samples: int | None = Field(default=None, gt=0)
    seeds: tuple[int, ...] = (0,)


class AuroraConfig(FrozenModel):
    """Fine-tuning of Aurora on SST anomalies; ``size`` picks the stand-in or the real model.

    ``tiny`` builds a randomly initialised model small enough for CPU smoke runs
    and never loads a checkpoint. ``pretrained`` builds the 0.25-degree
    pretrained architecture and loads its checkpoint from the Hugging Face hub
    at a pinned revision.
    """

    size: Literal["tiny", "pretrained"] = "tiny"
    checkpoint_repo: str = "microsoft/aurora"
    checkpoint_name: str = "aurora-0.25-pretrained.ckpt"
    checkpoint_revision: str = "0be7e57c685dac86b78c4a19a3ab149d13c6a3dd"
    use_lora: bool = True
    train_steps: int = Field(default=2, gt=0)
    batch_size: int = Field(default=1, gt=0)
    learning_rate: float = Field(default=3e-4, gt=0)
    device: Literal["cpu", "cuda"] = "cpu"

    @property
    def description(self) -> str:
        """One line naming the weights and the placeholder input, for figure titles."""
        weights = (
            "fine-tuned from the 0.25 degree pretrained checkpoint"
            if self.size == "pretrained"
            else "tiny randomly initialised stand-in"
        )
        return f"Aurora {weights}, zero atmospheric placeholder input"


class ForecastConfig(FrozenModel):
    """Anomaly forecasts at leads 1..``max_lead_days`` on a coarsened grid."""

    coarsen: int = Field(default=5, gt=0)
    max_lead_days: int = Field(default=10, gt=0)
    history_days: int = Field(default=3, gt=0)
    splits: SplitConfig
    bootstrap_block_days: int = Field(default=10, gt=0)
    bootstrap_samples: int = Field(default=1000, gt=0)
    models: tuple[
        Literal["persistence", "damped_persistence", "climatology", "unet", "aurora"], ...
    ] = (
        "persistence",
        "damped_persistence",
        "climatology",
        "unet",
    )
    unet: UNetConfig = UNetConfig()
    aurora: AuroraConfig = AuroraConfig()
    seed: int = 0

    @property
    def experimental_models(self) -> tuple[str, ...]:
        """Configured models that are excluded from the headline."""
        return tuple(m for m in self.models if m in EXPERIMENTAL_MODELS)


class ExperimentConfig(FrozenModel):
    """Everything one run needs; ``source`` picks downloaded, sample or synthetic data."""

    name: str
    source: Literal["copernicus", "sample", "synthetic"]
    data: DataConfig
    synthetic: SyntheticConfig | None = None
    sample: SampleConfig | None = None
    regions: tuple[RegionConfig, ...]
    detection: DetectionConfig
    trends: TrendConfig = TrendConfig()
    event_year: int = 2023
    forecast: ForecastConfig
    output_dir: Path

    @model_validator(mode="after")
    def _consistent(self) -> ExperimentConfig:
        if self.source == "synthetic" and self.synthetic is None:
            raise ValueError("source 'synthetic' needs a 'synthetic' section")
        if self.source == "sample" and self.sample is None:
            raise ValueError("source 'sample' needs a 'sample' section")
        if not set(self.detection.baseline.years()) <= set(self.data.period.years()):
            raise ValueError("detection baseline must lie inside the data period")
        if not set(self.detection.baseline.years()) <= set(self.forecast.splits.train.years()):
            raise ValueError("the anomaly climatology baseline must lie inside the train years")
        if self.event_year not in self.data.period:
            raise ValueError(f"event_year {self.event_year} is outside the data period")
        names = [r.name for r in self.regions]
        if len(set(names)) != len(names):
            raise ValueError(f"region names repeat: {names}")
        _check_exclusions(self.regions)
        return self


def _check_exclusions(regions: tuple[RegionConfig, ...]) -> None:
    """Excluded regions must exist, differ from the region and exclude nothing themselves."""
    by_name = {r.name: r for r in regions}
    for region in regions:
        for excluded in exclusions(region):
            if excluded == region.name:
                raise ValueError(f"region {region.name!r} excludes itself")
            if excluded not in by_name:
                raise ValueError(f"region {region.name!r} excludes unknown region {excluded!r}")
            if exclusions(by_name[excluded]):
                raise ValueError(
                    f"region {region.name!r} excludes {excluded!r}, which has exclusions itself"
                )


def exclusions(region: RegionConfig) -> tuple[str, ...]:
    """Names of the regions whose cells ``region`` leaves out."""
    return region.exclude if isinstance(region, BoxRegion) else ()


def load_config(path: Path) -> ExperimentConfig:
    """Read and validate an experiment YAML file.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    pydantic.ValidationError
        If the file does not describe a valid experiment.
    """
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ExperimentConfig.model_validate(raw)
