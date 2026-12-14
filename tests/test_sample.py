from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from canary_mhw.cli import main
from canary_mhw.config import ExperimentConfig, load_config
from canary_mhw.rawfiles import (
    WATER_FLAG,
    ChecksumMismatchError,
    RawSource,
    SampleFileSource,
    YearlyZarrSource,
    build_raw_source,
    verify_checksum,
)
from canary_mhw.regions import Grid, region_masks
from canary_mhw.sample import SampleWindowError, build_sample, sample_dataset
from canary_mhw.store import KELVIN_OFFSET, coarsen_sst, raw_celsius
from canary_mhw.synthetic import write_synthetic_raw

from .conftest import CONFIG_DIR

GRID_CELLS = 12
COARSEN = 2
QUANTUM_KELVIN = 0.01
COMMITTED_SAMPLE = CONFIG_DIR / "sample.yaml"
REPO_ROOT = CONFIG_DIR.parent


def write_yaml(raw: dict[str, object], path: Path) -> Path:
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def synthetic_source(tmp_path: Path) -> Path:
    raw = yaml.safe_load((CONFIG_DIR / "smoke.yaml").read_text(encoding="utf-8"))
    raw["synthetic"] |= {"n_lat": GRID_CELLS, "n_lon": GRID_CELLS}
    raw["data"] |= {"period": {"first": 2018, "last": 2023}, "raw_dir": str(tmp_path / "raw")}
    raw["detection"]["baseline"] = {"first": 2018, "last": 2019}
    raw["trends"]["decade_start"] = 2018
    raw["forecast"]["splits"] = {
        "train": {"first": 2018, "last": 2020},
        "validation": {"first": 2021, "last": 2021},
        "test": {"first": 2022, "last": 2023},
    }
    return write_yaml(raw, tmp_path / "source.yaml")


def sample_config(tmp_path: Path, coarsen: int = COARSEN) -> ExperimentConfig:
    source_path = synthetic_source(tmp_path)
    source = load_config(source_path)
    assert source.synthetic is not None
    write_synthetic_raw(source.data, source.synthetic)
    raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    raw |= {"name": "tiny_sample", "source": "sample", "output_dir": str(tmp_path / "out")}
    raw.pop("synthetic")
    raw["data"] |= {
        "store": str(tmp_path / "sample.zarr"),
        "coarse_store": str(tmp_path / "sample_coarse.zarr"),
    }
    raw["sample"] = {
        "file": str(tmp_path / "sample" / "tiny.nc"),
        "source_config": str(source_path),
        "coarsen": coarsen,
    }
    return load_config(write_yaml(raw, tmp_path / "sample.yaml"))


def test_sample_is_the_block_mean_of_the_source_and_rebuilds_bit_identically(
    tmp_path: Path,
) -> None:
    config = sample_config(tmp_path)
    assert config.sample is not None
    digest = build_sample(config)
    first_bytes = config.sample.file.read_bytes()
    assert build_sample(config) == digest
    assert config.sample.file.read_bytes() == first_bytes
    source = load_config(config.sample.source_config)
    sst, sea = raw_celsius(YearlyZarrSource(source.data), source.data)
    expected = coarsen_sst(sst, sea, COARSEN)["sst"].to_numpy()
    sample_sst = SampleFileSource(config.data, config.sample).sst_kelvin().to_numpy()
    assert sample_sst.shape == (sst.sizes["time"], GRID_CELLS // COARSEN, GRID_CELLS // COARSEN)
    np.testing.assert_array_equal(np.isnan(sample_sst), np.isnan(expected))
    np.testing.assert_allclose(
        sample_sst - KELVIN_OFFSET, expected, atol=QUANTUM_KELVIN / 2 + 1e-4, equal_nan=True
    )


def test_window_that_does_not_split_into_blocks_is_rejected(tmp_path: Path) -> None:
    config = sample_config(tmp_path, coarsen=5)
    assert config.sample is not None
    source = load_config(config.sample.source_config)
    with pytest.raises(SampleWindowError, match="multiples of coarsen=5"):
        sample_dataset(config, source)


def test_prepare_on_a_sample_runs_and_a_corrupt_sample_exits_two(tmp_path: Path) -> None:
    config = sample_config(tmp_path)
    assert config.sample is not None
    build_sample(config)
    config_path = tmp_path / "sample.yaml"
    assert main(["prepare", "--config", str(config_path)]) == 0
    assert config.data.coarse_store.exists()
    with config.sample.file.open("ab") as handle:
        handle.write(b"\0")
    assert main(["prepare", "--config", str(config_path)]) == 2


def test_missing_checksum_file_is_reported(tmp_path: Path) -> None:
    data = tmp_path / "data.nc"
    data.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match=r"data\.nc\.sha256"):
        verify_checksum(data, tmp_path / "data.nc.sha256")
    (tmp_path / "data.nc.sha256").write_text("0" * 64 + "  data.nc\n", encoding="utf-8")
    with pytest.raises(ChecksumMismatchError):
        verify_checksum(data, tmp_path / "data.nc.sha256")


@pytest.mark.parametrize("kind", ["yearly_zarr", "sample_file"])
def test_raw_sources_share_one_contract(tmp_path: Path, kind: str) -> None:
    config = sample_config(tmp_path)
    assert config.sample is not None
    build_sample(config)
    source_config = load_config(config.sample.source_config)
    raw: RawSource = build_raw_source(config if kind == "sample_file" else source_config)
    sst, flags = raw.sst_kelvin(), raw.surface_flags()
    assert sst.dims == ("time", "latitude", "longitude")
    assert flags.dims == ("latitude", "longitude")
    np.testing.assert_allclose(flags["latitude"], sst["latitude"])
    np.testing.assert_allclose(flags["longitude"], sst["longitude"])
    assert float(sst.mean()) > KELVIN_OFFSET


def test_committed_sample_matches_its_checksum_and_holds_disjoint_regions() -> None:
    config = load_config(COMMITTED_SAMPLE)
    assert config.sample is not None
    sample = config.sample.model_copy(update={"file": REPO_ROOT / config.sample.file})
    raw = SampleFileSource(config.data, sample)
    sst = raw.sst_kelvin()
    grid = Grid(
        lat=sst["latitude"].to_numpy().astype(np.float64),
        lon=sst["longitude"].to_numpy().astype(np.float64),
        sea=raw.surface_flags().to_numpy() == WATER_FLAG,
    )
    masks = region_masks(config.regions, grid)
    assert not (masks["canary_islands"] & masks["upwelling"]).any()
    assert sst.sizes["time"] == len(pd.date_range("1982-01-01", "2025-12-31"))
