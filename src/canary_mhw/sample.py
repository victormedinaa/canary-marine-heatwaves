"""The committed real-data sample: a coarse, compact cut of the downloaded product.

The sample keeps the raw schema (``analysed_sst`` in kelvin and the ``mask``
surface-type flags) so that ``prepare`` treats it like downloaded data. Block
averaging by ``coarsen`` makes it a derivative work under section 2.2(b) of the
Copernicus Marine licence; the attribution of section 2.4(a) is stored in the
file attributes and in ``data/sample/ATTRIBUTION.md``.
"""

from __future__ import annotations

import logging

import numpy as np
import xarray as xr

from canary_mhw.config import DataConfig, ExperimentConfig, SampleConfig, load_config
from canary_mhw.rawfiles import LAND_FLAG, WATER_FLAG, YearlyZarrSource, sha256_of
from canary_mhw.store import KELVIN_OFFSET, coarsen_sst, raw_celsius

logger = logging.getLogger(__name__)

SST_SCALE_KELVIN = 0.01
SST_FILL = np.iinfo(np.int16).min
TIME_UNITS = "days since 1981-01-01"
COMPRESSION_LEVEL = 9
SAMPLE_DIMS = ("time", "latitude", "longitude")
ATTRIBUTION = "Generated using E.U. Copernicus Marine Service Information"


class SampleWindowError(ValueError):
    """The sample window does not fit the source grid or period."""


def window_of(sst: xr.DataArray, data: DataConfig, coarsen: int) -> xr.DataArray:
    """Cells of ``sst`` whose centres lie in the sample box.

    Raises
    ------
    SampleWindowError
        If the window is empty or its size is not a multiple of ``coarsen``.
    """
    box = data.bbox
    window = sst.sel(
        longitude=slice(box.lon_min, box.lon_max), latitude=slice(box.lat_min, box.lat_max)
    )
    n_lat, n_lon = window.sizes["latitude"], window.sizes["longitude"]
    if n_lat == 0 or n_lon == 0 or n_lat % coarsen or n_lon % coarsen:
        raise SampleWindowError(
            f"window holds {n_lat} x {n_lon} native cells; both must be positive "
            f"multiples of coarsen={coarsen}"
        )
    return window


def sample_dataset(config: ExperimentConfig, source: ExperimentConfig) -> xr.Dataset:
    """Coarse kelvin SST and surface flags of the sample window and period.

    The dataset is rebuilt from plain arrays with a fixed variable order. The
    coordinate order of the coarsened arrays varied between processes, which
    reordered the objects in the NetCDF file and changed its checksum.
    """
    sample = _sample_section(config)
    if not set(config.data.period.years()) <= set(source.data.period.years()):
        raise SampleWindowError("the sample period must lie inside the source period")
    sst, sea = raw_celsius(YearlyZarrSource(source.data), config.data)
    sst = window_of(sst, config.data, sample.coarsen)
    sea = sea.sel(latitude=sst["latitude"], longitude=sst["longitude"])
    coarse = coarsen_sst(sst, sea, sample.coarsen).compute()
    kelvin = (coarse["sst"].transpose(*SAMPLE_DIMS) + KELVIN_OFFSET).astype(np.float32)
    flags = np.where(coarse["sea"].transpose(*SAMPLE_DIMS[1:]), WATER_FLAG, LAND_FLAG)
    coords = {dim: coarse[dim].to_numpy() for dim in SAMPLE_DIMS}
    dataset = xr.Dataset(
        {
            config.data.sst_variable: (
                SAMPLE_DIMS,
                kelvin.to_numpy(),
                {"units": "kelvin", "long_name": "analysed SST"},
            ),
            config.data.mask_variable: (
                SAMPLE_DIMS[1:],
                flags.astype(np.int8),
                {"flag_masks": f"{WATER_FLAG} water, {LAND_FLAG} land"},
            ),
        },
        coords=coords,
    )
    dataset.attrs = sample_attributes(config, source)
    return dataset


def sample_attributes(config: ExperimentConfig, source: ExperimentConfig) -> dict[str, str]:
    """Global attributes: attribution, source dataset, window and processing."""
    sample = _sample_section(config)
    data, box = source.data, config.data.bbox
    return {
        "title": "Canary marine-heatwave sample of ESA SST CCI L4 analysed SST",
        "attribution": f"{ATTRIBUTION}; https://doi.org/{data.product_doi}",
        "source": f"{data.product_id}, dataset {data.dataset_id}, version {data.dataset_version}",
        "license": "Copernicus Marine Service licence; ESA SST CCI analysis v3.0 under CC BY 4.0",
        "processing": (
            f"Block mean of {sample.coarsen} x {sample.coarsen} native 0.05 degree sea cells; "
            f"a coarse cell is water when at least half of its native cells are sea; "
            f"stored as int16 with scale {SST_SCALE_KELVIN} K. Written by canary-mhw build-sample."
        ),
        "window": (
            f"lon {box.lon_min} to {box.lon_max}, lat {box.lat_min} to {box.lat_max}, "
            f"{config.data.period.first}-{config.data.period.last}"
        ),
    }


def write_sample(dataset: xr.Dataset, data: DataConfig, sample: SampleConfig) -> str:
    """Write the sample NetCDF and its ``sha256sum``-format checksum; return the digest."""
    sst_encoding: dict[str, object] = {
        "dtype": "int16",
        "scale_factor": SST_SCALE_KELVIN,
        "add_offset": KELVIN_OFFSET,
        "_FillValue": SST_FILL,
        "zlib": True,
        "complevel": COMPRESSION_LEVEL,
        "shuffle": True,
        "chunksizes": tuple(dataset[data.sst_variable].shape),
    }
    encoding: dict[str, dict[str, object]] = {
        data.sst_variable: sst_encoding,
        data.mask_variable: {"zlib": True, "_FillValue": None},
        "time": {"units": TIME_UNITS, "dtype": "int32"},
        "latitude": {"_FillValue": None},
        "longitude": {"_FillValue": None},
    }
    sample.file.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_netcdf(sample.file, encoding=encoding, engine="netcdf4")
    digest = sha256_of(sample.file)
    sample.checksum_file.write_text(f"{digest}  {sample.file.name}\n", encoding="utf-8")
    return digest


def build_sample(config: ExperimentConfig) -> str:
    """Cut, coarsen and write the sample described by ``config``; return its SHA-256."""
    sample = _sample_section(config)
    source = load_config(sample.source_config)
    dataset = sample_dataset(config, source)
    digest = write_sample(dataset, config.data, sample)
    logger.info(
        "wrote %s (%d x %d cells, %d days, %.2f MB, sha256 %s)",
        sample.file,
        dataset.sizes["latitude"],
        dataset.sizes["longitude"],
        dataset.sizes["time"],
        sample.file.stat().st_size / 1e6,
        digest,
    )
    return digest


def _sample_section(config: ExperimentConfig) -> SampleConfig:
    if config.source != "sample" or config.sample is None:
        raise ValueError(f"{config.name} is not a sample config; it needs source: sample")
    return config.sample
