# Sample data: Canary Islands SST, 1982-2025, 0.25 degrees

Generated using E.U. Copernicus Marine Service Information; https://doi.org/10.48670/moi-00169

`canary_sst_sample.nc` (4,484,102 bytes) is a derivative of the product SST_GLO_SST_L4_REP_OBSERVATIONS_010_024 (ESA SST CCI and C3S reprocessed sea surface temperature analyses), dataset `ESACCI-GLO-SST-L4-REP-OBS-SST`, version 202603. That dataset is the ESA SST CCI analysis v3.0, licensed under Creative Commons Attribution 4.0. Users of the data should cite it with the dataset paper:

Embury, O., Merchant, C. J., Good, S. A., Rayner, N. A., Høyer, J. L., Atkinson, C., Block, T., Alerskans, E., Pearson, K. J., Worsfold, M., McCarroll, N., Donlon, C. (2024). Satellite-based time-series of sea-surface temperature since 1980 for climate applications. Scientific Data 11, 326. https://doi.org/10.1038/s41597-024-03147-w

## What it contains

- `analysed_sst`: daily SST at 20 cm depth in kelvin, 1982-01-01 to 2025-12-31 (16,071 days), stored as int16 with a scale of 0.01 K and an offset of 273.15 K.
- `mask`: 1 for water, 2 for land, on the same grid.
- Grid: 12 x 22 cells at 0.25 degrees, cell edges lon -18.45 to -12.95 and lat 26.8 to 29.8. These are the same cells as the 0.25 degree forecast grid of `configs/canary.yaml`.

## Changes from the original

Each cell is the mean of the sea cells in a 5 x 5 block of the native 0.05 degree grid. A coarse cell is water when at least half of its native cells are sea and their SST is never missing over the period; otherwise it is land. Values are rounded to 0.01 K. The small islands fall below the 0.25 degree grid and four of them appear as single land cells.

## How it was made

```bash
uv run canary-mhw download --config configs/canary.yaml
uv run canary-mhw build-sample --config configs/sample.yaml
```

The second command reads the downloaded per-year stores and writes the file and `canary_sst_sample.nc.sha256`. Rebuilding with the locked environment reproduces the file byte for byte. `prepare` refuses the file if its SHA-256 does not match:

```
8fa1c81ccb6c675b3e8e40420d06cd879e3cb19f61e8ffaf34c95e528d772727  canary_sst_sample.nc
```

## Licence basis for redistribution

The Copernicus Marine Service licence, read on 2026-12-14 at https://marine.copernicus.eu/user-corner/service-commitments-and-licence, allows licensees in section 2.2(b) to "modify, adapt, develop, create and distribute Value Added Products or Derivative Work" for any purpose. Section 1 defines a Derivative Work as one that is irreversibly modified and does not retain the original pixel structure, which the 5 x 5 block mean is. Section 2.4(a) requires the credit "Generated using E.U. Copernicus Marine Service Information" followed by the DOI, which heads this file, the NetCDF global attributes and every CSV the pipeline writes from the sample. Section 2.6 asks licensees to keep records of use and passes that requirement on to anyone who redistributes this file. CC BY 4.0 of the underlying ESA SST CCI analysis requires the credit and the citation above and a statement of the changes, given above.
