# Design decisions

Each entry: context, options, choice, consequence. Facts about external products were read on 2026-12-12 from the sources named.

## 1. SST product: ESA SST CCI analysis through Copernicus Marine

Context. The earlier version used GLORYS12 `thetao`, a model reanalysis, from 2014. A marine-heatwave record needs a satellite product that starts in 1982 so a 30-year baseline fits.

Options. `SST_GLO_SST_L4_REP_OBSERVATIONS_010_024` (global, two datasets) and `SST_ATL_SST_L4_REP_OBSERVATIONS_010_026` (European shelf and Iberia-Biscay-Ireland, 1 Jan 1982 to 4 Nov 2025, west edge -20.97).

Choice. Dataset `ESACCI-GLO-SST-L4-REP-OBS-SST`, version `202603`, of the global product (DOI 10.48670/moi-00169). The `copernicusmarine describe` response lists variables `analysed_sst` (kelvin), `analysed_sst_uncertainty`, `mask` and `sea_ice_fraction`; coordinates `time`, `latitude`, `longitude`; 0.05 degree spacing; coverage 1980-01-01 to 2026-11-27. The Product User Manual (issue 7.0, Nov 2026) states the analysis is the daily average SST at 20 cm depth from the OSTIA system run on reprocessed (A)ATSR and AVHRR data, with a 1980-2021 climate data record extended about one month behind real time. The sibling dataset `C3S-GLO-SST-L4-REP-OBS-SST` covers 1982-2024 and would not reach 2025. The Atlantic product stops in November 2025 and was not checked for its southern Canary coverage in detail.

Consequence. The baseline 1982-2011 and the whole 1982-2025 record come from one consistent analysis. The variable is a 20 cm depth estimate, not a skin or foundation SST, and the README says so.

## 2. Access, credentials and size

Context. The toolbox `copernicusmarine==2.5.2` (latest on PyPI on 2026-12-12) reads credentials from `COPERNICUSMARINE_SERVICE_USERNAME` and `COPERNICUSMARINE_SERVICE_PASSWORD`.

Choice. The downloader passes those two variables explicitly to `copernicusmarine.subset` and fails with exit status 2 naming them when they are missing. It issues one request per calendar year (Zarr output, `coordinates_selection_method="inside"`) and one single-day request for `mask`, skips years already on disk and records SHA-256 checksums and the dataset version in `download_manifest.json`.

Size. The box is about 300 x 300 cells; 16,071 days from 1982 to 2025 give at most 5.8 GB as float32. No credentials were available while building this, so no `dry_run` response was recorded; the first real run should start with `canary-mhw download --config configs/canary.yaml --dry-run`.

## 3. Licence and redistribution

Context. The Copernicus Marine licence (section 2.2(c)) allows redistribution of products in their original form and (2.2(b)) derived products, with the attribution of section 2.4. The ESA SST CCI files declare CC BY 4.0 and ask for the dataset paper to be cited.

Choice. I commit no real data. The default sample is a synthetic generator with the product schema. Results files carry the attribution as header comments; `data/ATTRIBUTION.md` holds the full text.

Consequence. A stranger needs an account to reproduce real numbers, but nothing in the repository depends on the licence interpretation of a committed sample.

## 4. Heatwave definition and the reference implementation

Context. Hobday et al. (2016) specify an 11-day window, a 90th percentile threshold, a 30-year baseline, at least 5 days, and joining across gaps of two days or less; for smoothing they suggest a 30-day moving window. The reference implementation `marineHeatWaves` (E. C. J. Oliver) uses a 31-day centred average and is licensed GPL-3.0.

Choice. An independent, vectorised implementation under MIT. It follows the reference conventions for leap days (29 February gets the mean of its neighbours), the 31-day circular smoothing of both mean and threshold, onset and decline rates, and the Hobday et al. (2018) categories. One deliberate difference: windows are clipped to the baseline years, so the five days at each end of the baseline never borrow later values. The GPL code is used only as a cross-check outside the repository: on a 20-year synthetic series with the baseline covering the whole series, thresholds, events, intensities, rates and categories agree to 1e-13.

## 5. Sub-regions

Choice. `canary_box` is the full box (lon -20.97 to -5.975, lat 19.55 to 34.525). `canary_islands` is lon -18.5 to -13.0, lat 27.3 to 29.5, minus the upwelling band (decision 15). `upwelling` is every sea cell within 100 km of the largest connected land component (the African continent) between 21 and 33 N, so island coasts do not count.

Consequence. The band follows the coast of the product's own land mask. `canary-mhw figures` draws `regions.png` to check the bounds against the real mask; the first real run's figure showed the overlap that decision 15 removes.

## 6. Forecast set-up

Choice. Anomalies against the 1982-2011 Hobday climatological mean on a grid coarsened by 5 (0.25 degrees). Whole-year splits: train 1982-2020, validation 2021, test 2022-2025. The U-Net predicts all ten leads at once from the last three days plus a sea mask and the seasonal phase; training stops after two epochs without validation improvement. Verification days are heatwave days when the region's area-mean series is in an event on that day. Intervals are moving-block bootstraps over verification days with 10-day blocks and 1,000 resamples. Trends use Theil-Sen slopes with 3-year blocks and 2,000 resamples.

Consequence. The anomaly climatology uses train years only, and the normalisation scale is computed on training days only.

## 7. ACC definitions

Context. The earlier README reported ACC 0.997, computed after removing one mean pooled over all days and cells.

Choice. `acc-demo` scores absolute-SST persistence with that pooled-mean definition and with the anomaly ACC against the baseline climatology, on the same test days, and writes both to `acc_definitions.csv`.

## 8. Aurora adapter

Context. `microsoft-aurora==2.0.1` is the latest release on PyPI. Its source contains `AuroraV1p5` (Aurora 1.5), LoRA (`use_lora`, `lora_mode`), a `timestep` argument, and `surf_stats` to set the normalisation of new surface variables. The model asserts at least one atmospheric variable and at least two latent levels.

Choice. Pin 2.0.1 as an optional extra. Start from the 0.25 degree pretrained checkpoint (`aurora-0.25-pretrained.ckpt`, Hugging Face revision `0be7e57c685dac86b78c4a19a3ab149d13c6a3dd`). Add `sst_anomaly` as a surface variable whose embedding and head train from scratch, feed a zero `t` field at one level as the required atmospheric input, set the step to one day, and train LoRA plus the new variable's weights. Checkpoint loading is strict after an explicit merge that drops only weights of unused variables and allows only the new variable and LoRA to stay initialised.

Consequence. The smoke config trains a tiny randomly initialised stand-in on CPU. The pretrained fine-tune needs a GPU with 40 GB or more and has not been run; its scores are `pending`. Because of the zero atmospheric placeholder and the new SST variable, the author decided to treat Aurora as experimental: it runs only through `canary-mhw aurora-experiment`, its rows are named `aurora_experimental`, and the headline command, tables and figures exclude it.

## 9. Analysis stores in zarr v3 with an explicit codec

Context. The first real `prepare` run failed in `to_zarr` with `TypeError: Expected a BytesBytesCodec. Got <class 'numcodecs.blosc.Blosc'>`. The toolbox writes zarr v2 stores (int16 with scale and offset, numcodecs Blosc lz4). xarray keeps each variable's encoding when it is opened, and the `time`, `latitude` and `longitude` coordinates carried `compressors=(Blosc(...),)` and v2 chunk sizes into the new dataset. zarr 3.4.2 writes v3 by default and accepts only zarr 3 codecs there. The synthetic generator writes from numpy with no inherited encoding, so the smoke run never hit this.

Options. Pin zarr 2; write the analysis stores as zarr v2 and keep the numcodecs compressor; drop the inherited encoding and set a zarr 3 codec explicitly.

Choice. `store.write_store` drops all inherited encoding and writes `zarr_format=3` with `zarr.codecs.BloscCodec(cname="zstd", clevel=5, shuffle="shuffle")` on every variable. Both `prepare` outputs go through it. The raw stores stay as the toolbox wrote them; zarr 3 reads v2.

Consequence. The output format no longer depends on what the input happened to carry, and zarr stays at the locked 3.4.2. Stores written before this change by the smoke run are v3 with zarr defaults and are overwritten on the next `prepare`. `tests/test_store.py` writes raw stores in the toolbox layout and runs `prepare_stores` on them.

## 10. When a downloaded store counts as complete

Context. A rerun of `download` skipped any path that existed, so a store left half-written by an interrupted run would be kept and would only fail later in `prepare`.

Options. A completion record in the manifest written after each file; a check of the store itself.

Choice. A store is complete when it opens, holds the requested variable, and its time axis has exactly one entry per requested day (365 or 366 for a year, one for the mask). Only metadata and coordinates are read. The check works on stores downloaded before this change, which a manifest record would not. The toolbox writes into `raw_dir/.partial/`; the store moves to its final path only after it passes the check, and an incomplete store at the final path is removed and replaced. Credentials are read only when a request is needed, and the manifest is left untouched when nothing was fetched.

Consequence. A rerun over a complete download makes no toolbox request and needs no credentials. The check does not read chunk data, so a store with deleted chunk files but intact metadata would pass; the toolbox output can no longer end up in that state through an interrupted write, because of the staging move.

## 11. Fixed 1982-2011 baseline (accepted by the author)

Context. Hobday et al. (2016) recommend a fixed 30-year climatology. A shifting baseline, such as the most recent 30 years, removes part of the warming trend from the threshold, so the two choices answer different questions. The record starts in 1982, and 1982-2011 is its first 30-year window, so every later year is measured against the earliest climate in the record.

Options. Fixed 1982-2011; a fixed later window such as 1991-2020; a moving or detrended baseline.

Choice. Fixed 1982-2011 for detection and for the forecast anomaly climatology, configurable under `detection.baseline`. Windows are clipped to the baseline years (decision 4).

Consequence. Under the warming trend, much of the recent record counts as heatwave days. Counts and trends describe change against the early record, not variability about the current mean, and the README says so under Limitations. A different baseline changes event counts and needs a rerun of `detect` and every later stage.

## 12. A 100 km coastal band for the upwelling (accepted by the author)

Context. The upwelling sub-region needs a reproducible edge along the African coast. The upwelling front moves with season and latitude, and the product gives no upwelling mask.

Options. A fixed lon/lat box; a distance band from the coast of the product's land mask; a dynamic mask from cold coastal SST anomalies.

Choice. Sea cells within 100 km of the largest connected land component (the African continent) between 21 and 33 N, set by `width_km`, `lat_min` and `lat_max` of the `coastal_band` region.

Consequence. The band is fixed in time and follows the product's own coastline, so island coasts never enter it. It includes offshore water when the upwelling is narrow and misses filaments that reach beyond 100 km. The fit is checked against the real mask in `regions.png` after the first real run.

## 13. Heatwave days from each region's area-mean series (accepted by the author)

Context. The forecast verification splits days into heatwave and normal days. The state can come from the area-mean SST series of a region or from the share of its cells that are in an event.

Options. The area-mean series of each region; a cell-fraction threshold such as at least half the sea cells in an event; per-cell scoring by each cell's own state.

Choice. A verification day is a heatwave day for a region when that region's area-mean series is in a Hobday event on that day, the same series as its event catalogue.

Consequence. The regime split and the catalogue agree by construction, and no extra threshold is needed. A heatwave day can include cells that are not in a heatwave, and a localised event that leaves the area mean below threshold counts as a normal day. The README states this under Limitations.

## 14. Tree state in run manifests

Context. Each stage writes `manifest_<stage>.json` with the code revision. The first real headline run recorded `<sha>-dirty` in five of six manifests because `git status --porcelain` listed the untracked `results/` and `docs/figures/` that the run itself had written. The flag could not tell edited source from new outputs, and the manifest did not say which entries set it, so those results could not be tied to committed code.

Options. Keep one string and ignore untracked files; keep one string and list every entry; split the state into separate fields.

Choice. Four fields: `git_commit` (SHA of `HEAD`), `tracked_files_clean` (no modified, staged, deleted, renamed or conflicted tracked file), `untracked_present` and `untracked_paths` (as git reports them, one entry per untracked directory). One `git status --porcelain=v1` call feeds a pure parser. If git is missing or the working directory is not inside a checkout, the stage raises `GitStateError` rather than writing `unknown`.

Consequence. A result is tied to code when `tracked_files_clean` is true; `untracked_paths` shows what else was in the tree. Each manifest is written when its stage ends, so after the first stage of a run `results/` itself shows up as untracked until it is committed. Commands must run from a git checkout. The CSV outputs of a stage are written before its manifest, so a missing git costs only the manifest.

## 15. Canary Islands box minus the upwelling band (decided by the author)

Context. The first real run's `regions.png` showed the east edge of the islands box (-13.0) inside the 100 km band off Cape Juby. On the real grid 542 of the box's 4,608 native sea cells (lat 27.3-28.8 N, lon -14.3 to -13.0) and 21 of 192 coarse cells belonged to both regions, so upwelling water entered the islands catalogue and the same cells were counted in both.

Options. Accept overlapping regions; move the box's east edge west until it clears the band; subtract the band from the box.

Choice. Subtract the band. A box region takes an `exclude` list of other region names, and `DifferenceSelector` removes their cells. Exclusions are one level deep: an excluded region may not exclude anything itself, which config validation enforces. The box bounds in config stay the documented ones.

Consequence. On the real grid the islands region drops to 4,066 native and 171 coarse sea cells and shares none with the band; together the two cover exactly the original islands box plus the rest of the band (`tests/test_regions.py`, which also runs on the real stores when they exist locally). Moving the east edge west of -14.3 would have cut most of Fuerteventura and Lanzarote and their coastal water out of the islands region. `canary_box` still contains both sub-regions. Catalogues from runs before this change are not comparable for `canary_islands`.

## 16. A committed real-data sample at 0.25 degrees (decided by the author)

Context. The quickstart ran only on synthetic data, so a first run said nothing about the ocean. The Copernicus Marine licence allows distributing derivative work that does not keep the original pixel structure, with the credit of section 2.4(a); the ESA SST CCI analysis is CC BY 4.0. Detection needs a 30-year baseline, so a short period would not exercise the method.

Options. Keep synthetic data only; commit a native-resolution window over a few years; commit a coarsened window over the full period.

Choice. 5 x 5 block means (0.25 degrees) over lon -18.45 to -12.95 and lat 26.8 to 29.8 for 1982-2025, int16 at 0.01 K in one compressed NetCDF of 4.5 MB, with a SHA-256 file. `canary-mhw build-sample` cuts it from the downloaded stores and rebuilds it byte for byte. The window edges are 0.25 degree cell edges of the full box, so sample cells equal the forecast-grid cells of `configs/canary.yaml`. A `RawSource` protocol lets `prepare` read either the per-year Zarr stores or the sample file; the config's `source` selects the reader.

Consequence. `uv sync` plus two commands give real catalogues, trends, the 2023 ranking and forecast skill in about a minute on a laptop CPU. The sample is not the headline: detection runs at 0.25 degrees, most islands are sub-grid, and the upwelling band holds only the coast near Cape Juby. A window covering the African coast at the same resolution would exceed 5 MB. The synthetic smoke config stays as the no-data test, and CI runs both.
