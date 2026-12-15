# Canary marine heatwaves

[![CI](https://github.com/victormedinaa/canary-marine-heatwaves/actions/workflows/ci.yml/badge.svg)](https://github.com/victormedinaa/canary-marine-heatwaves/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)

A marine-heatwave record for the Canary Islands and the Canary upwelling from 1982 to 2025, built from the ESA SST CCI satellite analysis with the Hobday et al. (2016) definition, plus a test of whether 1-10 day SST forecasts lose skill on heatwave days.

## Question

How have marine heatwaves around the Canary Islands and along the north-west African upwelling changed in frequency, duration and intensity since 1982? How did the 2023 event compare with the rest of the record? And do simple forecasts, from persistence to a small U-Net, get worse on heatwave days than on normal days at leads of 1 to 10 days?

## What the record shows

Heatwave days per year around the Canary Islands rose from 12 in 1982-1991 to 47 in 2012-2021 and 172.5 in the partial decade 2022-2025. The first and fourth decades both had 16 events: between them, heatwaves around the islands got longer, not more frequent. The 2023 event is the longest and most intense in the 44-year record for the islands and the whole box. The forecast results cover only the 2022-2025 test years, where that one event spans 455 of the 774 heatwave days in the box. In those years persistence was no worse on heatwave days than on normal days in the box and around the islands. Damped persistence and the U-Net beat persistence on normal days at most leads, but on heatwave days their point estimates are worse than persistence at every lead in every region. Of their 120 heatwave-day skill intervals, 15 include zero (`results/forecast_skill.csv`).

Every number in this section comes from one run at commit 8c79ae6 on the full 0.05 degree grid, 1982-2025. Each `results/manifest_<stage>.json` records that commit and a clean tracked tree. From the repository root, with the raw data downloaded:

```bash
OMP_NUM_THREADS=2 uv run canary-mhw prepare --config configs/canary.yaml
OMP_NUM_THREADS=2 uv run canary-mhw headline --config configs/canary.yaml --figures-dir docs/figures
```

### Events and trends since 1982

Heatwaves of the area-mean SST of each region against a fixed 1982-2011 baseline. The trend is a Theil-Sen slope of annual heatwave days over all 44 years, with a 95% moving-block bootstrap interval (3-year blocks, 2,000 resamples).

| Region | Events, 1982-2025 | Events per year, 1982-1991 / 2012-2021 | Heatwave days per year, 1982-1991 / 2012-2021 / 2022-2025 (partial) | Heatwave days per year, change per decade (95% CI) |
|---|---|---|---|---|
| Canary box | 90 | 0.5 / 2.5 | 7.8 / 46.1 / 193.5 | +19.5 (+2.7 to +33.8) |
| Canary Islands | 86 | 1.6 / 1.6 | 12.2 / 47.2 / 172.5 | +18.3 (-0.0 to +28.8) |
| Coastal upwelling | 92 | 1.7 / 1.9 | 18.1 / 29.1 / 72.0 | +6.0 (-1.4 to +16.0) |

Sources: `results/mhw_decades.csv`, `results/mhw_trends.csv`, event counts from `results/event_2023.csv` (`events_in_record`).

Mean event duration around the islands went from 7.6 days in 1982-1991 to 29.5 days in 2012-2021. Around the islands the trend interval reaches zero, so at 95% the trend alone does not separate from no change; the rise rests on the decade means. In the upwelling band, heatwave days rose less and the interval of the trend includes zero. Trends in intensity are small: mean intensity around the islands rises by 0.032 degC per decade (0.006 to 0.084, 30 years with events) and maximum intensity in the band by 0.14 degC per decade (0.008 to 0.28, 36 years); every other intensity interval includes zero (`results/mhw_trends.csv`).

![Heatwave days and events per year by decade](docs/figures/decades.png)

### The 2023 event

For each region, the 2023 event with the largest cumulative intensity, ranked against every event in that region's record. Intensities are relative to the climatological mean.

| Region | Start | End | Days | Peak | Max intensity (degC) | Cumulative (degC days) | Rank: duration / max / cumulative | Hobday category |
|---|---|---|---|---|---|---|---|---|
| Canary box | 2023-02-27 | 2024-05-26 | 455 | 2023-06-26 | 2.47 | 680.3 | 1 / 1 / 1 of 90 | severe |
| Canary Islands | 2023-04-13 | 2024-05-24 | 408 | 2023-06-10 | 2.63 | 649.7 | 1 / 1 / 1 of 86 | severe |
| Coastal upwelling | 2023-05-25 | 2023-07-20 | 57 | 2023-06-09 | 3.32 | 115.1 | 2 / 1 / 2 of 92 | severe |

Source: `results/event_2023.csv`. At its widest the event covered 100% of the islands' sea cells (2023-04-29), 97% of the box (2023-10-20) and 98% of the band (2023-06-09); the daily fractions are in `results/mhw_extent_2023.csv`. In the band, 2023 brought five separate events rather than one long one.

![The 2023 event in each region, with per-cell heatwave days and daily extent](docs/figures/event_2023.png)

### Forecast skill on heatwave and normal days

SST anomaly forecasts on the 0.25 degree grid, test years 2022-2025 (1,449 verification days per lead), scored by area-weighted RMSE in degC on days that are and are not heatwave days of the region's area-mean series. Canary box, heatwave / normal days:

| Model | Lead 1 d | Lead 5 d | Lead 10 d |
|---|---|---|---|
| Persistence | 0.192 / 0.216 | 0.472 / 0.499 | 0.624 / 0.628 |
| Damped persistence | 0.196 / 0.213 | 0.513 / 0.457 | 0.679 / 0.539 |
| Climatology | 1.455 / 0.742 | 1.455 / 0.741 | 1.455 / 0.740 |
| U-Net, 3 seeds, mean ± std | 0.301 ± 0.018 / 0.227 ± 0.004 | 0.524 ± 0.015 / 0.437 ± 0.003 | 0.668 ± 0.024 / 0.520 ± 0.004 |

Sources: `results/forecast_skill.csv` (single models, with 95% block-bootstrap intervals over days, 10-day blocks) and `results/forecast_unet_seeds.csv` (U-Net mean and sample standard deviation over seeds 0, 1, 2).

The effect size is the heatwave-minus-normal RMSE gap at lead 10, in degC with its 95% interval (`results/forecast_regime_gap.csv`):

| Model | Canary box | Canary Islands | Coastal upwelling |
|---|---|---|---|
| Persistence | -0.004 (-0.058 to 0.048) | 0.040 (-0.022 to 0.081) | 0.152 (0.019 to 0.268) |
| Damped persistence | 0.140 (0.079 to 0.203) | 0.203 (0.139 to 0.255) | 0.444 (0.323 to 0.564) |
| U-Net, range over 3 seeds | 0.123 to 0.176 | 0.198 to 0.264 | 0.349 to 0.455 |

Every U-Net seed's interval excludes zero in every region. At lead 5 in the box, the U-Net's skill versus persistence is 0.23 ± 0.01 on normal days and -0.24 ± 0.07 on heatwave days (`results/forecast_unet_seeds.csv`); damped persistence beats persistence on normal days at every lead, the U-Net from lead 2. Both models pull the anomaly back toward zero at rates learned on 1982-2020, which is consistent with them losing during a heatwave whose anomaly persisted for more than a year. Persistence itself loses skill on heatwave days only in the upwelling band, at leads 9 and 10, where heatwaves are shorter. In the box it is slightly better on heatwave days at lead 1 (gap -0.024, -0.045 to -0.004), and every other persistence interval in the box and islands includes zero.

The heatwave-day sample is small in events, not in days. The 2023-2024 event alone spans 455 of the 774 heatwave verification days in the box (`results/mhw_events_canary_box.csv`), and the bootstrap over 10-day blocks does not capture event-to-event variation. Read the gap as a result for this test period, dominated by one long event.

![RMSE against lead on heatwave and normal days](docs/figures/skill_vs_lead.png)

Aurora is not in these tables or in the headline figures. It is an experimental run with its own command, described below, and its scores are `pending`.

## Quickstart on a real sample

No account is needed. The repository ships `data/sample/canary_sst_sample.nc`, 4.5 MB of the real product around the islands: 12 x 22 cells at 0.25 degrees (lon -18.45 to -12.95, lat 26.8 to 29.8), every day from 1982 to 2025. I kept the full period because the 1982-2011 baseline and the per-decade trends need it, and coarsened space instead.

```bash
uv sync
uv run canary-mhw prepare --config configs/sample.yaml
uv run canary-mhw headline --config configs/sample.yaml
```

On my laptop CPU with two threads, from a fresh clone and a warm `uv` cache, `prepare` took 16 s and `headline` 49 s. Outputs land in `outputs/sample/`: heatwave catalogues for the three regions, decadal statistics and trends, the 2023 event ranked against the record, forecast skill on heatwave and normal days, and four figures in `outputs/sample/figures/`. `event_2023.png` shows the 2023 heatwave against the climatology and threshold in each region.

This is the headline pipeline on real data, at a resolution and model size that fit a quick run. It is not the headline result: detection runs on 0.25 degree cells instead of the native 0.05 degrees, the islands are sub-grid, the band holds only the coast near Cape Juby, and the U-Net trains one seed for three epochs on 2,048 windows. `prepare` checks the file against `data/sample/canary_sst_sample.nc.sha256` and stops if it differs. The sample's licence basis, attribution and construction are in [data/sample/ATTRIBUTION.md](data/sample/ATTRIBUTION.md). `uv run canary-mhw --help` and `uv run canary-mhw <command> --help` list every option.

A synthetic field with the product's schema exercises the same code in about a minute, and CI runs it:

```bash
uv run canary-mhw synthesize --config configs/smoke.yaml
uv run canary-mhw prepare --config configs/smoke.yaml
uv run canary-mhw headline --config configs/smoke.yaml
```

Its numbers show that each stage works and nothing about the ocean.

## Running on the real data

1. Create a free Copernicus Marine account, copy `.env.example` to `.env`, fill in both variables and export them (`set -a; source .env; set +a`).
2. Check what will be fetched, then fetch it. The box is about 300 x 300 cells at 0.05 degrees; 1982-2025 is at most 5.8 GB as float32. One request per year. Years whose store on disk is complete (right variable, every requested day) are skipped, so a rerun makes no requests.

   ```bash
   uv run canary-mhw download --config configs/canary.yaml --dry-run
   uv run canary-mhw download --config configs/canary.yaml
   ```

3. Build the stores and run the headline:

   ```bash
   uv run canary-mhw prepare --config configs/canary.yaml
   uv run canary-mhw headline --config configs/canary.yaml --figures-dir docs/figures
   ```

Each stage writes `manifest_<stage>.json` next to its outputs: the resolved config, package versions, the commit SHA (`git_commit`), whether tracked files matched that commit (`tracked_files_clean`), and any untracked paths (`untracked_present`, `untracked_paths`). Run the commands from a git checkout; outside one a stage stops with an error instead of writing an unknown revision.

The run behind the headline took 62 minutes for `prepare` and 2 h 45 min for `headline` on my laptop CPU with two threads, by the timestamps in its log, `results/headline_run.log`: 9.4 minutes for detection, 2.5 for trends, 153 for the forecast stage (three U-Net seeds, 22 epochs in all) and under a minute for the ACC comparison and figures. Most U-Net epochs took 1.7 to 2 minutes. The first three epochs of seed 0 took about 46 (counted from the start of the forecast stage, so it includes the baselines), 43 and 26 minutes, and I have no record of what else the machine was doing then.

## Experimental: Aurora

Aurora is kept as an experiment outside the headline. `canary-mhw headline` and `canary-mhw forecast` refuse a config that lists it. The adapter starts from the 0.25 degree pretrained checkpoint of an atmospheric model and feeds it a zero atmospheric placeholder field because the package requires one. SST anomaly is a new variable whose embedding and head train from scratch. Its scores therefore say little about what a foundation model can do for SST and are not compared with the baselines in the headline.

On a GPU with at least 40 GB, after `prepare`:

```bash
uv run canary-mhw aurora-experiment --config configs/canary_aurora.yaml --figures-dir docs/figures
```

It writes `results/aurora/forecast_skill.csv` with rows named `aurora_experimental` next to persistence, and `docs/figures/skill_vs_lead_aurora_experimental.png`, titled as experimental. Scores: `pending`. The smoke version, `uv run canary-mhw aurora-experiment --config configs/smoke_aurora.yaml`, trains a tiny randomly initialised stand-in on CPU to check the code path only.

## How it differs from existing work

Varela et al. (2024) studied how the Canary upwelling shaped SST during the 2023 North Atlantic marine heatwave, and Mills, Janeiro and Martins (2024) built a baseline SST climatology for the Canary Current upwelling system. This repository is a scripted record: one command regenerates the 1982-2025 event catalogue per sub-region, its decadal trends with uncertainty, and the 2023 ranking from a pinned dataset version. It also asks a forecasting question those studies do not: how much skill short-range forecasts lose on heatwave days. The detection method itself is the established Hobday et al. (2016) definition; I make no claim of a new method.

## Method

```mermaid
flowchart LR
    A[ESA SST CCI L4, 0.05 deg, daily] --> B[prepare: degC store, sea mask from product mask]
    B --> C[area-mean series per region]
    B --> D[every cell, in spatial blocks]
    C --> E[Hobday climatology and threshold, 1982-2011]
    D --> E
    E --> F[event catalogue, decadal stats, Theil-Sen trends]
    F --> G[2023 event: rank and extent]
    B --> H[coarse 0.25 deg anomalies]
    H --> I[persistence, damped persistence, climatology, U-Net]
    F --> J[heatwave or normal verification days]
    I --> K[RMSE and anomaly ACC per lead, block bootstrap]
    J --> K
```

**Detection.** For each calendar day, the climatological mean and the 90th percentile pool all baseline values within an 11-day window, then both curves are smoothed with a 31-day circular moving average. An event is at least five consecutive days above the threshold; events separated by two days or fewer are joined. Per event I report start, end, peak, duration, maximum, mean and cumulative intensity relative to the climatological mean, onset and decline rates, and the Hobday et al. (2018) category. Leap days follow the reference implementation. One difference: windows never reach outside the baseline years. On a 20-year synthetic series this implementation matches the reference `marineHeatWaves` code to 1e-13 when the baseline covers the series.

**Regions.** The full box (lon -20.97 to -5.975, lat 19.55 to 34.525), the Canary Islands (lon -18.5 to -13, lat 27.3 to 29.5, minus the upwelling band) and a coastal upwelling band: sea cells within 100 km of the African continent between 21 and 33 N. The continent is the largest connected land component of the product mask, so the islands' own coasts are excluded. The band reaches into the islands box east of about -14.3; without the subtraction 542 native cells would be in both sub-regions. The two sub-regions share no cell, and both lie inside the full box.

![Regions on the native grid](docs/figures/regions.png)

The orange rectangle is the islands' bounding box; its cells inside the green band belong to the upwelling region only.

**Trends.** Per decade (1982-1991 to 2012-2021, plus 2022-2025 labelled partial): event count, heatwave days, mean duration, mean and maximum intensity. Annual series get a Theil-Sen slope per decade with a 95% moving-block bootstrap interval (3-year blocks, 2,000 resamples). The number of years used is written next to each slope.

**Forecasts.** Anomalies against the baseline climatology on a 0.25 degree grid, splits by whole years (train 1982-2020, validation 2021, test 2022-2025), normalisation from training days only. Persistence repeats the last anomaly; damped persistence multiplies it by a per-cell, per-lead factor fitted on training windows; climatology forecasts zero anomaly; the U-Net maps the last three days to all ten leads at once. Scores are cosine-latitude weighted RMSE in degC and the uncentred anomaly correlation, computed separately on days that are and are not heatwave days of each region, with 95% moving-block bootstrap intervals over days (10-day blocks). The skill score is 1 minus the MSE ratio to persistence on the same days, and `forecast_regime_gap.csv` gives the heatwave-minus-normal RMSE difference with its interval as the effect size.

**Aurora (experimental, not in the headline).** SST anomaly enters `microsoft-aurora` 2.0.1 as a new surface variable trained from scratch on top of the pretrained 0.25 degree backbone with LoRA, at a one-day step. The package requires an atmospheric input, so the adapter passes a zero placeholder field at one level. Checkpoint loading is strict; every key that differs between checkpoint and model must be explained or loading fails. Details are in [docs/decisions.md](docs/decisions.md).

## What did not work

An earlier version of this repository reported an RMSE of 0.119 K and an ACC of about 0.997 for Aurora on GLORYS12 temperature. I could not reproduce them: no code, configuration or results file produced them, there was no baseline, the split leaked across years, and the ACC removed one mean pooled over all days and cells. With that definition the seasonal cycle and the mean spatial gradient count as skill. `canary-mhw acc-demo`, part of `headline`, scores persistence of absolute SST over the whole box on the 1,449 test days under both definitions (`results/acc_definitions.csv`):

| Lead (days) | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| Pooled-mean ACC | 0.995 | 0.989 | 0.972 | 0.947 |
| Anomaly ACC against the 1982-2011 climatology | 0.973 | 0.937 | 0.852 | 0.753 |

Over ten days the pooled value drops by 0.048 and the anomaly value by 0.220. Persistence alone reaches a pooled ACC of 0.995 at lead 1 here, so a pooled value near 0.997 cannot be read as skill without a baseline scored the same way.

The U-Net is worse than persistence at lead 1 in every region and on both kinds of day: skill versus persistence between -0.07 and -0.20 on normal days and between -1.13 and -2.21 on heatwave days across seeds (`results/forecast_skill.csv`). It maps three days of history to all ten leads at once with one loss and predicts the anomaly itself, not a change from the last observed day, so matching persistence at lead 1 has to be learned. I kept it as it is rather than add a persistence skip connection after seeing the test scores.

## Limitations

- The analysis is a daily-mean SST at 20 cm depth from optimal interpolation of satellite data. Gap filling smooths short and small events, so counts of brief coastal events are likely low.
- Event counts depend on the baseline. A 1982-2011 baseline under a warming trend turns much of the recent record into heatwave days; that is a property of the fixed-baseline definition, not a finding about variability.
- The forecast grid is coarsened to 0.25 degrees, so the narrow upwelling front is blurred for the forecast task, while detection uses the native grid.
- Heatwave days are defined on each region's area-mean series. A forecast can be verified on a heatwave day even if part of the region is not in a heatwave.
- The sub-region bounds were checked by eye against the product mask in `docs/figures/regions.png`, and their disjointness is tested on the real grid. The figure draws the islands' bounding box; the cells inside the green band are not part of the islands region. The fixed 100 km band does not follow the seasonal upwelling front, so near Fuerteventura the split between the two sub-regions is geometric rather than oceanographic.
- Aurora is experimental and outside the headline. The adapter has only run as a tiny randomly initialised stand-in on CPU. The 24 h step, the zero atmospheric placeholder input and an SST variable absent from the 0.25 degree pretrained checkpoint are all outside the conditions it was pretrained on.

## Layout

`src/canary_mhw/` holds the package: `download.py`, `rawfiles.py`, `sample.py`, `synthetic.py` and `store.py` for data; `climatology.py`, `detection.py`, `catalogue.py` and `cells.py` for detection; `trends.py` and `case_study.py`; `forecast/` for baselines, U-Net, the experimental Aurora adapter and verification; `pipeline.py` and `cli.py` wire it together. `configs/` holds the real, sample and smoke experiments. Tests run with `uv run pytest` in under a minute on two CPU threads.

## Data attribution

Generated using E.U. Copernicus Marine Service Information; https://doi.org/10.48670/moi-00169. Product: ESA SST CCI and C3S reprocessed sea surface temperature analyses (`SST_GLO_SST_L4_REP_OBSERVATIONS_010_024`), dataset `ESACCI-GLO-SST-L4-REP-OBS-SST`, version 202603, ESA SST CCI analysis v3.0 under CC BY 4.0. See [data/ATTRIBUTION.md](data/ATTRIBUTION.md). The only observational data in this repository is the 0.25 degree sample described in [data/sample/ATTRIBUTION.md](data/sample/ATTRIBUTION.md).

## References

- Hobday, A. J. et al. (2016). A hierarchical approach to defining marine heatwaves. Progress in Oceanography 141, 227-238. https://doi.org/10.1016/j.pocean.2015.12.014
- Hobday, A. J. et al. (2018). Categorizing and naming marine heatwaves. Oceanography 31(2), 162-173. https://doi.org/10.5670/oceanog.2018.205
- Embury, O. et al. (2024). Satellite-based time-series of sea-surface temperature since 1980 for climate applications. Scientific Data 11, 326. https://doi.org/10.1038/s41597-024-03147-w
- Varela, R., deCastro, M., Costoya, X., Dias, J. M., Gómez-Gesteira, M. (2024). Influence of the Canary upwelling system on SST during the unprecedented 2023 North Atlantic marine heatwave. Science of the Total Environment 949, 175043. https://doi.org/10.1016/j.scitotenv.2024.175043
- Mills, L., Janeiro, J., Martins, F. (2024). Baseline climatology of the Canary Current upwelling system and evolution of sea surface temperature. Remote Sensing 16(3), 504. https://doi.org/10.3390/rs16030504
- Bodnar, C. et al. (2024). Aurora: A foundation model of the atmosphere. arXiv:2405.13063.
- Rasp, S. et al. (2020). WeatherBench: A benchmark dataset for data-driven weather forecasting. arXiv:2002.00469.

## Citation and licence

Cite this repository with [CITATION.cff](CITATION.cff). Code under the [MIT licence](LICENSE). The SST data keeps its own licence and attribution, above.
