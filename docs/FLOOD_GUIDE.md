# Flood Surrogate Guide: Bangkok to Hyderabad

A full guide in three parts:

- **Part A** records exactly what `bangkok-flood-surrogate` uses: data, preprocessing, model, parameters and results.
- **Part B** lists everything you need to train a **Hyderabad** surrogate: data, sources, parameters, simulator setup and code changes.
- **Part C** covers how to make it better: model types, U-Net upgrades, basin types, and the physics and mathematical algorithms involved.
- **Part D** is a **layer-by-layer data dictionary**: elevation, rivers and streams, nalas and drains, lakes, reservoirs, land cover, soils, buildings, roads, culverts, rain, boundaries and validation data. For each layer it gives the attributes, units, sources, processing parameters and how the layer enters the model.
- **Part E** lists what to do *now*, while you build the 2D model, so the later 3D model is easy. The full 3D plan is in the separate file **`HYDERABAD_3D_FLOOD_MODEL_GUIDE.md`**.

> Values in Part A come from the repository (`main` branch, 14 commits). Values in Parts B and C are recommendations. Anything marked *(verify)* should be checked against local sources before you use it.

---

## 0. TL;DR

| Question | Short answer |
|---|---|
| What is the Bangkok model? | A **U-Net with FiLM conditioning** (PyTorch). It learns to imitate an **ANUGA** 2-D shallow-water flood simulation, and predicts **flood depth and flow speed** on a **150 m grid every 15 min**, directly for each time step (not autoregressive). |
| Training data | **17 ANUGA simulations** of real historical Bangkok rain windows (2020–2026), each driven by **uniform rain** plus a **synthetic tide**. 13 are used for training and 4 for testing (S2, D4, L3, M3). |
| Inputs | **10 static map channels** (DEM, burned DEM, Manning n, Curve Number, distance to coast, two relief maps, a constant, and x/y coordinates), plus **25 forcing features** (rain history and tide history) injected through FiLM. |
| Accuracy (Bangkok test) | RMSE **1.4 cm**, wet-cell RMSE **3.7 cm**, **CSI 0.91** at a 15 cm threshold. |
| Best template for Hyderabad | The repository's **Hat Yai** setup, because it is **inland (no tide)** and uses **antecedent runoff**, as Hyderabad would. Hat Yai only reached **CSI 0.60** on its test runs, so Part C focuses on fixing what makes inland cities hard. |
| Minimum Hyderabad data | DEM, land cover (for Manning n), soils (for hydrologic soil group and Curve Number), lakes and drains, rain time series for 40+ events, reservoir releases (Osman Sagar and Himayat Sagar), a hydrodynamic simulator (ANUGA or HEC-RAS 2D), and observations for validation. |

---

# PART A: What the Bangkok repository uses

## A1. Pipeline overview

```
Historical rain windows (CSV, 15-min)  ─┐
Synthetic tide (4 constituents)         ├─►  ANUGA 2-D shallow-water runs  ──►  netCDF (depth_cm, speed_cms, rain, tide)
Static layers (DEM, n, CN, ...)        ─┘                                            │
                                                                                     ▼
                                                     build_cache  →  int16 .npy chunks + index.json
                                                                                     │
                                                                                     ▼
                                       train: U-Net + FiLM (7000 steps, AdamW, OneCycle)  →  cache/unet_film.pt
                                                                                     │
                     ┌───────────────────────────────────────────────────────────────┼──────────────────────┐
                     ▼                                                               ▼                      ▼
             eval (metrics.json)                         serve: live GFS forecast → depth maps     self-calibration
                                                         dashboard, districts, alerts              (CCTV + Sentinel-1)
```

Main files: `flood_surrogate.py` (data, model, training, evaluation, server), `dashboard.py` (UI and API), `weather_gfs.py` (NOAA GFS ingest), `calibration.py` (calibration against observations), and `configs/*.yaml`.

## A2. Data used

### A2.1 Simulation ("truth") data from ANUGA

The raw simulation files are **not in the repository**. The build script `build_dataset.py` is referenced by the code but missing.

| Item | Bangkok | Hat Yai |
|---|---|---|
| Simulator | ANUGA (2-D shallow-water equations, finite volume) | ANUGA |
| File pattern | `../surrogate_dataset/dataset_<sid>_HT*.nc` | `../surrogate_app_hatyai/out_<sid>_v<n>/dataset_<sid>_v<n>_150m[_partKofN].nc` |
| Variables | `depth_cm`, `speed_cms`, `rain_mm_per_15min`, `tide_m`, `hours_since_start`, `time` | `depth_cm`, `speed_cms`, `rain_mm_per_15min_areal`, `elapsed_h` (attribute `start_local`) |
| Grid | 508 × 662 cells at **150 m**, EPSG:32647, padded to 512 × 672 | 413 × 346 at 150 m, EPSG:32647, padded to 416 × 352 |
| Cell area | 0.0225 km² | 0.0225 km² |
| Time step | **15 min** (DT_H = 0.25 h) | 15 min |
| Bounding box (lon/lat) | 100.30–100.95 E, 13.50–13.95 N | 100.15–100.70 E, 6.62–7.18 N |
| Rain | **Spatially uniform** (one areal value per step) | Uniform areal value |
| Antecedent condition | Not used | Antecedent rain and runoff in mm, read from the run log |

The cached arrays `cache/*_depth.npy` and `*_speed.npy` (about 6.9 GB) are **Git LFS pointers**. You need `git lfs pull` to get them.

### A2.2 Scenarios (Bangkok)

| ID | Split | Start (ICT) | Steps T | Total rain (mm) |
|---|---|---|---|---|
| S1 | train | 2022-10-03 04:30 | 144 | 115.9 |
| S2 | **test** | 2025-05-10 08:15 | 130 | 76.6 |
| S3 | train | 2022-09-13 05:15 | 165 | 78.9 |
| S4 | train | 2023-11-08 07:45 | 118 | 35.9 |
| S5 | train | 2021-10-02 05:30 | 117 | 20.7 |
| D1 | train | 2022-07-20 10:15 | 179 | 130.6 |
| D2 | train | 2022-05-17 06:45 | 184 | 116.3 |
| D3 | train | 2024-09-02 13:15 | 253 | 91.8 |
| D4 | **test** | 2022-09-06 09:15 | 169 | 52.1 |
| D5 | train | 2020-09-28 06:15 | 165 | 33.1 |
| L1 | train | 2025-09-06 06:45 | 657 | 103.4 |
| L2 | train | 2021-09-21 03:00 | ~414 | 70.9 |
| L3 | **test** | 2025-09-03 10:30 | ~400 | 58.4 |
| M1 | train | 2026-09-23 01:45 | ~585 | 351.5 |
| M2 | train | 2025-10-31 02:00 | ~585 | 188.2 |
| M3 | **test** | 2022-09-03 18:30 | ~585 | 191.5 |
| M4 | train | 2020-09-25 11:15 | ~585 | 104.8 |

- The letter classes S, D, L and M are **not defined** in the repository. From the run lengths they look like short, medium, long and multi-day events. **No return periods** are used.
- X1 and X2 are scaled storms: X1 = S1 × 1.30, and X2 = **D1 × 1.25**. The code comment wrongly says "Dec-2022 × 1.3". X1 and X2 are only used for Hat Yai.
- Hat Yai has 15 runs: train S1, S3, D2, D3, D4, L1, M1, M3, M4, X1, X2; test S2, D1, L2, M2.

### A2.3 Rain and tide input CSVs (`data/inputs/`)

- `*_precip.csv` columns: `datetime_local, elapsed_h, precip_mm_per_15min`.
- `*_HT_tide.csv` and `*_LT_tide.csv` columns: `elapsed_h, stage_m_MSL`. Only the HT (high-tide) files are used.
- The rain values match the totals in `scenario_time_windows_for_hecras.csv`.

### A2.4 Tide (Bangkok only, synthetic)

The tide is made of 4 harmonic constituents, timed so that **high water coincides with the rain peak**:

| Constituent | Amplitude (m) | Period (h) |
|---|---|---|
| K1 | 0.50 | 23.934 |
| O1 | 0.40 | 25.819 |
| M2 | 0.25 | 12.421 |
| S2 | 0.15 | 12.000 |

Peak = +1.30 m. The training range is −0.67 to +1.30 m, and the code warns about values outside it.

### A2.5 Static layers (`data/static_layers_150m.nc`)

| Variable | Meaning |
|---|---|
| `dem_m` | Terrain elevation (EGM2008) |
| `dem_90m_burned_m` | 90 m DEM with drainage channels burned in |
| `manning_n` | Manning roughness. Source not documented. |
| `curve_number` | SCS Curve Number. Source not documented. |
| `dist_to_coast_km` | Distance to the coast |
| `domain_mask` | 1 inside the model domain |
| `x`, `y` | Coordinates |

Hat Yai uses `dem_filled_m` (pit-filled), `curve_number_AMCII`, `lake_mask` (Songkhla Lake, depth held at 0), `domain_mask` and `manning_n`.

### A2.6 Observations and live data

- **NOAA GFS 0.25°** from NOMADS: APCP rain, 2 m temperature and humidity, 10 m wind, gusts, pressure. The model uses the past 24 h and the next 72 h of rain.
- **CCTV**: OpenCLIP ViT-B-32 (`laion2b_s34b_b79k`) zero-shot classes NORMAL, WATERLOGGING, FLOODING, SEVERE_FLOODING and UNUSABLE. Collection is blocked until the legal status of each source is cleared.
- **Sentinel-1 SAR uploads**: Otsu threshold limited to −24…−14 dB (fallback −18 dB), change detection (> 3 dB drop), 3×3 majority filter, aggregation from 30 m to 150 m.

## A3. Preprocessing

1. **Caching:** depth (cm) and speed (cm/s) are stored as **int16** in 24-step chunks, with negative values clipped to 0.
2. **Static channel normalisation (Bangkok, 10 channels, in this order):**
   1. `sign(dem)·log1p(|dem|)`
   2. the same for `dem_90m_burned_m`
   3. `(manning_n − 0.06) / 0.03`
   4. `(curve_number − 80) / 15`
   5. `log1p(dist_to_coast_km) − 2`
   6. `clip(dem − gauss(dem, σ=3), −5, 5)` (local relief)
   7. `clip(dem − gauss(dem, σ=15), −10, 10) / 2` (regional relief)
   8. constant 1
   9. x coordinate scaled to [−1, 1]
   10. y coordinate scaled to [−1, 1]

   Cells outside the domain are set to 0, and NaN values are replaced with the median.
   Hat Yai replaces the burned DEM and coast distance with `lake_mask`, and adds relief at `σ=40` (`clip(±40)/10`).
3. **Targets:** `y = log1p(10 × metres)` for both depth and speed. The inverse is `expm1(y)/10`, clamped at 0 or above.
4. **Forcing features** are standardised with the mean and standard deviation of the **training scenarios only** (std + 1e-6).
5. **Split by scenario**, not by time, so no information leaks between train and test.
6. **Sampling:** each (scenario, step) pair is drawn with probability ∝ `T_s^−0.5`, so long events don't dominate.
7. **No data augmentation.**

## A4. Model: `UNetFiLM`

**Forcing vector** (`gdim` = 25 for Bangkok, 16 for Hat Yai):

| # | Feature |
|---|---|
| 1–10 | `log1p` trailing rain sums over 1, 2, 4, 8, 12, 24, 48, 96, 192 and 384 steps (15 min to 96 h) |
| 11 | `log1p` cumulative rain |
| 12 | `log1p` running maximum of rain intensity |
| 13 | `log1p` maximum rain over the last 24 steps |
| 14 | `log1p(t·0.25)/5` (time since start) |
| 15 | Hours since the last rain ≥ 0.5 mm, capped at 72 h, divided by 24 |
| 16–19 | Tide now and at lags of 4, 12 and 24 steps (Bangkok) |
| 20–25 | Tide maximum and mean over 24, 48 and 96 steps (Bangkok) |
| 16 (Hat Yai) | `log1p(antecedent runoff mm)` |

**Architecture:**

```
g = MLP(gdim → 128 → 128, SiLU)                      # forcing embedding
x = Conv3x3(cin=10 → 32)                             # stem
Encoder: Block(32) → pool → Block(64) → pool → Block(128) → pool → Block(192) → pool → Block(256)
Mid:     Block(256, dilation=2) → Block(256, dilation=4)
Decoder: up×2 + skip → Block(192) → Block(128) → Block(64) → Block(32)   (nearest upsampling)
Head:    Conv1x1(32 → 2)  → [log-depth, log-speed]

Block(c): Conv3x3 → GroupNorm(8) → SiLU → Conv3x3 → GroupNorm(8)
          → FiLM: (scale, shift) = Linear(128 → 2c)(g);  h = h·(1+scale) + shift
          → + residual (1×1 conv if the channel count changes) → SiLU
```

## A5. Loss and metrics

- **Loss** (computed on log-transformed values):
  `w = mask · (1 + 4·[depth ≥ 0.15 m])`
  `L = Σ w·[(d̂ − d)² + 0.5·(ŝ − s)²] / Σ w`
- **Metrics** (threshold THR = 0.15 m):
  - error: RMSE, MAE, bias, RMSE on wet cells, RMSE of a zero-prediction baseline, speed RMSE;
  - flood extent: CSI = hits / (hits + misses + false alarms), POD, FAR;
  - peak flooded area error (%), and RMSE and CSI of the maximum depth over the event.

## A6. Hyperparameters

| Parameter | Value |
|---|---|
| Optimizer | AdamW, lr **2e-3**, weight_decay **1e-4**, default betas |
| Scheduler | OneCycleLR (max_lr = lr, pct_start **0.05**) |
| Steps | **7000** |
| Batch size | **4** random (scenario, step) pairs |
| Gradient clipping | max norm **1.0** |
| Seed | 0 (torch and numpy) |
| Precision | bf16 autocast on CUDA or MPS |
| Checkpoint | Final weights only. No early stopping; the test loss is logged every 1000 steps. |
| Wet threshold | 0.15 m |
| Wet-cell loss weight | ×5 (1 + 4) |
| Speed loss weight | 0.5 |
| Padding | Multiple of 16 |
| Training time | 59.4 min for Bangkok, 22.3 min for Hat Yai (RTX 4060 Laptop, 8 GB) |

Dashboard and operations constants:

- warning levels: watch 0.10 m, warning 0.15 m, severe 0.30 m;
- district disc radius 1.5 km, district depth taken at the 75th percentile;
- patches smaller than 50 cells (wet at ≥ 0.10 m) are dropped;
- demo storm bursts are capped at 20 mm per 15 min;
- a dry-weather baseline (72 h with no rain) is subtracted from all depths;
- vulnerability score = 0.5·rank(−elevation) + 0.3·rank(CN) + 0.2·rank(−coast distance). Hat Yai uses 0.625 and 0.375 and drops the coast term.

## A7. Results

| City / set | RMSE (m) | Wet RMSE (m) | CSI | POD | FAR | Peak area error |
|---|---|---|---|---|---|---|
| Bangkok train | 0.0081 | 0.0237 | 0.950 | 0.959 | 0.011 | −1.9% |
| **Bangkok test** | **0.0136** | **0.0367** | **0.907** | 0.918 | 0.014 | −6.2% |
| Hat Yai train | 0.0142 | 0.0346 | 0.928 | – | – | −0.3% |
| **Hat Yai test** | **0.0457** | **0.1739** | **0.600** | 0.831 | 0.291 | **+46.6%** |

Hat Yai **overfits**: the gap between training and test results is large, and the model over-predicts flooded area (S2 +145%, FAR 0.64). Hyderabad will face the same inland problems, so plan for them (Part C).

## A8. Commands

```bash
pip install -r requirements.txt            # install CUDA torch from pytorch.org first
python flood_surrogate.py cache  --city bangkok
python flood_surrogate.py train  --city bangkok --steps 7000 --batch 4 --lr 2e-3 --holdout S2,D4,L3,M3
python flood_surrogate.py eval   --city bangkok
python flood_surrogate.py serve  --port 8000 [--cities hatyai]
python flood_surrogate.py worker            # one forecast cycle
```

Dependencies: numpy ≥ 2.0, pandas ≥ 2.2, xarray ≥ 2024.1, netCDF4 ≥ 1.7, scipy ≥ 1.13, matplotlib ≥ 3.9, pillow ≥ 10, torch ≥ 2.6, rasterio ≥ 1.4, pyproj ≥ 3.6, pyyaml ≥ 6, eccodes ≥ 2.38.

## A9. Known issues in the repository

1. The ANUGA simulation files and `build_dataset.py` are missing, so the data cannot be regenerated from the repository alone.
2. The cache arrays are Git LFS pointers. Run `git lfs pull`.
3. X2 is D1 × 1.25. For Hat Yai, X2 is in training and D1 is in testing, which is **possible test leakage**.
4. The Hat Yai live forecast uses antecedent runoff = 0 (always dry ground), even though the model was trained with it.
5. The Manning n and CN values are not documented anywhere.
6. Only 4 test events per city, no cross-validation, and no hyperparameter search.
7. Rain is spatially uniform. That is acceptable for flat Bangkok but **not for Hyderabad**, where convective cells are only 5–15 km across.

---

# PART B: Building a Hyderabad flood surrogate

## B1. Bangkok vs Hyderabad: what changes

| Aspect | Bangkok | Hyderabad | Consequence |
|---|---|---|---|
| Terrain | Flat delta, about 0–5 m | Deccan plateau, rocky granite, about 480–650 m *(verify)*, with steep local relief | Use relief at σ = 40, slope, HAND and flow accumulation. Water flows quickly into low spots. |
| Boundary driver | Tide (Gulf of Thailand) | **No tide.** Musi River inflow and **reservoir releases** (Osman Sagar/Gandipet, Himayat Sagar) | Replace the tide features with release and inflow features. |
| Storage | Canals (khlongs), pumps | **Hundreds of lakes and tanks (cheruvus) in cascades**, Hussain Sagar, nalas | Add lake masks, full-tank levels and outlet capacities. Model lake overflow cascades. |
| Drainage | Pumped canal network | Storm-water drains and nalas, often undersized or encroached | Add drain-capacity and distance-to-drain layers. Burn nalas into the DEM. |
| Soils | Marine clay | Red sandy loams (hydrologic soil group B/C), black cotton soils (D), exposed rock (D) | Curve Number varies a lot. Antecedent moisture matters. |
| Rain regime | Monsoon plus tropical storms | SW monsoon (Jun–Sep), NE monsoon and cyclone remnants (Oct–Nov, e.g. Oct 2020), intense convective cloudbursts | **Spatially varying rain is needed.** Also include short, intense bursts. |
| Template in repo | Bangkok | **Hat Yai** (inland, antecedent runoff, lake mask) | Copy the Hat Yai code path. |
| CRS | EPSG:32647 (UTM 47N) | **EPSG:32644 (UTM 44N)** | Reproject every layer. |

## B2. Domain definition

| Parameter | Recommended value |
|---|---|
| Region | GHMC area plus a buffer up to the Outer Ring Road. A larger HMDA domain is possible later. |
| Approximate bounding box | lon **78.20–78.70 E**, lat **17.20–17.65 N** *(verify against a GHMC boundary shapefile)* |
| Physical size | About 53 km × 50 km |
| CRS | EPSG:32644 |
| Grid, v1 (same as the repository) | **150 m**: about 355 × 333 cells, padded to **368 × 336** (multiple of 16). Fast and fits in 8 GB. |
| Grid, v2 (recommended) | **50 m**: about 1060 × 1000, padded to 1072 × 1008. Train on 256–512 px patches. |
| Grid, v3 (street level) | 10–30 m, trained in tiles. Needs a good DEM (LiDAR or CartoDEM). |
| Time step | 15 min (keep). Use 5 min if you model cloudbursts. |
| Hydrologic boundary | Put the domain edge on **catchment divides** where possible, and model the Musi inflow at the west edge as an **inflow boundary** (the reservoir releases). |

> 150 m cells are coarse for a city: one cell can contain several streets. Start at 150 m to get the pipeline working, then move to 50 m.

## B3. Data checklist and sources

### B3.1 Static, spatial data

| Layer | Required? | Source (free unless noted) | Resolution | Used for |
|---|---|---|---|---|
| DEM | **Required** | **FABDEM** (Copernicus with buildings and forest removed; best free option for urban areas), Copernicus GLO-30, **CartoDEM** (NRSC Bhuvan), ALOS AW3D30, SRTM. LiDAR from GHMC or Survey of India if available. | 30 m | elevation, relief, slope, HAND |
| Drainage-burned DEM | **Required** | Burn OSM waterways plus GHMC nalas into the DEM (lower by 1–3 m) | Model grid | channel connectivity |
| Land use / land cover | **Required** | **ESA WorldCover 10 m**, Dynamic World, ESRI LULC 10 m, Bhuvan LULC | 10 m | Manning n, CN, imperviousness |
| Imperviousness / built-up | Strongly recommended | GHSL built-up surface, Google Open Buildings, Microsoft building footprints | 10–100 m | runoff, roughness |
| Soils (hydrologic soil group) | **Required** | **HYSOGs250m** (ORNL DAAC), SoilGrids 250 m, NBSS&LUP soil maps, FAO HWSD | 250 m | Curve Number |
| Lakes and water bodies | **Required** | HMDA lake inventory *(verify availability)*, Bhuvan water bodies, **JRC Global Surface Water**, OSM | 10–30 m | lake mask, storage |
| Lake full-tank level (FTL) and outlet elevations | Strongly recommended | HMDA/Irrigation Department FTL maps *(verify)*. Otherwise estimate from the DEM plus the JRC maximum extent. | – | lake overflow |
| Storm drains and nalas | Strongly recommended | GHMC storm-water drain network (Strategic Nala Development Programme) *(request)*, OSM `waterway=drain/canal/stream` | vector | burned DEM, drain capacity, distance to drain |
| Road network | Optional | OSM | vector | flow paths, roughness |
| Admin boundaries | For the dashboard | GHMC zones, circles and wards | vector | district statistics (replaces Bangkok khets) |

### B3.2 Forcing, time-series data

| Data | Required? | Source | Notes |
|---|---|---|---|
| Historical rain (gauges) | **Required** | **TGDPS** (Telangana Development Planning Society, formerly TSDPS) automatic weather stations, very dense in GHMC; IMD Begumpet and Hakimpet; IMD AWS | Best for real events. Request 15-min or hourly records. |
| Historical rain (gridded) | **Required** | **GPM IMERG** (30 min, 0.1°), IMD gridded 0.25° (daily), ERA5-Land (hourly, 0.1°) | Fills gaps and gives spatial patterns |
| Weather radar | Nice to have | IMD Doppler radar, Hyderabad *(verify access)* | Best source for the spatial structure of convective cells |
| IDF curves | **Required** for design storms | IMD or published Hyderabad IDF studies; derive from TGDPS records | Return periods 2, 5, 10, 25, 50 and 100 years |
| Reservoir releases | **Required** | HMWSSB and Irrigation Department gate operations for Osman Sagar and Himayat Sagar *(request)*; news reports for 2020 and 2022 | Replace the Bangkok tide features |
| Musi River stage and discharge | Recommended | Central Water Commission gauges, state irrigation department | Inflow boundary and validation |
| Antecedent moisture | **Required** | 5-day antecedent rain from gauges or IMERG; SMAP / ERA5-Land soil moisture | Sets AMC I/II/III and the starting CN |
| Live forecast | For operations | NOAA GFS (already supported), ECMWF open data, IMD NCUM / WRF | `weather_gfs.py` works by changing the bounding box |

### B3.3 Observations for validation and calibration

| Data | Source |
|---|---|
| Waterlogging hotspots | GHMC and Traffic Police lists of known waterlogging points; GHMC complaint data |
| Event flood extents | **Sentinel-1 SAR** (useful for the Musi floodplain and open land, mostly blind in dense built-up areas), Sentinel-2 or Planet after the event |
| Depth evidence | Photos and news reports with water-depth estimates, crowdsourced reports, CCTV (Hyderabad traffic cameras, subject to legal clearance as in the repository's legal gate) |
| Key historical events | **Oct 13–14 2020** (severe; deep depression), Sep–Oct 2016, Jul 2022, Sep 2023 *(verify dates and rain totals from TGDPS)* |

## B4. Static layers file for Hyderabad: `data/hyderabad/static_layers_150m.nc`

Use the same variable naming as the repository so the loader works unchanged. Add the extras gradually.

| Variable | Units | Normalisation for the network (suggested) | Status |
|---|---|---|---|
| `dem_m` (pit-filled) | m | `(dem − mean)/std`. Hyderabad sits at about 500 m, so signed log1p gives almost no contrast. Use **z-score** or **dem − domain minimum**. | core |
| `dem_burned_m` | m | same as dem | core |
| `manning_n` | s·m^-1/3 | `(n − 0.06)/0.03` | core |
| `curve_number` (AMC II) | – | `(CN − 80)/15` | core |
| `lake_mask` | 0/1 | as is | core (Hat Yai style) |
| `domain_mask` | 0/1 | the loss is masked by it | core |
| relief σ = 3, 15, 40 | m | clip ±5, ±10/2, ±40/10 | core (Hat Yai style) |
| `hand_m` | m | `log1p(HAND)` | **new, high value** |
| `log_flow_acc` | log(cells) | standardise | **new, high value** |
| `slope_deg` | ° | /10 | new |
| `twi` | – | standardise (TWI = ln(a / tan β)) | new |
| `imperv_frac` | 0–1 | as is | new |
| `dist_to_drain_m` | m | `log1p(d)/5` | new |
| `drain_capacity_mmph` | mm/h | /50 | new, if GHMC data is available |
| `lake_ftl_m` / `lake_depth_capacity` | m | standardise | new |
| `building_frac` | 0–1 | as is | new |
| constant, `x`, `y` | – | 1, [−1, 1], [−1, 1] | core |

## B5. Parameter lookup tables

### B5.1 Manning's n by land cover (2-D overland flow)

| ESA WorldCover class | Manning's n (typical) | Range |
|---|---|---|
| Built-up (dense) | 0.10 | 0.05–0.15 (buildings act as roughness at 50–150 m) |
| Roads / paved (if mapped separately) | 0.016 | 0.013–0.02 |
| Tree cover | 0.10 | 0.08–0.15 |
| Shrubland | 0.06 | 0.04–0.08 |
| Grassland | 0.035 | 0.03–0.05 |
| Cropland | 0.04 | 0.035–0.05 |
| Bare / rock outcrop | 0.03 | 0.025–0.035 |
| Permanent water | 0.03 | 0.025–0.035 |
| Herbaceous wetland | 0.07 | 0.05–0.10 |

Average over each model cell **using area weights**, or better, use an equivalent n derived from conveyance.

### B5.2 SCS Curve Number (TR-55, AMC II), by hydrologic soil group (HSG)

| Land cover | A | B | C | D |
|---|---|---|---|---|
| Impervious (roofs, roads) | 98 | 98 | 98 | 98 |
| Commercial / dense urban (85% impervious) | 89 | 92 | 94 | 95 |
| Residential, high density (65% impervious) | 77 | 85 | 90 | 92 |
| Open space, good condition | 39 | 61 | 74 | 80 |
| Cropland (row crops) | 67 | 78 | 85 | 89 |
| Woods, good condition | 30 | 55 | 70 | 77 |
| Bare soil / rock | 77 | 86 | 91 | 94 |
| Water | 100 | 100 | 100 | 100 |

Hyderabad: red sandy loams are mostly HSG **B/C**, black cotton soils and exposed rock are **D** *(verify with HYSOGs250m)*.

**Antecedent moisture adjustment** (Chow et al. / Hawkins):
- AMC I (dry): `CN_I = 4.2·CN_II / (10 − 0.058·CN_II)`
- AMC III (wet): `CN_III = 23·CN_II / (10 + 0.13·CN_II)`
- For the growing season, use AMC I if the previous 5 days of rain total < 35.6 mm, and AMC III if > 53.3 mm.

## B6. Forcing features and scenario design

### B6.1 Forcing vector for Hyderabad (replaces the tide features)

Keep the 15 rain features (#1–15 from A4), and add:

| # | Feature | Why |
|---|---|---|
| 16 | `log1p(antecedent rain over 5 days, mm)` | soil wetness (AMC) |
| 17 | `log1p(antecedent runoff mm)` (Hat Yai feature) | initial wetness of the ground and lakes |
| 18 | Osman Sagar release now (m³/s, log1p) | Musi flow |
| 19 | Himayat Sagar release now (m³/s, log1p) | Musi flow |
| 20–23 | Release maximum and mean over 24 and 96 steps | lag in river response |
| 24 | Initial lake fill fraction (domain mean, 0–1) | storage left before lakes overflow |
| 25 | Rain spatial centroid x and y, or a rain-anisotropy index | where the storm hit (if rain is non-uniform) |

> **Important upgrade:** for Hyderabad, also feed **rain as spatial channels**: 4–6 maps of trailing rain sums, for example over 1, 4, 12 and 48 steps. This removes the uniform-rain assumption (Part C3).

### B6.2 How many scenarios, and which kinds

The repository used 17 (Bangkok) and 15 (Hat Yai). Hat Yai's poor test score shows that is **too few** for an inland city. Target **50–100 ANUGA runs**:

| Class | Count | Description |
|---|---|---|
| S (short convective) | 12–20 | 1–6 h bursts, 30–120 mm, peaks of 20–40 mm per 15 min. Cloudburst type. |
| D (day-long) | 10–15 | 12–36 h monsoon days, 50–200 mm |
| L (long, multi-day) | 8–12 | 3–7 day monsoon spells |
| M (major historical) | 6–10 | Oct 2020, Sep 2016, Jul 2022, Sep 2023 and similar, at full length |
| R (design storms) | 10–18 | IDF-based storms (2, 5, 10, 25, 50, 100 yr × 1, 3, 6, 24 h duration), shaped with Huff curves or the alternating block method |
| X (stress / scaled) | 4–8 | Historical events × 1.2–1.5, to cover beyond the observed record. **Don't put the parent event in the test set.** |
| Dry / release-only | 2–4 | No rain, high reservoir releases only. Musi river flooding. |

Vary across runs:
- the **antecedent condition** (AMC I, II, III);
- the **reservoir release** (0 to the highest recorded);
- **initial lake levels**;
- **rain spatial pattern**: uniform, a moving storm cell, or real IMERG or radar fields.

**Split rules:**
- split by event;
- keep at least one event of each class in the test set;
- keep scaled copies (X) and their parent events on the **same side** of the split;
- better still, use **k-fold by event class** (C11).

### B6.3 Building design storms

- **IDF relation** (power form): `i = a·T^m / (t_d + b)^n`. Here `i` is intensity in mm/h, `T` is return period in years, and `t_d` is duration in minutes. Fit `a`, `b`, `m` and `n` to TGDPS or IMD annual maxima with a **Gumbel (EV-I)** or GEV distribution.
- **Alternating block method:**
  1. Compute depth for durations of Δt, 2Δt, …
  2. Take the differences to get the increments.
  3. Arrange the increments around the peak, which goes at about 35–50% of the duration for convective storms.
- **Huff curves:** first quartile (front-loaded) for convective storms, second or third quartile for frontal or monsoon storms.

## B7. Running the hydrodynamic simulator (creating the training truth)

### B7.1 Choice of engine

| Engine | Pros | Cons |
|---|---|---|
| **ANUGA** (used in the repository) | Python, open source, unstructured mesh, handles wet/dry fronts and rain operators | CPU-heavy (MPI parallel), so many runs take time |
| HEC-RAS 2D | Industry standard, rain-on-grid, GPU option in newer versions | Windows GUI; harder to script, though possible via HDF5 and the `rashdf` library |
| LISFLOOD-FP | Very fast (local-inertial, GPU version), simple raster input | Simpler physics, needs a raster grid |
| PCSWMM / SWMM + 2-D | Real pipe and drain networks (1-D/2-D coupling) | Needs drain network data; commercial for 2-D |
| TELEMAC-2D, Iber, MIKE+ | Accurate | Learning curve, licensing (MIKE) |

Recommendation: stay with **ANUGA** so the repository's loaders work, or use **LISFLOOD-FP GPU** to generate many more scenarios cheaply.

### B7.2 ANUGA setup checklist

1. **Mesh:**
   - fine triangles (≤ 50 m² … 2,500 m²) along nalas, lake edges and low-lying areas;
   - coarser triangles elsewhere;
   - use `breaklines` along drains and lake bunds.
2. **Elevation:** the burned DEM, interpolated to mesh centroids.
3. **Friction:** the `manning_n` raster.
4. **Rain:**
   - net (excess) rain, computed per cell with SCS-CN or Green-Ampt, is the simplest choice;
   - alternatively apply gross rain and add an infiltration sink operator;
   - use a rate operator driven by a time-varying field to allow **spatially varying** rain.
5. **Lakes:**
   - start them at the event's initial level;
   - represent the outlet weir or spillway at its crest elevation, either in the DEM or as an operator;
   - for Hussain Sagar and the big tanks, a level-pool (Modified Puls) sub-model is acceptable (C7.7).
6. **Drains:** add a **sink term** of drain capacity in mm/h for cells with a drain, up to the capacity, so the surface model does not over-flood (C7.9).
7. **Boundaries:**
   - inflow hydrograph for the Musi below the reservoirs (inlet operator);
   - transmissive or outflow boundary at the downstream (east) Musi exit;
   - reflective boundary on catchment divides.
8. **Output:**
   - every 15 min, interpolate to the regular 150 m (or 50 m) grid in EPSG:32644;
   - write netCDF with `depth_cm`, `speed_cms`, `rain_mm_per_15min_areal` (or a rain field), `elapsed_h`, the `start_local` attribute and antecedent values, matching the Hat Yai format;
   - **also save the velocity components `u_cms` and `v_cms` and the water surface elevation `wse_m`.** The repository stores only speed, but the 3D stages need direction and level to pass boundaries to finer models (Part E).
9. **Spin-up:** run 24 h of dry weather (releases only) first, and use the final state as the initial condition. The repository subtracts a dry baseline for the same reason.
10. **Mass balance check:** volume in (rain + inflow) − volume out − infiltration − change in storage should be within 1% for every run. Reject runs that fail.

### B7.3 Storage estimate

At 150 m, about 355 × 333 cells × 2 variables × 2 bytes (int16) ≈ **0.47 MB per step**. 80 runs × 300 steps on average ≈ **11 GB**. At 50 m it is about 9 times more, so store it in chunked compressed Zarr.

## B8. Code changes to add `hyderabad` (following the Hat Yai pattern)

1. **`configs/cities.yaml`:** add an entry with the name, bounding box `[78.20, 17.20, 78.70, 17.65]`, CRS EPSG:32644, a pointer to the static file and timezone **Asia/Kolkata (UTC+5:30)**.
2. **`flood_surrogate.py`:**
   - city constants: run directory pattern, `PAD_H, PAD_W` (368, 336 at 150 m), `TEST_SCENARIOS`, `CLASS_ORDER` (add R for design storms);
   - static channel builder: copy the Hat Yai version, **change the DEM normalisation to a z-score**, and add HAND, flow accumulation, imperviousness and distance to drain (`cin` becomes about 14–16);
   - forcing builder: the Hat Yai 16 features plus the release and antecedent features (`gdim` becomes about 24);
   - `build_cache`: read your netCDF variable names.
3. **`dashboard.py`:**
   - district list: GHMC wards or circles from GeoJSON (as with Hat Yai's `districts.json`);
   - vulnerability: inland formula `0.625·rank(−elev) + 0.375·rank(CN)`, or add rank(−HAND);
   - **pass the real antecedent runoff** to live forecasts (fixes repository bug A9-4).
4. **`weather_gfs.py`:** change the bounding box and timezone. GFS rain alone underestimates convective storms, so consider IMD or ECMWF.
5. **Thresholds:** keep watch 0.10, warning 0.15 and severe 0.30 m, or align them with GHMC's operational levels.

## B9. Train, evaluate, serve

```bash
git lfs install && git clone <repo> && cd bangkok-flood-surrogate && git lfs pull
pip install -r requirements.txt
python flood_surrogate.py cache --city hyderabad
python flood_surrogate.py train --city hyderabad --steps 15000 --batch 4 --lr 1e-3 --holdout S2,D3,L2,M2,R5
python flood_surrogate.py eval  --city hyderabad
python flood_surrogate.py serve --cities hyderabad
```

Expected compute on an 8 GB GPU at 150 m: about 0.2 s per step, so roughly 50 min for 15k steps. At 50 m, use 256–384 px patches with batch 8.

## B10. Real-world validation

1. **Hotspot check:** for the October 2020 event, test whether the model's wet cells (≥ 0.15 m) hit the GHMC known waterlogging points. Report POD.
2. **SAR check:** compare the Sentinel-1 flooded fraction with the model's maximum-depth map **outside** built-up cells (CN < 90; see `URBAN_CN` in the repository).
3. **Photo and news depth:** compare the model's depth ± uncertainty with the reported depth (uncertainty = max(0.10 m, 0.25 × depth), as in `calibration.py`).
4. Only then use the repository's self-calibration (`calibration.py`):
   - 300 steps at lr 5e-5;
   - promote a new model only if the validation score improves by more than 0.002 **and** the RMSE against ANUGA stays within max(1.5× the current RMSE, current + 0.005).

---

# PART C: How to make it better

## C1. What is limiting the current model

| Symptom (from the repository's metrics) | Likely cause | Fix (section) |
|---|---|---|
| Hat Yai test CSI 0.60 vs train 0.93 | Too few events (11), events too similar, no regularisation, no early stopping | more scenarios (B6.2), augmentation and early stopping (C6) |
| Large false alarms (FAR 0.29, S2 peak area +145%) | Model can't tell small convective storms from big ones; uniform rain; dry soil state unknown | spatial rain channels, antecedent features, focal/Dice loss (C3, C6) |
| Bangkok D4 and L3 peak area −10% | Under-predicted extent on slow, long events | longer rain windows, temporal model (C4) |
| No uncertainty | Single deterministic model | ensembles or a diffusion model (C10) |
| Physically odd outputs are possible (water on ridges, mass not conserved) | Pure data-driven loss | physics-informed losses and HAND gating (C8) |

## C2. Data improvements (largest gains first)

1. **More and more varied simulations:** 50–100 runs covering storm types, antecedent conditions, releases and lake levels (B6.2). Diversity matters more than run length.
2. **Spatially varying rain** from IMERG, radar or synthetic moving storm cells. Hyderabad storms are local.
3. **Better DEM:** FABDEM or LiDAR, nalas burned in, and **culverts and bridges opened** so roads don't act as fake dams.
4. **Drain representation:** a sink by capacity, or 1-D/2-D coupling with SWMM.
5. **Higher resolution** (50 m, then 10–30 m) with patch training.
6. **Multi-fidelity data:** many cheap low-resolution runs plus a few high-resolution ones. Train on both, with a flag for fidelity.
7. **Real-event calibration of the simulator itself**, adjusting Manning n and CN against Oct 2020 evidence, *before* training the surrogate. A surrogate can only be as good as its truth.

## C3. Input and feature improvements

| Add | How |
|---|---|
| Spatial rain channels | Trailing sums over 1, 4, 12 and 48 steps as **image channels**, concatenated with the static maps (`cin` grows by 4). Keep FiLM for global quantities. |
| HAND (height above nearest drainage) | Compute with WhiteboxTools / pysheds. One of the strongest predictors of flooding in hilly cities. |
| Flow accumulation (log), slope, TWI | From the filled DEM (D8 or D-infinity) |
| Lake state | Initial fill fraction per lake, spread as a map |
| Previous depth (autoregressive mode) | Feed `h(t−1)` as a channel (C4.3). It makes long-event dynamics much easier to learn. |
| Basin or sub-catchment ID embedding | Small learned embedding per sub-basin, broadcast spatially (C9) |
| Cyclical time features | Not needed. Flooding does not depend on clock time. |

DEM normalisation: replace `sign·log1p(dem)` with `(dem − dem_min)/σ` or `dem − gauss(dem, 100 px)`. Hyderabad is at about 500 m, where log1p compresses everything.

## C4. Model architecture options

### C4.1 Comparison

| Model | Type | Strengths | Weaknesses | When to use |
|---|---|---|---|---|
| **U-Net + FiLM** (current) | CNN, direct per-step prediction | Fast, simple, proven (Bangkok CSI 0.91) | No temporal memory except the hand-made features; deterministic | Baseline (v1) |
| **Attention U-Net** | CNN + attention gates on skips | Focuses on flood-prone areas, cuts false alarms | Slightly slower | Easy first upgrade |
| **Residual / ConvNeXt U-Net** | Modern CNN blocks (7×7 depthwise, LayerNorm) | Better accuracy per parameter, wider receptive field | Needs tuning | Upgrade 2 |
| **U-Net++ / U-Net 3+** | Nested or dense skips | Sharper boundaries | Memory heavy | When flood-edge accuracy matters |
| **Swin-UNet / UNETR** | Transformer encoder | Long-range interactions (upstream rain to downstream flood) | Data hungry; needs at least 50 runs | With large datasets |
| **ConvLSTM / ConvGRU U-Net** | Recurrent spatiotemporal | Learns storage and recession; good for multi-day events | Sequential and slower; error builds up over time | Long events (L, M) |
| **3-D (space-time) U-Net** | Convolutions over (t, y, x) windows | Predicts a whole hydrograph block at once | Memory | Short-event nowcasting |
| **Fourier Neural Operator (FNO / U-FNO)** | Neural operator | Works across resolutions (train at 150 m, run at 50 m), global receptive field, built for PDEs | Struggles with sharp wet/dry fronts; periodic boundary artefacts (pad the input) | Research upgrade |
| **DeepONet** | Operator network | Handles arbitrary query points | Lower accuracy on complex 2-D fields | Point forecasts at sensors |
| **MeshGraphNets / GNN** | Graph on the simulator mesh | Uses ANUGA's unstructured mesh directly; follows drains and nala topology | Complex; slower to train | 1-D drain + 2-D surface coupling |
| **Diffusion model (conditional)** | Generative | Gives **probabilistic** flood maps (ensembles) | Slow to sample (use few-step samplers) | Uncertainty and risk products |
| **Gradient boosting (XGBoost / LightGBM per cell)** | Tabular | Strong baseline, easy to interpret, little data needed | No spatial coupling | Sanity check and baseline |
| **Hybrid physics + ML** | Fast physics model (CA or local-inertial at coarse resolution) + ML correction | Physically consistent, generalises to unseen storms | Two components to maintain | Best long-term option |

### C4.2 Recommended path

1. **v1:** the repository's U-Net + FiLM with the Hyderabad features. Get a baseline score.
2. **v2:**
   - ConvNeXt or Attention U-Net blocks;
   - spatial rain channels;
   - HAND, flow accumulation and slope;
   - focal/Dice loss and early stopping.
3. **v3:**
   - autoregressive residual mode (C4.3) or a ConvGRU bottleneck for memory;
   - physics losses (C8);
   - a deep ensemble of 5 models.
4. **v4:** hybrid model. A coarse local-inertial model run on the GPU, with an ML model that upsamples and corrects it (super-resolution and correction).

### C4.3 Autoregressive residual mode (better memory)

```
h(t+1) = h(t) + Δĥ,   where Δĥ = Net( static, h(t), rain_maps(t−k..t), g(t) )
```

- **Pushforward / rollout training:** unroll 4–8 steps during training, back-propagate through 1–2 of them, and add noise (σ ≈ 1 cm) to `h(t)` so the model learns to recover from its own errors.
- Keep the repository's **direct** mode as a fallback, or blend the two: direct mode for the peak, autoregressive for the recession.

## C5. U-Net specific upgrades

| Upgrade | Detail | Suggested value |
|---|---|---|
| Depth and width | 5 levels: 32, 64, 128, 192, 256 (current). Try 48, 96, 192, 288, 384 if there is enough data. | ×1.5 width |
| Normalisation | GroupNorm(8) (keep). Use LayerNorm for ConvNeXt blocks. | – |
| Dilated bottleneck | Dilations 2 and 4 (current). Add 8 at 50 m resolution. | 2, 4, 8 |
| Attention gates | On every skip connection | – |
| Self-attention at the bottleneck | One or two transformer blocks at 1/16 resolution | 4–8 heads |
| FiLM | Keep. Also condition the stem and head. Try **cross-attention** over the forcing sequence instead of fixed windows. | – |
| Upsampling | Nearest (current). Try bilinear followed by a 3×3 conv to reduce checkerboard artefacts. | – |
| Output head | 2 channels (depth, speed). Add a **wet/dry probability** channel (sigmoid) and multiply: `depth = P(wet) · depth_if_wet`. This sharply reduces false alarms. | 3 channels |
| Output constraint | Softplus on depth (non-negative); zero inside lakes (Hat Yai) | – |
| Dropout | Spatial dropout 0.1 in the decoder (regularisation and MC-dropout uncertainty) | 0.05–0.2 |
| Stochastic depth | 0.1 for ConvNeXt blocks | 0.05–0.2 |

## C6. Training improvements

### C6.1 Loss function

```
L = L_depth + 0.5·L_speed + λ_wet·L_wet + λ_phys·L_phys
```

- **L_depth:** weighted MSE in log space (current), or **Huber** (δ = 0.1 in log units) to resist outliers.
- **Wet weighting:** current is `1 + 4·[d ≥ 0.15]`. Also up-weight **wet/dry edges** (cells where the true or predicted wet state differs within 3 cells) by ×3.
- **L_wet:** binary cross-entropy or **focal loss** (γ = 2) on the wet probability head, plus **soft Dice or Lovász** on the extent at 0.15 m. This optimises CSI directly.
- **Peak-area penalty:** `|Σ σ((d̂−0.15)/0.02) − Σ[d ≥ 0.15]| / N`. A differentiable flooded-area count; it targets the Hat Yai +46% problem.
- **L_phys:** see C8.

### C6.2 Optimisation and schedule

| Parameter | Current | Recommended range |
|---|---|---|
| Optimizer | AdamW | AdamW (keep); try Lion with lr ÷ 3–10 |
| lr | 2e-3 | 5e-4 – 2e-3 (search) |
| weight_decay | 1e-4 | 1e-4 – 5e-2 (raise it if the model overfits) |
| Schedule | OneCycle, pct_start 0.05 | OneCycle with pct_start 0.05–0.1, or cosine with 500 warm-up steps |
| Steps | 7000 | 10k–30k, with early stopping |
| Batch | 4 | 4–16; use gradient accumulation if memory is short |
| Grad clip | 1.0 | 0.5–1.0 |
| EMA of weights | none | **0.999** (cheap, usually +1–3% CSI) |
| Precision | bf16 | bf16 (keep) |
| Seeds | 1 | 3–5 (report mean ± std) |

### C6.3 Sampling, augmentation and validation

- **Sampling:**
  - keep the `T^−0.5` event weighting, and **over-sample steps near the rain peak and the flood peak** (×3);
  - in each batch, mix 25% dry or recession steps so the model learns when to predict *no* flooding.
- **Augmentation** (only physically valid kinds):
  - scale rain by 0.8–1.2 *only* if you also regenerate the truth; otherwise **do not** scale rain;
  - random crops / patches, which helps the model generalise across space;
  - **do not flip or rotate.** The DEM, flow direction and lakes are fixed in space, so flipped samples would be physically wrong unless every channel is flipped consistently, and even then the boundary conditions change. Patch cropping is safer.
  - add small noise to the forcing features (σ = 0.02 in standardised units).
- **Early stopping:** keep a **validation set of events separate from the test set**. Save the checkpoint with the best validation CSI. The repository only saves the final weights.
- **Hyperparameter search:** Optuna, 30–60 trials, objective = validation CSI − 0.5 × |peak area error|.

## C7. Physics and mathematical algorithms

These are the equations behind the simulator, plus algorithms you can use for features, physics losses or hybrid models.

### C7.1 2-D shallow-water equations (SWE): what ANUGA solves

Mass:
```
∂h/∂t + ∂(hu)/∂x + ∂(hv)/∂y = R − I − S_drain
```
Momentum (x; y is analogous):
```
∂(hu)/∂t + ∂(hu² + ½gh²)/∂x + ∂(huv)/∂y = −gh ∂z/∂x − g n² u√(u²+v²) / h^(1/3)
```
Here:
- `h` is depth, `u, v` are velocities and `z` is the bed elevation;
- `R` is rain rate, `I` is infiltration and `S_drain` is drain removal;
- `n` is Manning's coefficient.

Stability (CFL condition): `Δt ≤ C·Δx / (|u| + √(gh))` with C ≈ 0.7–0.9.

### C7.2 Simpler approximations (faster physics, or hybrid base models)

| Approximation | Equation | Use |
|---|---|---|
| **Local inertial** (Bates et al. 2010, LISFLOOD-FP) | `q^{t+Δt} = [q^t − gh_f Δt ∂η/∂x] / [1 + g n² Δt |q^t| / h_f^{7/3}]` | 10–100× faster than full SWE; ideal for generating many training runs or as a hybrid base |
| **Diffusive wave** | Drop the inertia terms: `q = −(h^{5/3}/n)·sign(∂η/∂x)·√|∂η/∂x|` | Flat urban terrain |
| **Kinematic wave** | Friction slope = bed slope | Steep hillslopes (Hyderabad rocky areas) |
| **Cellular automata** (CADDIES / WCA2D) | Water moves to lower neighbours by weighted rules | Very fast urban screening |
| **Storage-cell / fill-spill** | Fill depressions to the spill level, then route the overflow | Lakes, tanks and depressions |

### C7.3 Runoff generation (rain → excess rain)

**SCS Curve Number** (used in the repository's data):
```
S = 25400/CN − 254         (mm)
Ia = λ·S,  λ = 0.2 (classic) or 0.05 (better for urban areas; Hawkins 2002)
Q = (P − Ia)² / (P − Ia + S)    for P > Ia, else 0
```
For time steps, apply it to **cumulative** P and take the differences.

**Green-Ampt** (physically based infiltration):
```
f = K_s·(1 + ψ·Δθ / F)
```
- `K_s` is saturated hydraulic conductivity, `ψ` is wetting-front suction and `Δθ` is the moisture deficit;
- `F` is cumulative infiltration;
- typical values for sandy loam: K_s about 10.9 mm/h, ψ about 110 mm.

**Horton:** `f(t) = f_c + (f_0 − f_c)·e^(−kt)`

**Rational method** (peak flow from small catchments, useful for checking drains):
```
Q = C·i·A / 3.6       (Q in m³/s, i in mm/h, A in km²)
```
with C ≈ 0.7–0.95 for urban areas and 0.1–0.3 for open land.

**Time of concentration (Kirpich):** `t_c = 0.0195·L^0.77·S^−0.385` (minutes; L in m, S in m/m). This tells you which rain-window lengths matter for each sub-catchment, and hence which rain features to use.

### C7.4 Friction (Manning)

```
V = (1/n)·R_h^(2/3)·S_f^(1/2)
```
For overland sheet flow, `R_h ≈ h`. Consistency check for the speed head: in wet cells, the predicted `u` should roughly satisfy `u ≈ h^(2/3)·√S / n`. This can be a soft loss term (C8).

### C7.5 Terrain analysis algorithms (for features)

| Algorithm | Purpose | Tool |
|---|---|---|
| **Priority-Flood** (Barnes 2014) / Planchon-Darboux depression filling | Hydrologically correct DEM | WhiteboxTools, RichDEM, pysheds |
| **Breach depressions** (least-cost) | Better than filling in cities: keeps road cuttings and underpasses | WhiteboxTools `BreachDepressionsLeastCost` |
| **D8 / D-infinity / MFD flow direction** | Flow paths | pysheds, TauDEM |
| **Flow accumulation** | Upstream contributing area | same |
| **HAND** (Rennó et al. 2008) | Height above the nearest drainage cell; the main "can this place flood" predictor | WhiteboxTools `ElevationAboveStream` |
| **TWI** = ln(a / tan β) | Wetness tendency | from flow accumulation and slope |
| **Stream burning** | Force known nalas into the DEM | lower the DEM along vectors by 1–3 m |
| **Sub-basin delineation** | Basin IDs, pour points | pysheds, TauDEM |
| **Sink / depression volume** | Storage capacity per depression | RichDEM depression hierarchy |

### C7.6 River routing (Musi River)

**Muskingum:**
```
O₂ = C₀·I₂ + C₁·I₁ + C₂·O₁
C₀ = (Δt − 2KX)/D,  C₁ = (Δt + 2KX)/D,  C₂ = (2K(1−X) − Δt)/D,  D = 2K(1−X) + Δt
```
- K is the travel time, and X (0–0.5) is the weighting factor, about 0.2 for natural rivers;
- use it to turn reservoir releases into a time-lagged Musi inflow feature.

**Muskingum-Cunge:** K and X are derived from channel geometry, so the method behaves more like the physics.

### C7.7 Lake and tank routing (cascading cheruvus)

**Modified Puls (level-pool):**
```
(2S₂/Δt + O₂) = (I₁ + I₂) + (2S₁/Δt − O₁)
```
Here S(h) is the storage-elevation curve (from the DEM) and O(h) is the outflow-elevation curve, for example a **weir**: `O = C_d·L·(h − h_crest)^{3/2}` with C_d ≈ 1.7 (SI, broad-crested).

Chain the lakes along the cascade, from upstream to downstream. Use the output as:
- (a) a boundary condition in the simulator; or
- (b) a feature map of "lake overflow rate" for the surrogate.

### C7.8 Design storm statistics

- **Gumbel (EV-I):** `x_T = μ + K_T·σ`, with `K_T = −(√6/π)·[0.5772 + ln(ln(T/(T−1)))]`
- **GEV:** fit with L-moments when you have more than 30 years of annual maxima.
- **Areal reduction factor:** point rain × ARF (about 0.85–0.95 for 50–100 km² at 1–6 h) when applying a design storm over a whole sub-catchment.

### C7.9 Drainage network as a sink

Per drained cell:
```
S_drain = min( h/Δt,  C_drain )
```
`C_drain` is the drain design capacity, for example 12–25 mm/h for older Indian urban drains and 40+ mm/h for newer nalas *(verify with GHMC design norms)*. Reduce it by a blockage factor of 0–50% to represent silt and garbage. Running scenarios with different blockage levels teaches the surrogate about drain condition.

## C8. Physics-informed loss terms (add to training)

Let `A` = cell area, `Ω` = domain, and `R_eff(t)` = effective (excess) rain.

| Term | Formula | Weight λ (start) | Effect |
|---|---|---|---|
| **Global mass balance** | `[Σ_Ω (ĥ_t − ĥ_{t−1})·A − (R_eff,t·A_Ω + Q_in,t − Q_out,t)·Δt]² / (A_Ω·Δt)²`. If Q_out is unknown, use the one-sided version: `ReLU(Σĥ_t·A − V_in,cum(t))²`. | 0.01–0.1 | Stops water appearing from nowhere |
| **Non-negativity** | `ReLU(−ĥ)²` (or a softplus output) | built in | – |
| **Ridge / HAND gating** | `mean( ĥ · σ((HAND − H₀)/2) )` with H₀ ≈ 5–10 m | 0.01 | No flooding on high ground far from drainage |
| **Monotonicity in rain** | For the same event, scaling rain up by k > 1 must not decrease depth: `ReLU(ĥ(P) − ĥ(kP))` | 0.01 | Stable, sensible what-if answers |
| **Manning consistency** | In wet cells: `(log û − log(ĥ^{2/3}√S/n))²` | 0.001–0.01 | Speed agrees with depth and slope |
| **Temporal smoothness** (autoregressive mode) | `‖ĥ_t − 2ĥ_{t−1} + ĥ_{t−2}‖²` | 1e-3 | Removes flicker |
| **Lake conservation** | Depth gain in lake cells ≤ inflow volume / lake area | 0.01 | Prevents phantom lake overflow |
| **SWE residual (PINN-style)** | Discretised continuity residual using predicted h, u, v: `∂h/∂t + ∇·(h·v) − R_eff` | 1e-3 | Strongest constraint, but noisy at 150 m. Use only at 50 m or finer. |

Increase the physics weights gradually over the first 20% of training (a warm-up curriculum). Otherwise they fight the data loss early on.

## C9. Basin types and how to handle them

### C9.1 General basin types

| Basin type | Behaviour | Modelling emphasis | Example |
|---|---|---|---|
| **Flat coastal / deltaic** | Slow ponding; tide-controlled drainage | Tide features, pumps, canal levels, long memory | Bangkok |
| **Inland hilly urban** | Fast runoff from rock and pavement into low spots, then lakes and nalas | HAND, flow accumulation, drain capacity, short rain windows (15 min–3 h) | **Hyderabad**, Bengaluru |
| **Lake / tank cascade** | Storage buffers floods until lakes overflow, then sudden release downstream | Lake masks, full-tank levels, initial fill, Modified Puls, threshold behaviour | Hyderabad tanks, Chennai |
| **Riverine floodplain** | Driven by upstream discharge | Inflow hydrograph features, Muskingum lags | Musi corridor, Hat Yai (U-Tapao canal) |
| **Steep mountainous / flash flood** | Very fast; sediment and debris | Kinematic wave, minutes-scale rain, slope | Himalayan towns |
| **Endorheic / closed depressions** | No outlet; water only leaves by infiltration or evaporation | Depression volume, Green-Ampt | Deccan depressions |
| **Karst** | Sinkholes and underground flow | Sink terms | Not Hyderabad |
| **Arid / ephemeral (wadi)** | Crusted soil, high Hortonian runoff | Horton infiltration, low initial abstraction | Not Hyderabad |

### C9.2 Hyderabad: sub-basin strategy

1. **Delineate sub-basins** from the burned DEM with pysheds or TauDEM, for example the Musi tributary nalas: Kukatpally, Balkapur, Picket nala and others *(verify names and extents)*.
2. Classify each sub-basin by:
   - mean slope;
   - imperviousness;
   - lake storage ratio (lake volume / catchment area, in mm);
   - time of concentration `t_c`.
3. **Use it in three ways:**
   - **(a) Feature:** a basin-type one-hot or learned embedding as a spatial channel.
   - **(b) Stratified split:** make sure each basin type appears in train, validation and test.
   - **(c) Basin-wise metrics:** report CSI per basin type to find weak areas.
4. **Feature windows per basin:** sub-basins with `t_c` < 1 h respond to 15 min–1 h rain sums, while lake-dominated basins respond to 12–96 h sums. The repository's 10 window lengths already cover both. Keep them all.
5. **Basin-specific heads (optional):** a shared encoder with a small decoder adapter for each basin type (mixture of experts), if the error analysis shows systematic differences between types.

## C10. Uncertainty

| Method | How | Cost |
|---|---|---|
| **Deep ensemble** | 5 models trained with different seeds and splits; report mean and spread | 5× training, 5× inference |
| **MC dropout** | Dropout on at inference, 20 samples | Cheap |
| **Quantile heads** | Predict the 10th, 50th and 90th percentile depth (pinball loss) | Cheap |
| **Conditional diffusion** | Sample many flood maps | Expensive, but gives the most realistic spread |
| **Forcing ensemble** | Run the surrogate on GFS or ECMWF ensemble members (the surrogate is fast enough) | Cheap |

Report **P(depth > 0.15 m)** maps. They are more useful for alerts than a single map.

## C11. Evaluation protocol

1. **Splits:** train / **validation** / test by event, stratified by class (S, D, L, M, R) and by antecedent condition.
2. **Leave-one-class-out** test: for example, train without any M events and test on M, to measure extrapolation.
3. **Metrics:**
   - everything the repository reports (RMSE, wet RMSE, CSI, POD, FAR, peak area error, maximum-depth CSI);
   - plus **time-to-peak error** (h) and **flood-duration error** (h above 0.15 m);
   - per-basin-type CSI;
   - the Brier score for probabilities.
4. **Thresholds:** report CSI at 0.05, 0.15, 0.30 and 0.50 m.
5. **Real-world score:** POD against GHMC hotspots and the SAR extent for Oct 2020 (B10).
6. **Speed:** seconds per 72 h forecast on the target hardware.
7. **Acceptance targets for Hyderabad v2:** test CSI ≥ 0.80, |peak area error| ≤ 15%, FAR ≤ 0.15, wet RMSE ≤ 8 cm.

## C12. Prioritised roadmap

| Priority | Action | Expected gain |
|---|---|---|
| 1 | Generate 50+ varied ANUGA runs (including design storms and AMC variation) | Largest gain |
| 2 | Add HAND, flow accumulation, slope and imperviousness channels; z-score the DEM | Fewer false alarms on high ground |
| 3 | Spatial rain channels | Correct location for convective storms |
| 4 | Wet-probability head + focal/Dice + peak-area loss | Higher CSI, lower FAR |
| 5 | Validation split + early stopping + weight EMA + 3 seeds | Reliable, less overfitting |
| 6 | Reservoir release and lake-state features | Musi corridor and lake overflow |
| 7 | Mass-balance and HAND-gating physics losses | Physical consistency |
| 8 | Autoregressive / ConvGRU memory | Long events and recession |
| 9 | Move to 50 m with patch training | Street-level usefulness |
| 10 | Deep ensemble / probabilistic outputs | Risk-based alerts |
| 11 | Hybrid local-inertial base model + ML correction | Generalisation to unseen extremes |

---

# PART D: Complete data layer dictionary (everything that goes into the model)

Each layer below lists: **what it is**, **attributes and units**, **sources**, **processing steps with parameters**, the **output variables** written to `static_layers_*.nc` or the forcing files, and **how the model uses it**. Hyderabad-specific names and values marked *(verify)* must be confirmed against official GHMC, HMDA, HMWSSB or Irrigation Department records.

## D0. How raw data becomes model input

```
RAW (vectors, rasters, CSV)          PROCESSED (EPSG:32644, 30 m work grid)         MODEL GRID (150 m / 50 m)            NETWORK
───────────────────────────          ─────────────────────────────────────         ────────────────────────────        ──────────────────
DEM tiles ───────────────┐           dem_30m → remove flyovers → burn nalas        dem_m, dem_burned_m, relief_*  ─┐
OSM / GHMC nalas, rivers ┼──────────► → breach → fill → flow dir / acc / HAND  ──►  hand_m, log_flow_acc, slope    │
Lakes, FTL, bunds ───────┤           lake polygons + storage curves                  lake_mask, lake_ftl_m          ├─► static channels (cin)
WorldCover, buildings ───┤           n, imperviousness, building fraction (10 m)     manning_n, imperv_frac         │
Soils (HSG) ─────────────┘           HSG × land cover → CN (30 m)                    curve_number (AMC II)        ─┘
Rain gauges / IMERG ───────────────► QC → 15-min series → spatial field  ─────────►  rain_mm_per_15min[_map]  ─────► forcing (FiLM + rain channels)
Reservoir releases ────────────────► cusecs → m³/s, 15-min interpolation ────────►  inflow hydrograph  ───────────► forcing + ANUGA boundary
Hotspots, SAR, photos ─────────────► point / raster observations ──────────────────► validation and calibration only
```

## D1. Common grid specification (every layer must match this)

| Parameter | Value |
|---|---|
| CRS | **EPSG:32644** (WGS 84 / UTM zone 44N) |
| Vertical datum | **EGM2008** geoid heights. Convert everything to it: FABDEM and Copernicus are already EGM2008; SRTM uses EGM96 (difference about 0–1 m, convert anyway); CartoDEM *(verify its datum)*. |
| Work grid (processing) | 30 m (or 10 m for land cover), snapped to the 150 m origin |
| Model grid v1 | 150 m. Origin = floor(xmin/150)·150, ceil(ymax/150)·150, so cells align exactly with the 30 m and 50 m grids. |
| Model grid v2 | 50 m (150 / 3, so it nests exactly) |
| Array order | `(y, x)`, north-up, y decreasing (as in the repository) |
| NoData | `NaN` for float layers; `domain_mask = 0` outside the domain |
| Storage | netCDF4 / Zarr, float32 for continuous layers, int8 for masks, with attributes `crs`, `cell_size_m`, `source`, `date` |

**Resampling rules (critical; using the wrong rule creates fake dams or fake channels):**

| Data type | Method when going 30 m → 150 m | Why |
|---|---|---|
| Ground elevation (`dem_m`) | **mean** | Represents the average ground level of the cell |
| Burned / channel elevation (`dem_burned_m`) | **min** | Keeps channels connected across coarse cells |
| Bund, road embankment crest | **max** (on a separate barrier layer) | Keeps walls that block flow |
| Manning n | area-weighted **mean** (better: conveyance-weighted) | Roughness is an aggregate property |
| Curve Number | area-weighted **mean of runoff**, not of CN *(compute Q for a reference rain such as 50 mm per class, average Q, then invert to CN)* | CN is non-linear, so averaging CN directly biases runoff |
| Imperviousness, building fraction, lake fraction | **mean** of the 0/1 or fraction values | Gives a 0–1 fraction |
| Masks (lake, nala) | fraction ≥ 0.5, or **any** for nalas | Thin nalas vanish under majority rules |
| Categorical classes (land cover, HSG) | **mode** (for display only); use fractions for the model | – |
| Flow accumulation | **max** | Keeps the main stream value |
| HAND | **min** | The lowest part of a cell floods first |

## D2. Elevation (DEM): the most important layer

### D2.1 Source options

| DEM | Type | Resolution | Vertical accuracy (typical) | Datum | Notes for Hyderabad |
|---|---|---|---|---|---|
| **FABDEM v1.2** | Bare earth (Copernicus minus buildings and forest, ML-corrected) | 1 arcsec (~30 m) | ~2–3 m in urban areas | EGM2008 | **Best free choice.** Free for non-commercial use (CC BY-NC-SA). |
| Copernicus GLO-30 | **DSM** (includes buildings and trees) | 30 m | ~2–4 m | EGM2008 | Buildings and flyovers act as walls; you need to correct it |
| CartoDEM v3 R1 (Bhuvan, NRSC) | DSM | 30 m | ~3–8 m | *(verify)* | Indian source; download from Bhuvan |
| ALOS AW3D30 | DSM | 30 m | ~3–5 m | EGM96 | Good void-free alternative |
| SRTM 1-arcsec | DSM (C-band) | 30 m | ~5–9 m | EGM96 | Older (2000), before much urban growth |
| MERIT DEM / MERIT Hydro | Error-reduced DSM + hydrography | 90 m | ~2–5 m | EGM96 | Use its flow directions as a reference |
| LiDAR / drone DTM | DTM | 0.5–5 m | 0.1–0.3 m | local | Ask GHMC, Survey of India or the Telangana Remote Sensing Centre *(verify)*. Ideal for v3. |

### D2.2 Processing steps and parameters

| Step | Tool | Parameters |
|---|---|---|
| 1. Mosaic tiles + 5 km buffer | `gdalbuildvrt`, rasterio | buffer ≥ 5 km so edge flows are correct |
| 2. Datum conversion | `gdalwarp` with geoid grids / PROJ | EGM96 → EGM2008 if needed |
| 3. Reproject to EPSG:32644, 30 m | `gdalwarp -r bilinear` | bilinear for elevation |
| 4. Void fill | `gdal_fillnodata` | max distance 100 px, smoothing 0 |
| 5. **Remove elevated structures** (DSMs only) | Rasterise OSM `bridge=yes`, `layer>=1`, flyovers, metro viaduct and ORR bridges; replace with interpolated ground under them | buffer 15–30 m around the line |
| 6. Remove buildings (DSMs only) | Mask building footprints, interpolate the ground between them | Or just use FABDEM |
| 7. **Burn streams and nalas** (D3, D4) | Lower the DEM along the vectors | Musi and major nalas: 2–4 m (use the real depth if known); minor drains: 0.5–1 m; width = nala width |
| 8. **Burn lake beds** | Lower lake cells below their outlet crest (D5) | Water-surface elevation − assumed depth |
| 9. Burn barriers (optional) | Raise the crest of bunds and embankments on a barrier layer | + crest height |
| 10. **Breach depressions** | WhiteboxTools `BreachDepressionsLeastCost` | `dist` = 100 cells (3 km at 30 m), `max_cost` = 5 m, `fill=True` |
| 11. Fill the remaining pits | `FillDepressions` (Priority-Flood) | `flat_increment` = 0.001 m |
| 12. Aggregate to the model grid | rasterio `reproject` | **mean** for `dem_m`, **min** for `dem_burned_m` |

> **Keep real depressions.** Underpasses and low-lying colonies are *real* flood hotspots. Use the filled DEM only for **flow routing features** (flow direction, accumulation, HAND). The ANUGA simulation and the `dem_m` channel must use the **unfilled, burned** DEM.

### D2.3 Derived elevation layers

| Output variable | Formula / tool | Units | Network normalisation |
|---|---|---|---|
| `dem_m` | Burned, structure-removed, unfilled DEM (mean to 150 m) | m | `(dem − μ)/σ` |
| `dem_burned_m` | Burned DEM (min to 150 m) | m | `(dem − μ)/σ` |
| `dem_filled_m` | Breach + fill | m | routing only |
| `slope_deg` | Horn's method on the 30 m DEM, then mean | degrees | `/10` |
| `relief_s3`, `relief_s15`, `relief_s40` | `dem − gaussian(dem, σ)` with σ in **model cells** | m | clip ±5, ±10/2, ±40/10 |
| `tpi_500m` | Topographic position index, 500 m radius | m | `/10` |
| `dem_min_neighbors` | Lowest of the 8 neighbours − own elevation | m | clip ±10 /5 |

## D3. Rivers and natural streams

### D3.1 Hyderabad river system *(verify every name and value)*

| Feature | Description | Relevance |
|---|---|---|
| **Musi River** | Main river; flows **west → east** through the city and joins the Krishna downstream | Main outflow channel; flood corridor (Chaderghat, Moosarambagh, Puranapul, Amberpet) |
| **Esi (Isa) River** | Musi tributary with **Himayat Sagar** reservoir on it; joins the Musi near Langar Houz | Second release source |
| Musi upstream reach | **Osman Sagar (Gandipet)** reservoir on the Musi | First release source |
| Hussain Sagar surplus nala | Carries Hussain Sagar overflow to the Musi | Central city flood path |
| Seasonal streams (vagus) | Peri-urban ephemeral streams feeding the tanks | Lake cascade inputs |

### D3.2 Sources

| Source | Content | Resolution |
|---|---|---|
| OSM `waterway=river/stream` | Centrelines, names | vector |
| **HydroRIVERS / HydroSHEDS** | River network with Strahler order and flow estimates | 15 arcsec (~500 m) |
| **MERIT Hydro** | Flow direction, upstream area, river width | 90 m |
| DEM-derived network (preferred) | Flow accumulation threshold on your own 30 m DEM | 30 m |
| Bhuvan drainage layer | Indian drainage network | vector |
| Central Water Commission / irrigation department | Gauge stations, rating curves, cross-sections | points |
| Musi Riverfront Development project surveys | Recent cross-sections, embankments *(verify availability)* | survey |

### D3.3 Stream attributes (attribute table per reach)

| Attribute | Units | How to obtain | Typical value |
|---|---|---|---|
| `reach_id` | – | assigned | – |
| `name` | – | OSM / Bhuvan | – |
| `strahler_order` | – | WhiteboxTools `StrahlerStreamOrder` | 1–6 |
| `upstream_area_km2` | km² | flow accumulation × cell area | – |
| `bed_elev_m` | m | survey, or DEM minimum − burn depth | – |
| `bank_elev_m` | m | DEM along the banks (max in a 30 m buffer) | – |
| `width_m` | m | survey, MERIT width, imagery | Musi in the city: ~30–100 m *(verify)* |
| `depth_m` | m | bank − bed | Musi: 2–5 m *(verify)* |
| `manning_n_channel` | – | channel type | natural, clean: 0.030–0.035; weedy with debris: 0.05–0.08 (the Musi has heavy weed and silt; *calibrate*) |
| `bed_slope` | m/m | Δbed elevation / length | ~0.001–0.003 |
| `bankfull_Q_m3s` | m³/s | Manning: `Q = (1/n)·A·R^(2/3)·S^(1/2)` | – |
| `embankment` | yes/no, crest m | survey | – |

### D3.4 DEM-derived stream network parameters

| Parameter | Value |
|---|---|
| Flow direction | D8 for the stream network; D-infinity / MFD for wetness and HAND |
| Stream initiation threshold | **0.5–1.0 km²** upstream area (556–1111 cells at 30 m). Lower it to 0.1 km² to capture urban drains. |
| Stream burning | 2–4 m along OSM and survey centrelines before deriving flow directions |
| Outputs | `stream_mask`, `strahler_order`, `log_flow_acc`, `hand_m`, `dist_to_stream_m` |

### D3.5 How rivers enter the model

1. **ANUGA:** a burned channel in the DEM; channel Manning n on channel cells; Musi **inflow boundary** (D6, D13); **outflow boundary** at the east edge.
2. **Static channels:** `log_flow_acc`, `hand_m`, `dist_to_stream_m`, `stream_order` (/6).
3. **Forcing:** reservoir releases routed with Muskingum (C7.6) → "Musi inflow at city entry" features.

## D4. Nalas and storm-water drains

### D4.1 What they are in Hyderabad *(verify all)*

- **Major nalas:** open channels draining sub-catchments into lakes or the Musi. Commonly cited examples are Kukatpally nala, Balkapur nala, Picket nala, Banjara nala and the Hussain Sagar surplus nala *(verify names, alignments and outfalls)*.
- A reference study is the **Kirloskar Consultants report (about 2003)** on Hyderabad's storm-water drainage. It identified the major nala network, its encroachments and widening needs *(verify)*.
- **Strategic Nala Development Programme (SNDP):** GHMC's recent works to widen and box nalas. Use the post-SNDP geometry for current-day runs.
- **Minor drains:** roadside drains, often covered, undersized and blocked.

### D4.2 Sources

| Source | Content |
|---|---|
| **GHMC storm-water drain GIS / SNDP drawings** *(request)* | Alignment, width, depth, lining, capacity |
| Kirloskar report *(request / library)* | Major nala inventory, catchments, design discharge |
| OSM `waterway=drain/canal/ditch`, `tunnel=culvert` | Alignments (incomplete) |
| High-resolution imagery (Google, Bing, Sentinel-2) | Digitise open nalas; widths |
| DEM-derived network (threshold 0.1 km²) | Fills gaps where no survey exists |
| Field survey / street view | Covered sections, blockage, encroachment |

### D4.3 Nala attribute table (one row per segment)

| Attribute | Units | Values / how to obtain |
|---|---|---|
| `nala_id`, `name` | – | GHMC id / OSM name |
| `class` | – | `major_nala`, `minor_nala`, `road_drain`, `box_drain` |
| `covered` | bool | open / covered (covered drains can't take surface water except through inlets) |
| `lining` | – | earthen, stone masonry, concrete (RCC) |
| `width_top_m`, `width_bed_m` | m | survey / SNDP; major nalas ~5–30 m, road drains 0.3–1.0 m *(verify)* |
| `depth_m` | m | survey; major 1.5–4 m, road drains 0.3–1.0 m *(verify)* |
| `shape` | – | rectangular, trapezoidal (side slope z) |
| `bed_slope` | m/m | from invert levels, or the DEM along the line |
| `manning_n` | – | concrete 0.013–0.015; masonry 0.017–0.025; earthen, clean 0.022–0.030; earthen, weedy 0.035–0.05; **heavily silted / garbage 0.05–0.10** |
| `design_Q_m3s` | m³/s | `Q = (1/n)·A·R^(2/3)·S^(1/2)`, with A = area and R = A / wetted perimeter |
| `blockage_frac` | 0–1 | 0 = clean; Hyderabad pre-monsoon blockage is often 0.2–0.5 *(assumption; use as a scenario variable)* |
| `effective_Q_m3s` | m³/s | `design_Q × (1 − blockage_frac)` |
| `outfall_to` | id | lake id / Musi reach id / another nala |
| `invert_up_m`, `invert_down_m` | m | survey levels |
| `encroached_width_frac` | 0–1 | width lost to encroachment |
| `catchment_km2` | km² | sub-basin area draining to the segment (D11) |

### D4.4 Turning nalas into model inputs

| Output | How | Units | Used in |
|---|---|---|---|
| `nala_mask` | Rasterise with `all_touched=True` | 0/1 | channel |
| `nala_width_frac` | Nala area / cell area | 0–1 | channel |
| `dem_burned_m` | Burn depth = `depth_m` (major) or 0.5–1 m (minor) | m | ANUGA + channel |
| `manning_n` override | Nala cells use the nala n, area-weighted with the surrounding land cover | – | ANUGA + channel |
| `drain_capacity_mmph` | For each sub-catchment: `C = effective_Q / catchment_area × 3.6e6` (m³/s ÷ m² → mm/h), assigned to the catchment's cells | mm/h | ANUGA sink + channel |
| `dist_to_drain_m` | Euclidean distance to the nearest nala cell | m | channel: `log1p(d)/5` |
| `nala_class_onehot` | major / minor / covered | 0/1 ×3 | optional channels |

Capacity sanity range: older city road drains handle about 12–25 mm/h; SNDP-upgraded major nalas perhaps 40–75 mm/h *(verify against GHMC design norms; scenario variable)*.

## D5. Lakes and tanks (cheruvus, kuntas)

### D5.1 Context *(verify)*

Hyderabad has many interconnected tanks: historical irrigation tanks chained so that one tank's overflow (surplus weir, *alugu*) feeds the next. Examples: **Hussain Sagar**, Durgam Cheruvu, Saroornagar lake, Mir Alam Tank, Fox Sagar, Ramanthapur lake, and many smaller kuntas. Encroachment of full-tank-level (FTL) and buffer zones is a known cause of urban flooding.

### D5.2 Sources

| Source | Content |
|---|---|
| **HMDA Lake Protection Committee FTL maps / lake inventory** *(verify availability)* | FTL boundaries, lake ids |
| Irrigation Department tank records | FTL elevation, bund crest, weir, ayacut |
| **JRC Global Surface Water** (occurrence, maximum extent 1984–present) | Water extent, persistence |
| Sentinel-2 NDWI (monsoon and dry season) | Current wet extent |
| Bhuvan water bodies, OSM `natural=water` + `water=lake/reservoir` | Polygons |
| DEM | Bund crest, surface elevation |

### D5.3 Lake attribute table

| Attribute | Units | How to obtain / default |
|---|---|---|
| `lake_id`, `name` | – | inventory |
| `ftl_elev_m` | m | survey; else the DEM elevation of the JRC maximum-extent edge (90th percentile) |
| `bund_crest_m` | m | DEM maximum along the bund line; survey |
| `surplus_weir_crest_m` | m | survey; else `ftl_elev_m` |
| `weir_length_m` | m | imagery / survey (typical 10–60 m) |
| `weir_coeff_Cd` | – | 1.7 (broad-crested, SI); 1.8–2.0 for sharp-crested |
| `outlet_type` | – | weir / sluice / culvert / none |
| `max_depth_m` | m | bathymetry; if unknown assume 2–4 m for kuntas, 4–8 m for big tanks *(assumption)*. Hussain Sagar about 9–10 m *(verify)*. |
| `area_ftl_km2` | km² | polygon area |
| `volume_ftl_mcm` | MCM | from the storage curve |
| `downstream_id` | id | next lake / nala / Musi (cascade topology) |
| `initial_level_m` | m | scenario variable: at FTL − 0.5 m (monsoon), FTL − 2 m (pre-monsoon) |
| `encroached_frac` | 0–1 | lost area vs the FTL map |

### D5.4 Storage and outflow curves

```
Storage:  S(h) = Σ_cells A_cell · max(0, h − z_bed,cell)
Bed:      z_bed = z_surface − d(r),   with d(r) = max_depth · (1 − r/R)   (cone, r = distance to the edge)
          or d = max_depth for all cells (flat bed)
Outflow:  O(h) = Cd · L · (h − h_crest)^{3/2}   for h > h_crest, else 0  (+ sluice or culvert terms)
Routing:  Modified Puls (C7.7), downstream along the cascade
```

### D5.5 Lake model outputs

| Output | Units | Channel normalisation |
|---|---|---|
| `lake_mask` | 0/1 | as is |
| `lake_frac` | 0–1 | as is |
| `lake_ftl_m` (spread to lake cells) | m | `(ftl − dem)/5` (freeboard) |
| `lake_storage_mm` (storage left at the start / catchment area) | mm | `log1p/5` |
| `lake_id_cascade_level` | int | position in the cascade, /10 |
| Forcing feature `initial_fill_frac` | 0–1 | as is |

In ANUGA, either model lakes as DEM depressions with an initial stage (the physics handles overflow), or use level-pool operators.

## D6. Reservoirs (Osman Sagar and Himayat Sagar)

| Attribute | Osman Sagar (Gandipet) | Himayat Sagar | Notes |
|---|---|---|---|
| River | Musi | Esi (Isa) | – |
| FTL | ~1,790 ft (~545.6 m) *(verify)* | ~1,763.5 ft (~537.5 m) *(verify)* | 1 ft = 0.3048 m |
| Release data | daily or hourly gate operations, in **cusecs** | same | 1 cusec = 0.0283168 m³/s |
| Source | HMWSSB / Irrigation Department; news archives for Oct 2020, Jul 2022 and Sep 2023 | same | *(request)* |
| Use in ANUGA | inlet hydrograph at the dam's downstream reach (at the domain edge) | same | interpolate to 15 min |
| Use in the surrogate | forcing features 18–23 (B6.1), lagged with Muskingum (K ≈ 2–6 h to the city centre, X ≈ 0.2; *calibrate*) | same | – |

Scenario values: releases of 0 / 1,000 / 5,000 / 10,000+ cusecs *(the historical maximum release must be verified)*.

## D7. Land cover → roughness and imperviousness

ESA WorldCover 2021 (10 m) codes, mapped to model parameters:

| Code | Class | Manning n | Imperviousness | Building fraction proxy |
|---|---|---|---|---|
| 10 | Tree cover | 0.10 | 0.00 | 0 |
| 20 | Shrubland | 0.06 | 0.00 | 0 |
| 30 | Grassland | 0.035 | 0.00 | 0 |
| 40 | Cropland | 0.04 | 0.00 | 0 |
| 50 | Built-up | 0.10 (use 0.015 on mapped roads) | 0.85 (refine with GHSL) | from footprints |
| 60 | Bare / sparse (rock) | 0.03 | 0.30 (granite outcrops shed water) | 0 |
| 80 | Permanent water | 0.03 | 1.00 (no infiltration) | 0 |
| 90 | Herbaceous wetland | 0.07 | 0.00 | 0 |

Refinements:
- `imperv_frac` = GHSL built-up surface fraction (preferred over the class lookup);
- roads from OSM rasterised at their real width (primary 15–25 m, residential 6–10 m), n = 0.015;
- `building_frac` from Google Open Buildings or Microsoft footprints.

## D8. Soils → hydrologic soil group, CN and infiltration parameters

### D8.1 Sources

HYSOGs250m (hydrologic soil group A/B/C/D, 250 m), SoilGrids 250 m (sand, silt and clay %, bulk density), NBSS&LUP Telangana soil maps, FAO HWSD v2.

### D8.2 Hydrologic soil group from texture (when no HSG map is available)

| Texture | HSG |
|---|---|
| Sand, loamy sand, sandy loam | A / B |
| Loam, silt loam | B |
| Sandy clay loam | C |
| Clay loam, silty clay loam, sandy clay, silty clay, clay | D |
| Rock outcrop, shallow soil < 50 cm | D |

### D8.3 Green-Ampt parameters by texture (Rawls et al. 1983)

| Texture | Ks (mm/h) | Suction ψ (mm) | Porosity | Effective porosity |
|---|---|---|---|---|
| Sand | 117.8 | 49.5 | 0.437 | 0.417 |
| Loamy sand | 29.9 | 61.3 | 0.437 | 0.401 |
| Sandy loam | 10.9 | 110.1 | 0.453 | 0.412 |
| Loam | 3.4 | 88.9 | 0.463 | 0.434 |
| Silt loam | 6.5 | 166.8 | 0.501 | 0.486 |
| Sandy clay loam | 1.5 | 218.5 | 0.398 | 0.330 |
| Clay loam | 1.0 | 208.8 | 0.464 | 0.309 |
| Silty clay loam | 1.0 | 273.0 | 0.471 | 0.432 |
| Sandy clay | 0.6 | 239.0 | 0.430 | 0.321 |
| Silty clay | 0.5 | 292.2 | 0.479 | 0.423 |
| Clay | 0.3 | 316.3 | 0.475 | 0.385 |

Moisture deficit `Δθ = θ_e·(1 − S_e)`, where S_e (initial effective saturation) is 0.2 for dry ground, 0.5 for normal and 0.8 for wet.

### D8.4 Outputs

`curve_number` (AMC II, B5.2 lookup by land cover × HSG, aggregated through runoff), `cn_amc1`, `cn_amc3`, `hsg_code` (1–4), `ks_mmph`, `psi_mm`, `dtheta` (if using Green-Ampt), `soil_depth_m` (SoilGrids depth to bedrock; shallow means fast runoff).

## D9. Buildings, roads and urban structures

| Layer | Source | Attributes | Model use |
|---|---|---|---|
| Building footprints | Google Open Buildings v3, Microsoft Global ML Buildings, OSM | area, height (GHSL-BUILT-H 100 m) | `building_frac`; raise n; or **remove from the mesh** (building-hole method) at ≤ 10 m resolution |
| Roads | OSM `highway=*` | class, width, surface | n = 0.015; roads act as **flow paths** during floods |
| Flyovers, metro viaduct, ORR bridges | OSM `bridge=yes`, `layer≥1` | – | **Remove from the DEM** (D2.2 step 5) |
| Road embankments, railway lines | OSM `railway`, `embankment=yes` | crest height | barrier layer (max aggregation); open them at culverts |
| **Underpasses / RUBs** | OSM `tunnel=yes` + GHMC hotspot list | invert depth | keep as real depressions; important flood hotspots |
| Compound walls | not mapped | – | ignore at 150 m |

## D10. Culverts, bridges and cross-drainage

| Attribute | Units | Notes |
|---|---|---|
| `culvert_id`, location | point | OSM `tunnel=culvert`, GHMC, field survey |
| `type` | – | pipe, box, slab, bridge opening |
| `span_m`, `height_m` / `diameter_m` | m | survey |
| `invert_m` | m | survey / DEM |
| `capacity_m3s` | m³/s | orifice: `Q = Cd·A·√(2gΔH)`, with Cd ≈ 0.6 |
| `blockage_frac` | 0–1 | scenario variable |

Model use: cut a **notch** in the barrier layer and the DEM at each culvert (width = span) so that water passes embankments. In ANUGA you can also use culvert operators *(check the ANUGA docs for the current API)*.

## D11. Catchments and sub-basins

| Output | How | Use |
|---|---|---|
| `subbasin_id` | Pour points at nala outfalls, lake inlets and Musi confluences → watershed delineation (pysheds / WhiteboxTools `Watershed`) | drain capacity assignment, stratified splits, embedding |
| `subbasin_area_km2` | sum of cells | capacity in mm/h |
| `tc_min` | Kirpich on the longest flow path | rain-window relevance |
| `mean_slope`, `imperv_mean`, `lake_storage_mm` | zonal statistics | basin typing (C9) |
| `basin_type` | rules: lake storage > 20 mm → `lake_cascade`; slope > 5° → `hilly`; on the Musi floodplain (HAND < 3 m from the Musi) → `riverine`; else `urban_flat` *(tune the thresholds)* | feature, metrics |

## D12. Rainfall

### D12.1 Station data

| Attribute | Notes |
|---|---|
| `station_id`, `name`, `lat`, `lon`, `elev_m` | TGDPS AWS network (dense in GHMC), IMD Begumpet and Hakimpet observatories, IMD AWS/ARG |
| Temporal resolution | 15 min preferred, hourly acceptable (disaggregate with the IMERG 30-min pattern) |
| Period | 2015–present minimum; longer for IDF analysis (IMD daily since 1901 for Begumpet *(verify)*) |
| Format | `datetime_local, precip_mm` per station (Asia/Kolkata, UTC+5:30) |

### D12.2 Quality control parameters

| Check | Rule |
|---|---|
| Range | 0 ≤ P ≤ 75 mm per 15 min (flag values above 50) |
| Stuck sensor | the same non-zero value for ≥ 4 consecutive steps → flag |
| Spatial consistency | a station > 5× the median of its neighbours within 10 km, while the neighbours are > 5 mm → flag |
| Gaps | gaps ≤ 1 h: fill from neighbours (IDW); longer: mark missing |
| Daily total cross-check | against IMD daily totals and IMERG (ratio 0.3–3 accepted) |

### D12.3 Spatial rain field (for spatial rain channels and ANUGA)

| Method | Parameters |
|---|---|
| IDW | power 2, 8 nearest stations, maximum distance 15 km |
| Ordinary kriging | spherical variogram; range ~5–15 km for convective, 30–60 km for monsoon *(fit per event)* |
| **IMERG-gauge merge** (recommended) | IMERG Final 0.1°/30 min, bias-corrected with gauges using a ratio field (kriging with external drift or simple ratio IDW) |
| Synthetic moving cell (design runs) | Gaussian cell with σ 3–8 km, speed 10–40 km/h, direction from the 700 hPa wind (W/SW in the monsoon) |

Output: `rain_mm_per_15min_areal` (domain mean, kept for compatibility) **and** `rain_map_mm_per_15min (t, y, x)`.

### D12.4 Design storms

IDF fit (B6.3) and a storm table: return period × duration × temporal pattern (alternating block or Huff quartile) × spatial pattern (uniform / cell). Areal reduction factor applied for domain-wide storms.

## D13. Boundary and initial conditions

| Boundary | Type | Data |
|---|---|---|
| Musi upstream (west edge, below the reservoirs) | **Inflow hydrograph** (inlet operator / Dirichlet discharge) | Osman Sagar + Himayat Sagar releases (D6) + upstream catchment runoff |
| Musi downstream (east edge) | **Transmissive / normal-depth outflow** | bed slope ~0.001–0.002 *(from the DEM)* |
| Other edges | **Reflective** where the edge follows catchment divides; transmissive where streams leave the domain | from the sub-basin map |
| Initial water | dry land; lakes at `initial_level_m`; the Musi at base flow from a 24 h spin-up | scenario table |
| Initial soil state | AMC class from 5-day antecedent rain → CN_I / II / III, or Green-Ampt S_e | D8 |

Evaporation during events: negligible (< 5 mm/day), so ignore it.

## D14. Exposure and administrative layers (for the dashboard, not training)

| Layer | Source | Use |
|---|---|---|
| GHMC zones, circles, wards | GHMC / OSM `admin_level` | district statistics (replaces the Bangkok khets) |
| Population | WorldPop 100 m, GHSL population | people affected |
| Critical facilities | OSM hospitals, schools, fire stations, metro stations | alerts |
| Known waterlogging hotspots | GHMC and Traffic Police lists | validation (B10), markers |

## D15. Observation and validation layers

| Layer | Attributes | Use |
|---|---|---|
| Hotspot points | id, location, typical depth, events | POD check |
| Sentinel-1 flood extent | event, date/time, flooded fraction per cell, urban mask (CN ≥ 90 excluded) | CSI check outside built-up areas |
| Photo, news and crowd depths | lat, lon, time, depth estimate (m), uncertainty max(0.10, 0.25·d) | depth validation, calibration |
| High-water marks | lat, lon, elevation, event | maximum-depth check |
| Musi gauge stage | time series | timing / peak check |

## D16. Master variable list for `data/hyderabad/static_layers_150m.nc`

| Variable | dtype | Units | Aggregation | Network channel? |
|---|---|---|---|---|
| `x`, `y` | float64 | m (UTM 44N) | – | yes (normalised) |
| `domain_mask` | int8 | 0/1 | – | loss mask |
| `dem_m` | float32 | m (EGM2008) | mean | yes |
| `dem_burned_m` | float32 | m | min | yes |
| `dem_filled_m` | float32 | m | mean | no (routing) |
| `slope_deg` | float32 | ° | mean | yes |
| `hand_m` | float32 | m | min | yes |
| `flow_acc_cells` | float32 | 30 m cells | max | yes (log) |
| `stream_mask`, `stream_order` | int8 | –, 1–6 | any / max | optional |
| `dist_to_stream_m` | float32 | m | min | optional |
| `nala_mask`, `nala_width_frac` | int8 / float32 | 0/1, 0–1 | any / mean | optional |
| `dist_to_drain_m` | float32 | m | min | yes |
| `drain_capacity_mmph` | float32 | mm/h | mean | yes |
| `lake_mask`, `lake_frac` | int8 / float32 | 0/1, 0–1 | ≥ 0.5 / mean | yes |
| `lake_ftl_m`, `lake_storage_mm` | float32 | m, mm | mean | yes |
| `barrier_crest_m` | float32 | m | max | ANUGA only |
| `manning_n` | float32 | s·m^-1/3 | mean | yes |
| `imperv_frac`, `building_frac` | float32 | 0–1 | mean | yes |
| `curve_number` (AMC II), `cn_amc1`, `cn_amc3` | float32 | – | runoff-weighted | yes (AMC II) |
| `hsg_code` | int8 | 1–4 | mode | optional |
| `ks_mmph`, `psi_mm`, `dtheta` | float32 | mm/h, mm, – | mean | if Green-Ampt |
| `subbasin_id`, `basin_type` | int32 / int8 | – | mode | embedding / metrics |
| `twi` | float32 | – | mean | optional |
| Attributes | – | `crs=EPSG:32644`, `cell_size_m=150`, `vertical_datum=EGM2008`, `sources=...`, `created=...` | – | – |

## D17. Suggested data folder layout

```
data/hyderabad/
  raw/            dem/  osm/  ghmc_nalas/  lakes/  worldcover/  soils/  buildings/  rain_gauges/  imerg/  reservoirs/  sar/
  vector/         rivers.gpkg  nalas.gpkg  lakes.gpkg  culverts.gpkg  barriers.gpkg  subbasins.gpkg  wards.geojson  hotspots.geojson
  work_30m/       dem_burned.tif  dem_filled.tif  flowdir.tif  flowacc.tif  hand.tif  manning.tif  cn.tif  imperv.tif ...
  static_layers_150m.nc
  static_layers_50m.nc
  inputs/         <sid>_precip.csv  <sid>_rainmap.nc  <sid>_release.csv  <sid>_initial.json
  scenario_time_windows.csv     (sid, class, split, start_local, steps, total_mm, peak_mm15, amc, release_max_m3s, lake_init)
  runs/           out_<sid>/dataset_<sid>_150m.nc  log_<sid>.txt  massbalance_<sid>.json
```

## D18. Quality checks for each layer (do before any simulation)

| Layer | Check | Pass criterion |
|---|---|---|
| DEM | Visual hillshade; profile along the Musi | Bed falls steadily downstream; no flyover "dams" |
| DEM vs reality | Compare with Survey of India benchmarks / GPS points | RMSE < 3 m (FABDEM) |
| Flow network | Overlay the derived streams on OSM nalas | > 80% of major nalas matched within 60 m |
| HAND | Spot-check known hotspots | Hotspots have HAND < 3 m |
| Lakes | Lake polygons vs Sentinel-2 monsoon NDWI | IoU > 0.7 |
| Nala capacity | Rational-method peak for a 2-year storm vs capacity | Matches the known overflow behaviour |
| Manning / CN maps | Histogram, spatial plausibility | No NaN in the domain; CN 30–100; n 0.012–0.2 |
| Rain | Event totals vs IMD daily | Within ±20% |
| Releases | Units (cusecs vs m³/s), time zone | Checked |
| Simulation | Mass balance | Error < 1% |
| Simulation vs observations | Oct 2020 hotspots and SAR | POD > 0.7 before generating the full dataset |

---

# PART E: Preparing for the 3D model while you build 2D

You plan to build the 2D model first and move to 3D only if the 2D model is good enough. The full 3D plan has four stages: 3D visualisation, 1D/2D drain coupling, a 2.5D street-level model and 3D CFD hotspots. It is in **`HYDERABAD_3D_FLOOD_MODEL_GUIDE.md`**. This part lists the small things to do **during the 2D build** so that nothing has to be redone later.

## E1. Gate

Start 3D only after the 2D model passes the C11.7 targets: test CSI ≥ 0.80, |peak area error| ≤ 15%, FAR ≤ 0.15, wet RMSE ≤ 8 cm. Every 3D stage takes its inputs or boundary conditions from the 2D model.

## E2. Checklist: do these during the 2D build

| # | Do this now | Why 3D needs it | 3D stage |
|---|---|---|---|
| 1 | **Keep all work rasters** (10 m / 30 m) and **vectors with every attribute**. Don't keep only the 150 m `static_layers` file. | 2.5D and visualisation use the fine layers | 3D-1, 3D-3 |
| 2 | Use **EPSG:32644 + EGM2008** for everything, and record the datum in the file attributes | Mixing datums breaks terrain/water stacking and nesting | all |
| 3 | Save **`u`, `v` and `wse`** as well as depth and speed for all ANUGA runs (B7.2) | Boundary conditions for finer models; velocity arrows in 3D | 3D-1, 3D-3, 3D-4 |
| 4 | For 3–5 key events (e.g. Oct 2020), also keep the **native ANUGA mesh output** at full time resolution | Validating nested tiles and CFD inflows | 3D-3, 3D-4 |
| 5 | Collect **building footprints + heights** now (Google Open Buildings, GHSL-BUILT-H, OSM levels) | Building extrusion; 2.5D obstacles | 3D-1, 3D-3 |
| 6 | Record **drain data in full**: as well as the D4 nala attributes, record **manholes, inlets, invert levels and pipe sizes** wherever you find them (3D guide, Section 6.3) | 1D/2D coupling needs a network, not just a capacity raster | 3D-2 |
| 7 | Keep `drain_capacity_mmph` as its **own layer** and source term, not merged into CN | The coupled drain model will replace it | 3D-2 |
| 8 | Build a **hotspot table** with location, type (underpass, junction, colony depression), typical depth, photos and events | Choosing 2.5D tiles and CFD sites | 3D-3, 3D-4 |
| 9 | Keep the network **fully convolutional** (no fixed-size layers), and add **tiled inference with overlap + Hann blending** now | The same code then runs on 5 m tiles | 3D-3 |
| 10 | Pass static channels through a **named channel list in the config** (Appendix 1), not hard-coded positions | 3D adds channels (building mask, height, roads) | 3D-2, 3D-3 |
| 11 | Write outputs through one **interface format** (`runs/<sid>/city_50m.zarr` with depth, u, v, wse, time) | Every 3D stage reads this file | all |
| 12 | Save **config + git hash + metrics.json** for every training run, and version the data (`v1`, `v2`) | So 3D results can be compared against a fixed 2D baseline | all |
| 13 | Add tests now: **mass balance**, **Terrarium round trip** (encode → decode elevation), **zero rain gives zero flooding** | Reused by the 3D pipelines | all |
| 14 | In the dashboard, return **georeferenced depth grids** (bbox + CRS + cell size) from the API, not only PNG images | The 3D viewer drapes and meshes from real values | 3D-1 |
| 15 | If anyone can share **LiDAR or drone surveys** (even of a few hotspots), request them early. They take the longest to obtain. | 2.5D and CFD geometry | 3D-3, 3D-4 |

## E3. What changes in the 2D configuration (already in Appendix 1)

The `outputs:` block in Appendix 1 saves u, v, wse, native-mesh output for key events, and keeps the work rasters.

---

## Appendix 1: Proposed Hyderabad master configuration (v2)

```yaml
city: hyderabad
crs: EPSG:32644
timezone: Asia/Kolkata
bbox_lonlat: [78.20, 17.20, 78.70, 17.65]      # verify against the GHMC boundary
grid:
  cell_m: 150            # v1; 50 for v2 (patch training)
  pad_multiple: 16
time:
  dt_min: 15
  spinup_h: 24
static_channels:          # cin = 16
  - dem_z               # (dem - mean)/std
  - dem_burned_z
  - manning_norm        # (n - 0.06)/0.03
  - cn_norm             # (CN_AMCII - 80)/15
  - lake_mask
  - relief_s3           # clip(dem - g3, -5, 5)
  - relief_s15          # clip(dem - g15, -10, 10)/2
  - relief_s40          # clip(dem - g40, -40, 40)/10
  - log1p_hand
  - log_flow_acc_z
  - slope_deg_div10
  - imperv_frac
  - log1p_dist_drain_div5
  - const_one
  - x_norm
  - y_norm
spatial_rain_channels: [1, 4, 12, 48]   # trailing-sum windows (steps)
forcing_features:          # gdim about 24, via FiLM
  rain_windows_steps: [1, 2, 4, 8, 12, 24, 48, 96, 192, 384]
  rain_extras: [cumulative, running_max, max_24, log_time, hours_since_rain]
  antecedent: [rain_5day_mm, runoff_mm]
  reservoirs: [osman_sagar_release, himayat_sagar_release, max_24, mean_24, max_96, mean_96]
  lakes: [initial_fill_frac]
targets:
  transform: log1p(10*m)
  channels: [depth, speed, wet_prob]
model:
  type: unet_film_attn
  widths: [32, 64, 128, 192, 256]
  mid_dilations: [2, 4, 8]
  film_dim: 128
  dropout_decoder: 0.1
loss:
  wet_threshold_m: 0.15
  wet_weight: 4.0
  edge_weight: 2.0
  speed_weight: 0.5
  focal_gamma: 2.0
  dice_weight: 0.5
  peak_area_weight: 0.1
  mass_balance_weight: 0.05
  hand_gate_weight: 0.01
  physics_warmup_frac: 0.2
train:
  optimizer: adamw
  lr: 1.0e-3
  weight_decay: 1.0e-3
  schedule: onecycle
  pct_start: 0.05
  steps: 15000
  batch: 4
  grad_clip: 1.0
  ema: 0.999
  precision: bf16
  seeds: [0, 1, 2]
  sampling: {event_weight: "T^-0.5", peak_oversample: 3.0, dry_frac: 0.25}
  early_stopping: {metric: val_csi, patience_steps: 2000}
splits:
  test:  [S2, D3, L2, M2, R5]     # one per class; never include parents of X runs
  val:   [S6, D6, R9]
thresholds_m: {watch: 0.10, warning: 0.15, severe: 0.30}
outputs:                     # Part E: makes the later 3D stages possible
  variables: [depth, speed, u, v, wse]
  format: zarr               # runs/<sid>/city_50m.zarr
  keep_native_mesh_for: [M1, M2, M3]   # key events (e.g. Oct 2020)
  keep_work_rasters: true    # 10 m / 30 m layers and full vectors
  save_run_metadata: true    # config + git hash + metrics.json
inference:
  tiled: true
  tile_px: 512
  overlap_px: 64
  blend: hann
```

## Appendix 2: Data acquisition checklist

- [ ] GHMC boundary + wards GeoJSON
- [ ] FABDEM / CartoDEM tiles covering the bounding box + buffer; reproject to EPSG:32644
- [ ] OSM waterways + GHMC nala network; burn into the DEM; breach depressions
- [ ] ESA WorldCover 10 m → Manning n and land-cover classes
- [ ] HYSOGs250m → hydrologic soil group → CN (AMC II) table (B5.2)
- [ ] GHSL / building footprints → imperviousness and building fraction
- [ ] Lakes: JRC GSW maximum extent + HMDA FTL → lake mask, full-tank levels, storage curves
- [ ] HAND, flow accumulation, slope and TWI (WhiteboxTools)
- [ ] TGDPS / IMD rain: 15-min or hourly records, 2015–present
- [ ] GPM IMERG half-hourly for the event windows (spatial patterns)
- [ ] IDF curve fit → 18 design storms
- [ ] Reservoir release records (Osman Sagar, Himayat Sagar) for the events
- [ ] Event list (50–100) with start time, duration, total rain, AMC and release → `scenario_time_windows.csv`
- [ ] ANUGA runs with mass-balance check → netCDF in the Hat Yai format
- [ ] Validation: GHMC hotspot list, Sentinel-1 scenes for Oct 2020, news and photo depth points

## Appendix 3: Glossary

| Term | Meaning |
|---|---|
| Surrogate | Fast ML model that imitates a slow physics simulator |
| ANUGA | Open-source 2-D shallow-water flood simulator (finite volume) |
| FiLM | Feature-wise Linear Modulation: scales and shifts CNN features using a conditioning vector |
| CSI | Critical Success Index = hits / (hits + misses + false alarms) |
| POD / FAR | Probability of detection / false alarm ratio |
| CN | SCS Curve Number (0–100): a runoff potential index |
| AMC | Antecedent moisture condition (I dry, II normal, III wet) |
| HSG | Hydrologic soil group, A (sandy, low runoff) to D (clay or rock, high runoff) |
| HAND | Height above nearest drainage |
| TWI | Topographic wetness index |
| FTL | Full tank level (a lake's spill elevation) |
| IDF | Intensity–duration–frequency curve |
| Modified Puls | Level-pool reservoir routing method |
| Muskingum | Linear river routing method |
| Local inertial | Simplified shallow-water equations used by LISFLOOD-FP |
