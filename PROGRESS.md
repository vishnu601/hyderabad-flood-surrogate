# Progress

Plan and "done when" checks are in CLAUDE.md. Assumed values: `configs/assumptions.yaml`. Data findings: `DATA_REPORT.md`.
Reference used from the Bangkok repo: **only the flood surrogate model** (guide Part A: U-Net + FiLM, inputs, targets, loss, training, metrics). Not used: live GFS forecasts, CCTV, self-calibration, district dashboard.

## Step 1 — Download data: DONE (17 Dec 2026)
`bash scripts/get_data.sh` → ALL DONE, 358 MB (one retry: the Overpass server was busy). Every raster opens and covers the area. Checks: `scripts/check_data.py`, pictures: `scripts/plot_layers.py`. Details and gaps in DATA_REPORT.md.

## Step 2 — Static layers: DONE
`scripts/build_static.py` → `data/hyderabad/static_layers_150m.nc` (368 x 352 cells of 150 m, EPSG:32644, 5.3 MB, 26 variables). `scripts/check_static.py`:
- No NaN inside the study area in any variable. CN 55–100, Manning n 0.03–0.10 (guide D18 ranges).
- Musi bed falls west to east: 546 → 538 → 515 → 490 → 477 → 459 → 448 → 429 m (8 bins). Plots: `checks/static_layers.png`, `checks/static_musi_profile.png`.
- What was done: bridges masked (OSM highway bridges, 30 m buffer) and interpolated; built-up cells use the 20th percentile of 30 m heights; OSM waterways burned (river 3 m, canal/drain 1.5 m, stream 1 m) and min-aggregated; a descent pass lowered 817 channel cells that still blocked flow (118 by > 5 m, e.g. the ORR crossing of the Musi); lake beds lowered 2 m (assumed); HAND / flow accumulation from a priority-flood fill used for features only (trap 4).
- Known weak spots: soil missing in 21.5 % of the grid → HSG C assumed; OSM has few nalas; OSM names the Esi (through Himayat Sagar) "Musi".

## Step 3 — Simulator: DONE
`sim/flood_sim.c` (local inertial, grown from `reference/inertial_seed.c`), driven by `scripts/sim_lib.py`. `scripts/test_sim.py`:

| Check | Result |
|---|---|
| Still water stays still (flat 650 m surface over the real bed, closed box, 6 h) | max speed 0.000 m/s, surface change 0.5 cm, volume change 0 % — PASS |
| No rain gives no flood (lakes at start level, open edges, 24 h) | 0 cells ≥ 0.15 m outside lakes — PASS |
| Mass error < 1 % | 0.0000 % (no rain and 100 mm runs) — PASS |
| 100 mm in 3 h looks sensible | water follows the drainage network, Musi deepest, mostly drained after 24 h (`checks/sim_100mm.png`). 61 % of rain became runoff, 19 % went to drains, 12 % left the grid within 24 h — PASS (by eye) |

Speed: one simulated day ≈ 4–8 s on the Mac.
Fixes needed on the way: drains must be off in the still-water test; lakes need one flat start level per lake (spill level − freeboard), not a per-cell level, or sloping lake surfaces spill.
Not modelled yet: reservoir releases, lake weirs, rain on the dam faces, roads as barriers.

## Step 4 — 50 storms: DONE
`scripts/make_storms.py` (rain from `scripts/rain_lib.py`), list in `data/hyderabad/scenarios.csv`, picture `checks/storms_peak_depth.png`.
- **Gauges:** 106 Telangana Weather CSVs → 384,710 mandal-days kept for the districts around Hyderabad; 1,163 conflicting duplicate mandal-days dropped (not averaged); Nov 2022 skipped (all zeros); day/month swaps fixed from the month in the file name. 62 mandals placed at OSM mandal-boundary centres (`scripts/get_places_extra.sh`, same OSM source) — **list in `data/hyderabad/gauge_points_UNCHECKED.csv`, needs a person to check**. Two wrong name matches (Nizampet, Bomraspeta: far-away mandals with Hyderabad namesakes) were excluded.
- **Real (20):** the 20 wettest gauge days 2018–2026 (area mean of study-area gauges, ≥ 10 gauges reporting, ≥ 3 days apart), always including 14 Oct and 18 Oct 2020. Each = 2 gauge days + 12 h. Daily totals IDW from gauges; hourly shape from Open-Meteo (VALIDATION.md recipe); each hour split into four equal 15-min blocks (assumed). AMC from 5-day antecedent gauge rain.
- **Design (16 + 4 cells):** Gumbel on 341 annual maxima (8 years, 2018–2025): P24 = 84 / 143 / 174 / 218 mm for 2 / 10 / 25 / 100 years. Durations 1, 3, 6, 24 h by the IMD (t/24)^(1/3) rule, alternating blocks, uniform rain. 4 moving cells (60–120 mm/h peak, 15–30 km/h).
- **Variants (10):** ×1.5 scaled, AMC III, drains low/high. Each stays on its parent's side of the split.
- **Split by storm:** test = both Oct 2020 storms (+ the Oct 2020 low-drain variant), design T25 3 h, design T10 24 h, cell 2 → 6 test storms. Val = 4. Train = 40.
- **All 50 pass the mass check** (largest error 0.0000 %). 15–30 s per real storm on the Mac with 8 in parallel.
- Weak spot: Open-Meteo's hourly shape is smooth, so real storms peak at only 1–4.5 mm per 15 min (area mean) — cloudburst bursts are flattened. Design storms carry the intense bursts.

## Step 7 — Reality check, October 2020 (VALIDATION.md level 2): simulation FAILS
Pass marks were written into `scripts/reality_check.py` before running: ≥ 70 % of listed places (tank breaches excluded) with ≥ 0.15 m within 300 m (lake and nala water not counted), and above the 95th percentile of 1,000 random draws of built-up points.
- Place locations: 34 rows → 21 matched to one OSM point, 3 ambiguous (Indira/Shivaji Nagar, Bandlaguda), 10 not found in OSM. **Candidates in `data/validation/flooded_places_oct2020_candidates.csv`, all marked UNCHECKED.** The original file was not changed.

| Simulation, drains | Places | Hits | Hit rate | Random mean | Random 95th pct | Pass |
|---|---|---|---|---|---|---|
| low (half) | 15 | 7 | 47 % | 44 % | 67 % | no |
| mid (assumed) | 15 | 3 | 20 % | 24 % | 40 % | no |
| high (1.5×) | 15 | 1 | 7 % | 16 % | 33 % | no |
| tank breaches, mid | 3 | 2 | (scored separately) | | | – |

Misses (mid): Tolichowki ×2, Rasoolpura, Chaderghat, Moosarambagh, Balapur, Osman Nagar, Saroornagar, LB Nagar, Falaknuma, Vanasthalipuram, Rajiv Nagar. Hits: Al Jubail Colony (both storms), Phool Bagh.
Why (diagnosis, not tuned — 13 Oct must stay an untouched test):
1. **Drain sink swallows the storm.** The assumed 20 mm/h drain sink (guide C7.9) runs all storm long, and the Open-Meteo timing spreads the gauge totals so the peak is only ~18 mm/h. In fully built cells nothing ponds. Real drains back up when nalas are full; ours delete water forever.
2. **Rain timing too smooth.** Gauges give the right daily totals, but no hour-scale bursts. IMERG (30 min, needs a free Earthdata login) or TGDPS 15-min gauges would fix this.
3. **Musi overflow** (Chaderghat, Moosarambagh) needs the Osman/Himayat Sagar releases and the upstream catchment, which are not modelled.
4. Lake spillover places (Tolichowki, Saroornagar, Balapur) need lake full-tank levels and weirs; lakes here start 0.5 m below their spill point and overflow only by DEM.
Next fixes, to be tested on OTHER storms first: drains that hand water to the nearest nala instead of deleting it, a blockage factor, sub-daily rain from IMERG, reservoir releases.
