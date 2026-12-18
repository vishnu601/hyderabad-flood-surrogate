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

## Step 5 — Train v1 surrogate: DONE (beats both baselines; misses the long-term CSI target)
`scripts/surrogate.py`. Reference taken from the Bangkok repo: **only its flood surrogate model** (guide Part A4–A6: U-Net + FiLM, forcing vector, log1p(10·m) targets, wet-weighted loss, T^-0.5 sampling, AdamW + OneCycle). Changed for Hyderabad: widths 16/32/64/96/128 (1.8 M parameters), 3 outputs (depth, speed, wet probability), elevation as z-score (trap 5), 18 static channels, **5 spatial rain channels** (trailing 1/4/12/48-step sums + cumulative; guide B6.1 upgrade), forcing vector of 21 (15 rain features + antecedent rain, AMC, drain multiplier, rain centroid x/y, spread).
Training: 12,000 steps, batch 4, lr 1e-3, MPS, 15.3 min (0.078 s/step). Validation CSI 0.66 at the end (4 val storms).

**Test: 6 held-out storms, scored against the SIMULATOR (not real floods), 0.15 m, study area, lakes excluded:**

| Method | CSI | POD | FAR | RMSE (m) | Wet RMSE (m) | Peak-area error | Max-depth CSI |
|---|---|---|---|---|---|---|---|
| **Surrogate** | **0.773** | 0.816 | 0.074 | 0.039 | 0.291 | −12.4 % | 0.758 |
| Nearest training storm | 0.492 | 0.534 | 0.257 | 0.085 | 0.588 | −38.4 % | 0.472 |
| Always dry | 0.000 | 0.000 | – | 0.139 | 0.936 | −100 % | 0.000 |

Per storm (surrogate CSI / peak-area error): Oct 2020 13–14 0.86 / −4 %; Oct 2020 17–18 0.85 / −0.3 %; Oct 2020 low drains 0.84 / −16 %; T10 24 h 0.93 / −3 %; T25 3 h 0.94 / +3 %; **moving cell 2: 0.23 / −55 %** (only 2 moving cells in training — add more).
Against the long-term targets: CSI 0.77 < 0.80 (miss); mean peak-area error −12 % is inside ±15 % but the moving cell is far outside.

## Step 6 — Demo page: DONE
`demo/index.html` (static, no internet needed). Build data: `.venv/bin/python scripts/export_demo.py`. Serve: `python3 -m http.server -d demo 8765`, open http://localhost:8765.
Pick one of 9 storms (6 held-out tests, 3 training, each labelled), switch Simulation / AI surrogate, play, hover for depth, click for depth over time (both lines), worst-hit areas now or at event peak (OSM suburb/neighbourhood points, water in lakes and nalas not counted). Labels "Prototype — not a warning system", honesty notes and data credits on the page.
Known: some deep spots (~2 m) are DEM pits (quarries, building sites) the simulator fills; not checked one by one.

## Step 7 — Reality check, October 2020 (VALIDATION.md level 2): simulation FAILS
Pass marks were written into `scripts/reality_check.py` before running: ≥ 70 % of listed places (tank breaches excluded) with ≥ 0.15 m within 300 m (lake and nala water not counted), and above the 95th percentile of 1,000 random draws of built-up points.
- Place locations: 34 rows → 21 matched to one OSM point, 3 ambiguous (Indira/Shivaji Nagar, Bandlaguda), 10 not found in OSM. **Candidates in `data/validation/flooded_places_oct2020_candidates.csv`, all marked UNCHECKED.** The original file was not changed.

| Simulation, drains | Places | Hits | Hit rate | Random mean | Random 95th pct | Pass |
|---|---|---|---|---|---|---|
| low (half) | 15 | 7 | 47 % | 44 % | 67 % | no |
| mid (assumed) | 15 | 3 | 20 % | 24 % | 40 % | no |
| high (1.5×) | 15 | 1 | 7 % | 16 % | 33 % | no |
| tank breaches, mid | 3 | 2 | (scored separately) | | | – |
| **AI surrogate** (mid) | 15 | 3 | 20 % | 28 % | 47 % | no — it copies the simulator, misses included |

Misses (mid): Tolichowki ×2, Rasoolpura, Chaderghat, Moosarambagh, Balapur, Osman Nagar, Saroornagar, LB Nagar, Falaknuma, Vanasthalipuram, Rajiv Nagar. Hits: Al Jubail Colony (both storms), Phool Bagh.
Why (diagnosis, not tuned — 13 Oct must stay an untouched test):
1. **Drain sink swallows the storm.** The assumed 20 mm/h drain sink (guide C7.9) runs all storm long, and the Open-Meteo timing spreads the gauge totals so the peak is only ~18 mm/h. In fully built cells nothing ponds. Real drains back up when nalas are full; ours delete water forever.
2. **Rain timing too smooth.** Gauges give the right daily totals, but no hour-scale bursts. IMERG (30 min, needs a free Earthdata login) or TGDPS 15-min gauges would fix this.
3. **Musi overflow** (Chaderghat, Moosarambagh) needs the Osman/Himayat Sagar releases and the upstream catchment, which are not modelled.
4. Lake spillover places (Tolichowki, Saroornagar, Balapur) need lake full-tank levels and weirs; lakes here start 0.5 m below their spill point and overflow only by DEM.
Next fixes, to be tested on OTHER storms first: drains that hand water to the nearest nala instead of deleting it, a blockage factor, sub-daily rain from IMERG, reservoir releases.

## v2 drains (17 Dec 2026, after the first Oct 2020 check)
**Change:** drains no longer delete water. Each cell's drain flow (capacity × built-up fraction, minus 25 % blockage) is carried to the nearest receiving cell — an OSM nala, a DEM channel draining ≥ 2.25 km², or a lake (median 0.47 km away for built-up cells, at most 2.2 km). Flow falls to zero as the receiver's water rises to within 0.3 m of street level (backed-up outfall). Water is conserved; nothing leaves except at the grid edge. All values in `configs/assumptions.yaml` (drains.mode, receiver_min_upstream_cells, backwater_m, blockage), chosen before re-running, not tuned. `sim/flood_sim.c` keeps the old behaviour as `drain_mode 0`.
- Physics tests (`scripts/test_sim.py`): still PASS (still water, no rain, mass error 0.0000 %).
- Old vs new on four storms that are not Oct 2020 (`scripts/compare_drains.py`, `checks/drains_v1_v2.png`): v1 deleted 18–34 % of the rain; flooded built-up area rises from 0.3–15 km² to 15–37 km², water now gathers along the city's nala network. No real observations exist for these storms, so this is a plausibility check only.
- All 50 storms re-simulated, all pass the mass check. v1 numbers kept in `scenarios.csv` as `*_v1` columns.

**Oct 2020 places test, run once with v2 (same pass marks):**

| Simulation, drains | Hits / 15 | Hit rate | Random mean | Random 95th pct | Pass |
|---|---|---|---|---|---|
| low | 10 | 67 % | 53 % | 73 % | no |
| mid | 9 | 60 % | 46 % | 67 % | no |
| high | 9 | 60 % | 41 % | 60 % | no |

Up from 20 % (mid) and stable across drain settings, but still **FAIL**: below 70 %, and not clearly better than random built-up points (more of the city floods now, so random points hit more too). Misses (mid): Moosarambagh (Musi — needs reservoir releases), Osman Nagar, LB Nagar, Falaknuma, Vanasthalipuram, Rajiv Nagar (0.13 m, just under).
**Honesty note:** the drain change was motivated by the first look at this test, so 13 Oct 2020 is no longer a fully blind test. No value was tuned on it, and it was run once. Further changes must be checked on other storms (and on waterlogging points once GHMC shares them) before touching 13 Oct again.

**Surrogate retrained on the v2 simulations** (same settings, 12,000 steps, 20.7 min). Test, 6 held-out storms, scored against the SIMULATOR (v1 numbers in `runs/model_v1/`):

| Method | CSI | POD | FAR | Wet RMSE (m) | Peak-area error | Max-depth CSI |
|---|---|---|---|---|---|---|
| **Surrogate v2** | **0.863** | 0.904 | 0.058 | 0.183 | −4.2 % | 0.843 |
| Nearest training storm | 0.622 | 0.676 | 0.173 | 0.526 | −23.5 % | 0.605 |
| Always dry | 0.000 | 0.000 | – | 1.082 | −100 % | 0.000 |

Per storm CSI / peak-area: Oct 2020 13–14 0.91 / −3 %; Oct 2020 17–18 0.89 / −3 %; Oct 2020 low drains 0.90 / −8 %; T10 24 h 0.95 / −1 %; T25 3 h 0.95 / +1 %; moving cell 2 0.57 / −11 %. Meets the CSI 0.80 and ±15 % peak-area targets **against the simulator** on average; the moving cell is still the weak storm.
AI on the Oct 2020 places test: 10 / 15 (67 %) vs random 95th percentile 67 % → **FAIL** (not above random, below 70 %). Demo data re-exported with v2.
Still to fix for real-world accuracy: sub-daily rain timing (IMERG, needs a NASA Earthdata login), Osman/Himayat Sagar releases, lake full-tank levels, checked place and gauge locations.

## More moving storm cells (17 Dec 2026)
Added 14 moving cells (`make_storms.py --add-cells 14`, seed 11): peak 40–150 mm/h, 8–40 km/h, any direction, sigma 3–10 km, 3–5 h, tracks up to 15 km off centre. Existing storms untouched. All pass the mass check (0.0000 %). cell_17 floods nothing (0 km²), so it was swapped to training and cell_12 (21 km²) made a test storm instead — decided on flood size only, before any model results. Now 64 storms: 51 train, 5 val, 8 test (3 moving cells).
Retrained (same settings, 12,000 steps). Test, 8 held-out storms, scored against the SIMULATOR (previous run in `runs/model_v2/`):

| Method | CSI | POD | FAR | Wet RMSE (m) | Peak-area error | Max-depth CSI |
|---|---|---|---|---|---|---|
| **Surrogate** | **0.852** | 0.905 | 0.068 | 0.188 | −4.3 % | 0.837 |
| Nearest training storm | 0.548 | 0.628 | 0.258 | 0.556 | −13.3 % | 0.543 |
| Always dry | 0.000 | 0.000 | – | 1.004 | −100 % | 0.000 |

Moving cells (CSI / peak area): cell_2 0.68 / −11 % (was 0.57 / −11 %); cell_12 0.75 / −13 %; cell_18 0.78 / +2 %. Other storms unchanged within ±0.01 CSI. Mean CSI is slightly lower than the 6-storm 0.863 because the test set now holds 3 cells, the hardest kind — not comparable one-to-one. Cells remain the weakest class and are below the 0.80 target.
AI on the Oct 2020 places test: unchanged, 10 / 15 (67 %) vs random 95th percentile 67 % → FAIL. Demo now also offers cell_18 (held-out test).

## v4 surrogate: twice the training storms (18 Dec 2026)
**Diagnosis first** (`scripts/diagnose_surrogate.py`): v3 scored CSI 0.94 on training storms but 0.85 on test storms. It was not undertrained; it had seen too few storms (51) to generalise. 64 % of wrong cells occurred while rain was falling; slight under-prediction (−3 cm) on test storms.
**Fix: more varied training storms** (`make_storms.py --add-more`, seed 23), all split = train, none derived from a val or test storm:
- 24 design storms with non-uniform rain (smooth ±30 % pattern, ~7 km), return period 2–100 y, durations 1.5–18 h (3 h and 24 h left out because the test design storms use them), peak anywhere from 15 % to 85 % of the storm, random AMC I/II/III and drains low/mid/high;
- 24 moving cells, a third of them two cells at once; cells close to a test cell were rejected;
- 16 training real storms with the rain shifted 2–10 km and scaled ×0.7–1.4.
All 128 storms pass the mass check. 115 train, 5 val, 8 test (unchanged). Trained 20,000 steps (was 12,000) because there is twice the data; 44 min. Model unchanged. Two things changed together (data and steps), so the gain is not split between them.

Test, same 8 held-out storms, scored against the SIMULATOR (v3 files in `runs/model_v3/`):

| Method | CSI | POD | FAR | Wet RMSE (m) | Peak-area error | Max-depth CSI |
|---|---|---|---|---|---|---|
| **Surrogate v4** | **0.890** | 0.932 | 0.049 | 0.143 | −1.6 % | 0.877 |
| Surrogate v3 | 0.852 | 0.905 | 0.068 | 0.188 | −4.3 % | 0.837 |
| Nearest training storm | 0.501 | 0.563 | 0.315 | 0.585 | −18.3 % | 0.503 |
| Always dry | 0.000 | 0.000 | – | 1.004 | −100 % | 0.000 |

Per storm CSI v3 → v4: Oct 2020 13–14 0.91 → 0.92; Oct 2020 17–18 0.89 → 0.91; Oct 2020 low drains 0.90 → 0.92; T10 24 h 0.95 → 0.96; T25 3 h 0.95 → 0.95; cell_2 0.68 → 0.76; cell_12 0.75 → 0.82; cell_18 0.78 → 0.88. Every test storm improved or held. Meets the long-term targets (CSI 0.80, peak area ±15 %) **against the simulator** on 7 of 8 storms; cell_2 (0.76) is the one below.
Validation CSI 0.83 → 0.88. Oct 2020 real-places test for the AI: still 10 / 15 (67 %) = random 95th percentile → FAIL. Better copying of the simulator cannot fix the simulator's own misses.

## Asked for CSI 0.99: how high can it go? (18 Dec 2026)
**Ceiling test** (`scripts/ceiling.py`, results `runs/ceiling/ceiling.csv`): each of the 8 test storms re-run in the simulator with all rain multiplied by 0.98, 0.99, 1.01 or 1.02, then scored against the original run exactly as the AI is scored (0.15 m, lakes excluded). All 32 runs pass the mass check (0.0000 %).

| Rain change | −2 % | −1 % | +1 % | +2 % |
|---|---|---|---|---|
| Mean CSI, simulator vs itself | 0.979 | 0.990 | 0.989 | 0.979 |

Worst storms are the moving cells (cell_2 0.965 at ±2 %). So **CSI 0.99 against the simulator means matching it as closely as a 1 % change in rain does**. No rain gauge, radar or reanalysis is that accurate (errors of 10–30 % are normal), so above ~0.98 the extra agreement carries no real-world meaning. It is still a useful target for how well the AI copies the simulator.
**v4 on its own training storms**: CSI 0.937 (best single storm 0.957), test 0.890. It cannot reach 0.99 even on storms it has seen, so it also needs more capacity, not only more data.

### v5 (bigger model) stopped early (18 Dec 2026)
- v5: widths 32, 64, 128, 192, 256; spatial scales 1-96; planned 40,000 steps. Stopped at step 25,000 because the laptop had to shut down (the learning rate was still high, so this is not its final quality).
- Same 8 test storms, scored against the **simulator** (not real floods), 0.15 m, lakes excluded:

| Model | CSI | POD | FAR | wet RMSE | peak-area error | max-depth CSI |
|---|---|---|---|---|---|---|
| v4 (current, in demo) | 0.890 | 0.932 | 0.049 | 0.143 m | -1.6 % | 0.877 |
| v5 @ 25k steps | 0.887 | 0.937 | 0.057 | 0.149 m | -0.9 % | 0.887 |

- Result: no real improvement yet. v4 stays in `runs/model` and the demo. v5 checkpoint kept locally in `runs/model_v5/` and can resume to 40,000 with the same command (it resumes from `ckpt.pt`).
- CSI 0.99 is **not reached**. The ceiling test shows 0.99 is about as close as the simulator matches itself after a 1 % rain change.
