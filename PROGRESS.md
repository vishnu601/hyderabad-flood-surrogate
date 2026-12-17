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
