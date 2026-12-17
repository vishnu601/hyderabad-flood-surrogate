# Hyderabad flood model: context for Claude Code

Read this fully first. `docs/FLOOD_GUIDE.md` is the long reference (1,530 lines): look sections up when needed, don't load it all at once. Where the two disagree, this file wins.

**Also read `docs/VALIDATION.md`.** It covers how we test against real floods and where to get public rain gauge data, and it wins over this file where they differ.

## What we are building
An AI flood predictor for Hyderabad. Input: a storm. Output: a map of water depth and speed on a 150 m grid, every 15 minutes.

1. Build city layers (elevation, lakes, nalas, land cover, soil).
2. Run a physics flood simulator on about 50 storms.
3. Train a small U-Net (with FiLM rain conditioning) to copy the simulator. This is the "surrogate".
4. Show it in a demo page: pick a storm, watch the flood spread.

## Who and when
- Team: Vishnu, Varun and Rishanth, students at MGIT, Hyderabad.
- Started the night of Thu 17 Dec 2026. The team pitches to ACIC CBIT's Community Innovator Fellowship on **Sat 19 Dec 2026**. The panel cares about a real community problem and a one-year plan.
- So: **a thin version that works end to end comes first.** Accuracy work comes after.

## Machines
- MacBook M5 Pro, 24 GB: main machine. PyTorch device `mps`.
- PC with RTX 3060, i5-12400, 16 GB RAM: backup for longer training, device `cuda`.
- Use a Python venv. If a package has no wheel for the installed Python, use an older Python (3.12).

## Decisions already made
| Topic | Decision |
|---|---|
| Map system | EPSG:32644, heights in EGM2008 |
| Area | lon 78.20-78.70, lat 17.20-17.65. Downloads are wider (78.10-78.80, 17.10-17.75) so the edges work |
| Grid | 150 m, about 355 x 333 cells, padded to a multiple of 16 |
| Time step | 15 min output |
| Simulator | Local-inertial solver in C (guide C7.2), not ANUGA for now. It is far faster. `reference/inertial_seed.c` is a starting point, read its header |
| Losses | SCS Curve Number on cumulative rain (guide B5.2, C7.3) |
| Drains | A sink in mm/h (guide C7.9), as a separate layer |
| Model | U-Net + FiLM with widths 16, 32, 64, 96, 128 first. Three outputs: depth, speed, wet probability |
| Bangkok repo | Not needed. We have no link to it, and we are writing our own code. Ask Vishnu if you want it |

## Data
Run `bash scripts/get_data.sh`. It saves about 250 MB to `data/hyderabad/raw/`, checks each file, and skips good files when run again. Its logic was tested with stand-in downloads; the real URLs have **not** been downloaded yet, so expect to fix one if a service has changed.

| File | What | Size | Notes |
|---|---|---|---|
| `dem.tif` | Copernicus GLO-30 elevation | 40 MB | EPSG:4326, EGM2008. A **surface** model: includes buildings, trees and flyovers |
| `landcover.tif` | ESA WorldCover 2021, 10 m | 116 MB | Covers 3 x 3 degrees. Read only our window |
| `water.tif` | JRC water occurrence 1984-2021, 0-100 % | 49 MB | 10 x 10 degree tile, values above 100 are no-data. Read only our window |
| `soil_{clay,sand}_{0-5cm,15-30cm}.tif` | SoilGrids | < 2 MB total | g/kg (divide by 10 for %). Homolosine metres (`+proj=igh +datum=WGS84 +units=m`); set it by hand if the CRS doesn't read |
| `osm.json` | Waterways, lakes, main roads, bridges, tunnels | ~10-30 MB (estimate) | Overpass JSON with geometry |
| `places.json` | Suburbs, admin areas | few MB (estimate) | For labels and area statistics |
| `rain_2016..2026.json` | Hourly rain at 5 points (Open-Meteo archive, reanalysis) | ~11 MB (estimate) | A list of 5 locations per file, local time. **Coarse: it underestimates cloudbursts** |

Keep about 15 GB free for simulation output and packages.

### Not downloaded, on purpose
| Data | Size | Why not now |
|---|---|---|
| FABDEM (bare-earth elevation) | ~2 GB zip for our 10 x 10 degree block | Best upgrade after v1. Non-commercial licence. Page: data.bris.ac.uk, dataset s5hqmjcdj8yo2ibzi9b4ew3sn |
| GPM IMERG rain | varies by subset | Needs a free NASA Earthdata login |
| Sentinel-1 flood images | roughly 1 GB per scene (estimate) | For checking October 2020 later |
| HYSOGs250m soil groups | check on the site | Needs an Earthdata login. Use SoilGrids for now |

### Must be requested from government (nobody has these yet)
Nala widths, depths and capacity (GHMC), lake full-tank levels (HMDA), Osman Sagar and Himayat Sagar release records (HMWSSB / Irrigation), 15-minute rain gauges (TGDPS), known waterlogging points (GHMC / Traffic Police). Until then use assumptions, and put every one in `configs/assumptions.yaml` with its source or the word "assumed".

## Traps to avoid
1. **Reservoirs look to be inside our area**, not at the west edge as the guide says. Check on the map, then inject releases just downstream of each dam, not at the domain boundary.
2. **Buildings and flyovers act as dams** in this elevation data. Remove bridges, and in built-up cells use a low percentile (say the 20th) of the 30 m heights instead of the mean. Try it and look at the result.
3. **Nalas vanish at 150 m.** Burn them in and aggregate the burned layer with `min` (guide D1).
4. **Keep real dips** such as underpasses. Use the filled DEM only for flow direction and HAND, never in the simulator.
5. **Don't use log1p on elevation.** The city is at about 500 m, so use a z-score.
6. **Open boundaries:** let water leave where streams exit, or it piles up at the edges.
7. **No leakage:** split by storm. Scaled copies stay on the same side as the original storm.
8. **Solver:** the seed clips negative depth, which can create water. Add an outflow limiter and report mass error for every run. Reject above 1 %.
9. Lakes start full or partly full. Don't count normal lake water as flooding: subtract a dry run or mask lakes.

## Plan, with a check after each step
Commit after each step. Save what you did and the results in `PROGRESS.md`.

| # | Step | Done when |
|---|---|---|
| 1 | Download data | Script prints ALL DONE. Every raster opens and covers our area |
| 2 | Build `data/hyderabad/static_layers_150m.nc` | No NaN inside. Hillshade, lakes and nalas plotted and looked at. Musi bed falls from west to east |
| 3 | Simulator | Still water stays still. No rain gives no flood. Mass error under 1 %. One 100 mm storm looks sensible on the map |
| 4 | 50 storms: ~20 real (rain files), ~20 design storms incl. moving cells, ~10 scaled or wet-ground | All pass the mass check. `scenarios.csv` lists rain, class and split |
| 5 | Train v1 | Beats two simple baselines on held-out storms: "always dry" and "nearest training storm" |
| 6 | Demo page (FastAPI or static) | Pick a storm, play the flood over a map, see depth at a point and the worst areas |
| 7 | Reality check | Compare October 2020 with published flooded localities. Write down misses as well as hits |

- Hold out the **October 2020** storm from training. It is the headline test.
- Report test CSI at 0.15 m, false alarm ratio, wet-cell RMSE and peak-area error, with the number of test storms.
- Long-term targets are CSI 0.80 and peak-area error within 15 %. v1 may miss them. Say so if it does.
- If time runs short before Saturday: steps 1-3 plus the demo page running on **simulator** output is already a good demo. Label it "simulation", not "AI".

Rough speed, measured on a slow 2-core cloud machine: one simulated day took 14 s, and one training step (batch 2, small U-Net) took 0.6 s. The Mac should be faster.

## Honesty rules for anything the panel sees
- Accuracy scores are against **our simulator**, not real floods, until step 7 says otherwise. Always say which.
- Call it a prototype, not a warning system.
- Never show Bangkok's results as ours.
- Show assumed values as assumed.
- Credit on the demo page: Copernicus DEM, ESA WorldCover, EC JRC/Google, SoilGrids (ISRIC), OpenStreetMap contributors, Open-Meteo. Check each licence before any commercial use.

## How to work with Vishnu
Short, direct updates. Test before saying something works. For overnight jobs, do a short dry run first, then start the long one. Make long jobs resumable.
