# Data report — 17 Dec 2026 (updated)

Data only: no simulator, no model. Nothing was invented, filled in or corrected. Problems are listed, not fixed.

**Bottom line:** `scripts/get_data.sh` printed **ALL DONE** (358 MB). Every raster opens and covers the study area (CLAUDE.md step 1 "done when"). Five check pictures are in `data/hyderabad/checks/`. Four things need a decision before step 2:
1. **Soil has no data for 23% of the study area:** the whole city core.
2. **OSM has very few nalas:** only 89 km tagged as drains.
3. **Open-Meteo gives 30–45% of the real 13 Oct 2020 rain.** The rain recipe in VALIDATION.md is required, not optional.
4. ~~The portal rain and our validation file date the storms a day apart.~~ Decided: the second storm uses 18 Oct (section 4).

## 0. Setup done today

- Copied everything from `~/Downloads/hyderabad-flood-complete.zip` into the project top level. The unzipped folder in Downloads was byte-identical to the zip. All of these exist: `CLAUDE.md`, `scripts/get_data.sh`, `docs/FLOOD_GUIDE.md`, `docs/VALIDATION.md`, `reference/inertial_seed.c`, and `data/validation/` with 2 CSVs.
- The older copies in `flood-validation/` were byte-identical to the new ones. I moved that folder to the macOS Trash (not deleted, so it can be restored). The rain gauge files and this report were kept.
- **Extra folder:** `hyderabad-flood-complete/` (a full duplicate of the zip) appeared inside the project at 21:13:45, before my copy ran, so I didn't put it there. It's identical to the top-level files. I left it alone; delete it if you don't want it.
- The attached `HYDERABAD_FLOOD_SURROGATE_GUIDE.md` is byte-identical to `docs/FLOOD_GUIDE.md`.
- Made `.venv` (Python 3.14; it's in `.gitignore`) with numpy, rasterio (GDAL 3.12), matplotlib and pyproj.
- New scripts, read-only, safe to re-run:
  - `scripts/check_data.py`: prints the checks below.
  - `scripts/plot_layers.py`: makes the pictures.
- No git repo exists yet, so nothing is committed, and `PROGRESS.md` isn't started.

## 1. get_data.sh run

| Run | Result |
|---|---|
| 1st | Everything downloaded **except `places.json`**. overpass-api.de answered *502, "server is currently at capacity"*. The backup mirror overpass.kumi.systems answered with an error page: its database is missing (`open64: ... osm3s_osm_base`). |
| 2nd (same command, ~1 min later) | `places.json` downloaded from overpass-api.de. **ALL DONE. Total: 358M.** |

No URL needed changing. The first failure was temporary server load. **The kumi mirror is broken right now**, so the script's fallback doesn't help until it's fixed.

## 2. Files and checks

Values below are read inside the study area (lon 78.20–78.70, lat 17.20–17.65).

| File | Size | Covers | Check | Problems |
|---|---|---|---|---|
| `dem.tif` | 39.7 MB | 1°x1° tile, 78–79°E, 17–18°N, EPSG:4326, 30 m | No NaN. 425–656 m, median 552 m. The Musi bed falls steadily west to east: about 550 m at 78.20°E, 491 m at 78.43°E, 436 m at 78.68°E | A surface model (buildings, trees, flyovers). Along the Musi a few points stand 10–25 m above the bed (bridges or buildings), as CLAUDE.md trap 2 expects |
| `landcover.tif` | 116.3 MB | 3°x3° tile, 15–18°N, 78–81°E, 10 m | Only valid classes, no no-data. Study area: built-up 25.0%, crop 29.3%, grass 23.6%, trees 12.4%, shrub 5.9%, water 1.8%, bare 1.8% | None |
| `water.tif` | 49.1 MB | 10°x10° tile, 10–20°N, 70–80°E, 30 m | 0–97%, no values above 100 (no-data) in our area. 3.6% of the area has ever been wet, 0.56% wet ≥ 75% of the time | None |
| `soil_clay_0-5cm.tif` | 0.1 MB | Homolosine. Matches 78.10–78.80, 17.10–17.75. 250 m | The CRS reads as "unknown" but is a correct Interrupted Goode Homolosine (no need to set it by hand). Clay 24–42%, median 29% | **No data (value 0) for 23.4% of the study area**, the whole city core (see picture) |
| `soil_clay_15-30cm.tif` | 0.1 MB | same | Clay median 37.5% | same no-data area |
| `soil_sand_0-5cm.tif` | 0.1 MB | same | Sand median 45% | same no-data area |
| `soil_sand_15-30cm.tif` | 0.1 MB | same | Sand median 39% | same no-data area |
| `osm.json` | 10.6 MB | 78.10–78.80, 17.10–17.75. OSM as of 17 Dec 2026 15:45 UTC | 7,326 elements, all with geometry. Has the Musi, Esi, Hussain Sagar, Osman Sagar, Himayat Sagar, Durgam Cheruvu, Fox Sagar, Mir Alam Tank, Shamirpet Lake and Ramanthapur Cheruvu. 943 water polygons, 14 dams, 11 weirs, 1,920 road bridges, 293 tunnels | **Nalas are thin:** waterway=drain 216 ways / 89 km, stream 166 / 102 km, canal 82 / 151 km, river 67 / 393 km. GHMC's major-nala network is far longer, so most nalas are not mapped. Some lines look odd: a straight N–S "river" stub at 78.18°E, and straight E–W "drains" at about 78.43°E, 17.23°N |
| `places.json` | 1.2 MB | same box | 1,760 elements: 1,435 neighbourhoods, 170 suburbs, 155 admin areas (levels 8–10, mostly wards). **All 14 places named in the validation files are found** (Tolichowki, Saroornagar, Hayathnagar, Uppal, Malkajgiri ward, Musheerabad, LB Nagar, Nagole, Bandlaguda, Peerzadiguda, Hastinapuram, Lingojiguda, Rasoolpura, Al Jubail Colony) | Names are points or ward polygons, not checked locations. Following VALIDATION.md, a person still has to check each one |
| `rain_2016.json` … `rain_2026.json` | ~1.0 MB each (11 files) | 5 points (17.30/78.30, 17.30/78.60, 17.42/78.45, 17.55/78.30, 17.55/78.60), hourly, Asia/Kolkata | Every hour present, no gaps, no negatives. Yearly totals 682–1,423 mm (2026: 349–502 mm up to 1 Dec). The wettest hour in any year is only 9–24 mm | **Too smooth** (see section 4). Recent 2026 values may still be revised by Open-Meteo |
| `gauges/telangana_weather/` (106 CSVs) | 148 MB | Daily rain per mandal, Telangana, Jan 2018 – Oct 2026 | Same as the first report: no blanks or negatives; Hyderabad, Medchal-Malkajgiri and Rangareddy present | See section 3 |
| `gauges/cwc/rainfall_manual_hr_cwc_ts_1991_2020.csv` | 343 KB | 5 CWC stations, 1998–2020 | Opens cleanly | **Not usable:** 1–2 readings a day (not hourly), and the nearest station is 144 km away |
| `data/validation/*.csv` | 5.4 KB + 1.9 KB | From VALIDATION.md | Same files as before, except 5 rain-reading dates moved from 17 to 18 Oct (decision in section 4) | `lat`/`lon` are blank on purpose |

## 3. Gauge rain problems (from the first report, still true)

- **Dates are the morning the reading was taken** (24 h to about 08:30). The 13 Oct 2020 storm is listed under **14 Oct** and the 17 Oct storm under **18 Oct**.
- **Nov 2022 is broken:** 1,296 rows, all 0.0.
- **Jan 2023, May 2025 and Jun 2025** have the day and month swapped for days 2–12.
- **Jul 2025** is missing the 30th and 31st. 9 Jul appears twice.
- **Jan–May 2019 and May 2021** have 9,000–10,000 repeated mandal-day rows with different values (several stations per mandal, no ID). They need a rule, e.g. mean or max per mandal.
- 2018 is per station, not per mandal. Its column is called `cumm_rainfall` but holds daily values.
- 8 different header layouts. Read columns by name.
- Not downloaded yet: the portal's separate "Telangana Rainfall Data" sets (2004–2026).

## 4. 13 October 2020: three sources side by side

Same 24 h window for all: 08:30 13 Oct to 08:30 14 Oct.

| Source | Rain (mm) |
|---|---|
| Open-Meteo, 5 points | **75–87** (peak hour 9–24 mm, between 17:00 and 21:00 IST on 13 Oct) |
| Telangana gauges, by mandal (dated 14 Oct) | **170–252** (Ghatkesar 252, Hayathnagar 248, Musheerabad 224, Medipally 213, Malkajgiri 197, Uppal 185, Saroornagar 170) |
| News readings (`rain_readings_oct2020.csv`), event totals | 216–323 |

- **Open-Meteo reaches only about 30–45% of the gauges.** It fails the guide's D18 check (event totals within ±20%) by a wide margin. This is the cloudburst underestimate that CLAUDE.md warns about.
- For the validation storm, Open-Meteo can supply **only the hour-by-hour shape**, scaled up to the gauge totals (the VALIDATION.md rain recipe). Its raw totals must not be used.
- The same probably holds for every real storm in step 4, so ~20 "real" storms taken straight from the rain files would all be too weak.
- Gauges vs news readings: within about 10% for most places when 13 + 14 Oct are added (first report).
- **Second storm — decided 17 Dec 2026 (Vishnu): use 18 Oct, as the gauges have it.** The gauges show 0 mm on the 17th and the rain on the 18th (24 h ending about 08:30 on the 18th, so it fell on the evening of the 17th). In `data/validation/rain_readings_oct2020.csv` I changed the 5 readings (Peerzadiguda, Nagole, Saroornagar, LB Nagar, Bandlaguda) from 2020-10-17 to **2020-10-18**. Nothing else in those rows changed.
- Left as they were:
  - The **9 rows in `flooded_places_oct2020.csv` dated 2020-10-17** (Hafiz Baba Nagar, Gulshan Iqbal Colony, Omer Colony, Lalithabagh, Phoolbagh, Indira Nagar, Shivaji Nagar, Rajiv Nagar; mostly tank breaches). Those are the calendar day the flooding was reported, not rain-reading days.
  - **Note: the rain file now mixes two date conventions, on purpose.** The 13 Oct storm rows stay 2020-10-13, the storm's name; its readings were published on the 14th (decided 17 Dec 2026, Vishnu). Under the gauge convention they would be 2020-10-14. When rain and floods are joined, use this rule:
    - The storm called "13 Oct" = gauge day 14 Oct.
    - The storm called "17 Oct" = gauge day 18 Oct.

## 5. Pictures (`data/hyderabad/checks/`)

Each shows the download window, with the study area as a dashed box.

| File | What to look at |
|---|---|
| `elevation.png` | Shaded relief, 420–652 m. The Musi valley runs west to east, and the land drops toward the east edge. **Osman Sagar and Himayat Sagar are well inside the study area** (about 78.30°E and 78.36°E), confirming CLAUDE.md trap 1: releases must go in just below the dams, not at the boundary. |
| `landcover.png` | The built-up city in the centre, crops and grass around it. Official ESA colours. |
| `water.png` | Hussain Sagar, the two reservoirs and Mir Alam Tank are clearly wet. Many small tanks are only seasonally wet. |
| `soil.png` | 4 panels (clay and sand at two depths). **Grey = no data**, which is the built-up core in all four. |
| `nalas_lakes.png` | Rivers (Musi, Esi), drains, streams, canals and 943 lakes. Shows how few nalas OSM has inside the city. |

## 6. Still missing or needing a decision

| Item | Why it matters | Options |
|---|---|---|
| Soil for the city core (23% of the study area) | CN and HSG can't be computed there | Use a single assumed HSG for built-up cells, recorded in `configs/assumptions.yaml`; or HYSOGs250m (needs an Earthdata login) |
| Most nalas | CLAUDE.md trap 3: nalas vanish at 150 m unless burned in | Ask GHMC for the nala network; meanwhile derive streams from the DEM and compare with OSM (guide D18 asks for ≥ 80% matched within 60 m) |
| Strong, realistic storm rain | Open-Meteo is about 3x too weak on 13 Oct 2020 | Scale it to the gauge daily totals; IMERG (needs an Earthdata login); 15-minute TGDPS data (needs a request) |
| ~~Which date the 17/18 Oct 2020 storm gets~~ | Decided: 18 Oct (gauge day). Rain readings updated | Done; see section 4 for the date rule |
| Broken or garbled gauge months | Nov 2022, Jul 2025, the day-month swaps, the 2019 duplicates | Ask TSDPS for clean copies; or set a de-duplication rule |
| `lat`/`lon` for the validation places, and someone to check them | Needed for the level-2 test | Fill from `places.json` (all 14 names found), then a person checks each |
| 20–30 places that stayed dry on 13 Oct 2020 | Needed to measure false alarms | Still to collect |
| FABDEM, Sentinel-1, HYSOGs, government data | Not downloaded on purpose (CLAUDE.md) | Later |
