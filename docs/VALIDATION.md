# How we earn trust in this model

This file adds to `CLAUDE.md` and wins where they differ. The simulator must be checked against real floods **before** the AI is trained on it. An AI that copies a wrong simulator perfectly is still wrong.

## Correction to CLAUDE.md
Some rain gauge data **is** public. Only the fine 15-minute station records still need a request to TGDPS.

| Data | Where | Good for | Limits |
|---|---|---|---|
| Telangana Weather Data, yearly (2018 on) | data.telangana.gov.in, search "Telangana Weather Data 2020" (4 CSV files). Also listed on aikosh.indiaai.gov.in | Real daily rain by mandal, from about 584 stations in 2020 | Daily totals, no coordinates |
| CWC hourly rain, Telangana 1991-2020 | https://nwdp.nwic.gov.in/dataset/108547b2-4739-417e-aa2e-2c01ad857169/resource/fc65bc87-74a4-43c5-8e78-e5ba9751039c/download/rainfall_manual_hr_cwc_ts_1991_2020.csv | Hourly shape of storms | Not opened yet: check if any station is near Hyderabad |

**Rain recipe:** take the daily total per mandal from the gauges, and the hour-by-hour shape from Open-Meteo, IMERG or CWC. Scale the shape so the day adds up to the gauge total. Never use raw Open-Meteo totals for a validation storm without this.

## Files here
- `data/validation/flooded_places_oct2020.csv`: places reported flooded, with date, cause and source link. From news and one Wikipedia list, so it covers places that got reported, not every place that flooded.
- `data/validation/rain_readings_oct2020.csv`: reported gauge readings. Reports differ a little by cut-off time.

`lat` and `lon` are blank on purpose. Fill them from `places.json` or OSM, then a person who knows the city checks each one and puts their name in `location_checked_by`. Do not guess a location.

## Two kinds of flood
- **Rain, nala, river and lake spillover:** the model should catch these.
- **`tank_breach`:** a lake bund broke. Rain alone can't predict that. Score these separately, and run them as "what if this bund breaks" scenarios.

## The tests
Write the pass marks down before running them. Don't move them afterwards.

| Level | Test | Pass mark | What you may then say |
|---|---|---|---|
| 1. Physics works | Still water, no rain, mass error | Still, dry, under 1 % | "The simulator obeys physics" |
| 2. Right places | 13 Oct 2020 with gauge-corrected rain. Count listed places (not breaches) with water of 0.15 m or more within 300 m | At least 70 % hit, **and** clearly better than the same number of random built-up points | "It reproduces the 2020 flood pattern" |
| 3. Right on unseen storms | At least 3 other storms, never used for tuning | Same marks as level 2 | "It holds up on storms it wasn't tuned on" |
| 4. Right in advance | Monsoon 2027: save each forecast with a timestamp before the rain, then compare | Agreed with an expert reviewer | "It has a track record" |

- The random-points comparison matters. A model that floods the whole city hits 100 %.
- Also collect 20-30 places that stayed dry in the same storm. Without them, false alarms can't be measured.
- Tune Manning n, curve number and drain capacity on **other** storms and on known waterlogging points. Keep 13 Oct 2020 as the final exam. Once you tune on it, it stops being a test.
- Run each validation storm with low, middle and high drain capacity. If the answer flips, show the range.
- The AI is judged twice: against the simulator, and against real places.

## What it can't be trusted for, even after level 3
Exact depth on one street (cells are 150 m), bund breaches, blocked drains on the day, or any decision where someone could get hurt. Official IMD, GHMC and HYDRAA warnings come first.

## Work to learn from
- Manchikatla and Umamahesh 2022, Hyderabad PCSWMM study of the October 2020 event, checked against waterlogging points and social media posts: https://doi.org/10.2166/wp.2022.291
- Naresh and Gopal Naik 2023 (Osmania University), Kukatpally basin, 13 Oct 2020, HEC-RAS: https://doi.org/10.2991/978-94-6463-252-1_36
- Bora, Saipriya and Regonda 2026 (IIT Hyderabad), GHMC Zone 5, checked against geotagged crowd photos: https://meetingorganizer.copernicus.org/EGU26/EGU26-16513.html
