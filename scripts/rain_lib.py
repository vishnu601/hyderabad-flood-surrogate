"""Rain for the simulator (VALIDATION.md recipe): daily totals from Telangana gauges, hourly shape from Open-Meteo.

- load_gauges(): every Telangana Weather CSV -> one table (date = morning of the reading, district, mandal, rain_mm)
  for the districts around Hyderabad. Seven header layouts handled. Fixes: day/month swaps are corrected using the
  month in the file name; conflicting duplicate rows are DROPPED (never averaged or guessed); Nov 2022 is skipped
  (every value is 0); 2018 has one row per station, averaged per mandal.
- gauge_points(): mandal name -> OSM place point from places.json. NOT checked by a person (see assumptions.yaml).
- storm_rain(): rain per 15 min on a coarse 2.4 km grid (16 x 16 model cells), upsampled bilinearly to 150 m.
"""
import calendar
import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "hyderabad", "raw")
DISTRICTS = ("hyderabad", "medchal", "rangareddy", "ranga reddy", "sangareddy", "vikarabad", "yadadri")
SKIP_FILES = ("November 2022",)   # DATA_REPORT: all 1,296 rows are 0
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
COARSE = 16                      # coarse rain grid = 16 x 150 m = 2.4 km
_G = None


def _norm(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


def _parse_dates(s, year, month):
    """Parse one file's date strings; where a parse puts a row in the wrong month, try day/month swapped."""
    s = s.astype(str).str.strip()
    best = None
    for fmt in ("%Y-%m-%d", "%d-%b-%y", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%b-%Y", "%m/%d/%Y", "%Y-%m-%d %H:%M:%S"):
        d = pd.to_datetime(s, format=fmt, errors="coerce")
        n = ((d.dt.year == year) & (d.dt.month == month)).sum()
        if best is None or n > best[0]:
            best = (n, d, fmt)
    n, d, fmt = best
    wrong = d.notna() & (d.dt.month != month)
    if wrong.any():   # e.g. 2023-02-01 meant 1 Feb? no: file is January -> swap to 2023-01-02
        sw = pd.to_datetime(d[wrong].dt.strftime("%Y-%d-%m"), format="%Y-%m-%d", errors="coerce")
        d.loc[wrong] = sw.where(sw.dt.month == month)
    return d.where((d.dt.year == year) & (d.dt.month == month))


def load_gauges(cache=True):
    global _G
    if _G is not None:
        return _G
    cpath = os.path.join(ROOT, "cache", "gauges_daily.parquet")
    if cache and os.path.exists(cpath):
        _G = pd.read_parquet(cpath)
        return _G
    frames, log = [], []
    for f in sorted(glob.glob(os.path.join(RAW, "gauges", "telangana_weather", "*.csv"))):
        name = os.path.basename(f)
        if any(k in name for k in SKIP_FILES):
            log.append(f"skip {name} (known broken)")
            continue
        m = re.search(r"data (\w+) (\d{4})", name)
        month, year = MONTHS[m.group(1).lower()], int(m.group(2))
        d = pd.read_csv(f, encoding_errors="replace", low_memory=False)
        d.columns = [c.strip().lower() for c in d.columns]
        rc = next(c for c in d.columns if c.startswith(("rain", "cumm_rain")))
        d = d[d["district"].astype(str).str.lower().str.startswith(DISTRICTS)]
        out = pd.DataFrame({"date": _parse_dates(d["date"], year, month), "district": d["district"].astype(str).str.strip(),
                            "mandal": d["mandal"].astype(str).str.strip(), "rain_mm": pd.to_numeric(d[rc], errors="coerce")})
        if "location" in d.columns:   # 2018: per station -> mean per mandal and day
            out = out.groupby(["date", "district", "mandal"], as_index=False)["rain_mm"].mean()
        frames.append(out.dropna())
    g = pd.concat(frames, ignore_index=True)
    g["key"] = g["district"].str.lower().str[:4] + "|" + g["mandal"].map(_norm)
    # conflicting duplicates (same mandal, same day, different values): drop them, never pick one
    agg = g.groupby(["date", "key"])["rain_mm"].agg(["min", "max", "first", "size"])
    conflict = agg["max"] - agg["min"] > 0.05
    g = agg.loc[~conflict, "first"].rename("rain_mm").reset_index()
    g["dropped_conflicts"] = 0
    print(f"gauges: {len(g)} mandal-days kept, {conflict.sum()} conflicting mandal-days dropped; " + "; ".join(log))
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    g.to_parquet(cpath)
    _G = g
    return g


ALIASES = {  # gauge mandal spelling -> OSM spelling (spelling only; locations NOT checked by a person)
    "golkonda": "golconda", "dundigalgandimaisamma": "dundigal", "qutballapur": "quthbullapur",
    "tirumalgiri": "trimulgherry", "bachpalle": "bachupally", "ramachandrapuram": "ramachandrapuram",
    "basheerabad": "_none_", "turkapalle": "_none_", "turkapallem": "_none_", "nizampet": "_none_", "bomraspeta": "_none_",   # far-away mandals with near-by namesakes
}


def _key(s):
    """Loose spelling key: Telugu place names are romanised many ways (palle/pally/palli, peta/pet, oo/u, ee/i)."""
    s = _norm(s)
    for a, b in (("pallem", "pal"), ("palle", "pal"), ("pally", "pal"), ("palli", "pal"), ("peta", "pet"), ("guda", "gud"),
                 ("nagar", "ngr"), ("puram", "pur"), ("abad", "abd"), ("th", "t"), ("dh", "d"), ("kh", "k"), ("bh", "b"),
                 ("oo", "u"), ("ee", "i"), ("aa", "a"), ("w", "v"), ("y", "i")):
        s = s.replace(a, b)
    return re.sub(r"(.)\1+", r"\1", s)


def _place_index():
    """key -> (rank, lon, lat, name, source). Lower rank wins: mandal boundary < town < village < other."""
    rank = {"6": 0, "7": 0, "5": 3, "town": 1, "city": 1, "village": 2, "suburb": 2, "hamlet": 4, "neighbourhood": 4, "locality": 5}
    idx = {}
    for fname in ("places_extra.json", "places.json"):
        path = os.path.join(RAW, fname)
        if not os.path.exists(path):
            continue
        for e in json.load(open(path))["elements"]:
            t = e.get("tags", {})
            lat = e.get("lat") or e.get("center", {}).get("lat"); lon = e.get("lon") or e.get("center", {}).get("lon")
            if lat is None or t.get("name", "").lower().startswith("ward "):
                continue
            r = rank.get(t.get("admin_level") if t.get("boundary") == "administrative" else t.get("place"), 6)
            for k in ("name", "name:en", "alt_name"):
                if t.get(k):
                    kk = _key(re.sub(r"\b(mandal|mandalam|rural|urban)\b", "", t[k], flags=re.I))
                    if kk not in idx or r < idx[kk][0]:
                        idx[kk] = (r, lon, lat, t[k], fname)
    return idx


def gauge_points():
    """Return DataFrame key, mandal, lon, lat, matched_name, rank for gauges inside the download window (+5 km)."""
    idx = _place_index()
    g = load_gauges()
    rows = []
    for key in sorted(g["key"].unique()):
        m = key.split("|", 1)[1]
        if not m:
            continue
        hit = idx.get(_key(ALIASES.get(m, m)))
        if hit and 78.05 <= hit[1] <= 78.85 and 17.05 <= hit[2] <= 17.80:
            rows.append(dict(key=key, mandal=m, lon=hit[1], lat=hit[2], matched_name=hit[3], rank=hit[0], source=hit[4]))
    gp = pd.DataFrame(rows)
    # several spellings of one mandal (e.g. medchal/medchel) map to one point: keep them, they never overlap in time
    return gp


def daily_table():
    """date x gauge table of daily rain (NaN = no reading) for the matched gauges."""
    g = load_gauges()
    gp = gauge_points()
    t = g[g["key"].isin(gp["key"])].pivot(index="date", columns="key", values="rain_mm")
    return t[gp["key"]], gp


# ---------------- Open-Meteo hourly shape ----------------
_OM = None


def open_meteo():
    """Hourly precipitation at the 5 Open-Meteo points: DataFrame index=local time (hour ending), columns 0..4."""
    global _OM
    if _OM is None:
        parts, locs = [], None
        for f in sorted(glob.glob(os.path.join(RAW, "rain_20*.json"))):
            r = json.load(open(f))
            locs = [(p["longitude"], p["latitude"]) for p in r]
            parts.append(pd.DataFrame({i: p["hourly"]["precipitation"] for i, p in enumerate(r)},
                                      index=pd.to_datetime(r[0]["hourly"]["time"])))
        _OM = (pd.concat(parts).sort_index(), np.array(locs))
    return _OM


# ---------------- grids ----------------
def coarse_centres(s):
    """lon/lat of coarse-cell centres (ny_c, nx_c)."""
    ny, nx = s.sizes["y"], s.sizes["x"]
    lon = s.lon.values.reshape(ny // COARSE, COARSE, nx // COARSE, COARSE).mean((1, 3))
    lat = s.lat.values.reshape(ny // COARSE, COARSE, nx // COARSE, COARSE).mean((1, 3))
    return lon, lat


def _xy_km(lon, lat):
    return np.asarray(lon) * 106.2, np.asarray(lat) * 110.6   # local km at 17.4 N


def idw(values, glon, glat, clon, clat, power=2, k=8):
    """Inverse-distance weighting of gauge values (NaN = missing, skipped) to points clon/clat."""
    ok = ~np.isnan(values)
    if ok.sum() == 0:
        return np.full(clon.shape, np.nan)
    gx, gy = _xy_km(glon[ok], glat[ok]); cx, cy = _xy_km(clon.ravel(), clat.ravel())
    d = np.hypot(cx[:, None] - gx[None], cy[:, None] - gy[None]) + 0.5
    kk = min(k, ok.sum())
    idx = np.argsort(d, 1)[:, :kk]
    dd = np.take_along_axis(d, idx, 1); w = dd ** -power
    return ((values[ok][idx] * w).sum(1) / w.sum(1)).reshape(clon.shape)


def upsample(c, ny, nx):
    """Bilinear upsample of (..., ny_c, nx_c) to (..., ny, nx), cell-centre aligned."""
    from scipy.ndimage import map_coordinates
    nyc, nxc = c.shape[-2:]
    yy = (np.arange(ny) + 0.5) / COARSE - 0.5; xx = (np.arange(nx) + 0.5) / COARSE - 0.5
    Y, X = np.meshgrid(np.clip(yy, 0, nyc - 1), np.clip(xx, 0, nxc - 1), indexing="ij")
    flat = c.reshape(-1, nyc, nxc)
    out = np.stack([map_coordinates(a, [Y, X], order=1) for a in flat])
    return out.reshape(c.shape[:-2] + (ny, nx)).astype("float32")


def real_storm_coarse(gauge_days, s):
    """Rain per 15 min on the coarse grid for consecutive gauge days.
    Gauge day D = 24 h ending about 08:30 on D. Open-Meteo hours ending 09:00 (D-1) .. 08:00 (D) are used
    (a 30 min offset, assumed). Each hour is split into four equal 15-min blocks (assumed).
    Per coarse cell: total = IDW of gauges; shape = IDW blend of the normalised Open-Meteo shapes.
    If Open-Meteo has no rain that day at all, the day's rain is spread evenly and the day is flagged."""
    tab, gp = daily_table()
    om, locs = open_meteo()
    clon, clat = coarse_centres(s)
    out, flags, totals = [], [], []
    for D in gauge_days:
        D = pd.Timestamp(D)
        vals = tab.loc[D].values.astype(float) if D in tab.index else np.full(len(gp), np.nan)
        tot = idw(vals, gp.lon.values, gp.lat.values, clon, clat)
        hrs = pd.date_range(D - pd.Timedelta(hours=15), periods=24, freq="h")   # hour ending 09:00 D-1 .. 08:00 D
        sh = om.reindex(hrs).fillna(0).values                                   # (24, 5)
        ssum = sh.sum(0)
        norm = np.where(ssum > 0.1, sh / np.maximum(ssum, 1e-9), np.nan)
        if np.isnan(norm).all():
            norm = np.full_like(sh, 1 / 24); flags.append(f"{D.date()}: Open-Meteo dry, spread evenly")
        okp = ~np.isnan(norm[0])
        ox, oy = _xy_km(locs[okp, 0], locs[okp, 1]); cx, cy = _xy_km(clon.ravel(), clat.ravel())
        w = (np.hypot(cx[:, None] - ox[None], cy[:, None] - oy[None]) + 0.5) ** -2
        w /= w.sum(1, keepdims=True)
        shape = (norm[:, okp] @ w.T).reshape(24, *clon.shape)                   # (24, nyc, nxc), sums to 1
        hourly = shape * tot[None]
        out.append(np.repeat(hourly / 4.0, 4, axis=0))
        totals.append(dict(day=str(D.date()), gauges=int((~np.isnan(vals)).sum()), gauge_max=float(np.nanmax(vals)) if (~np.isnan(vals)).any() else 0.0,
                           grid_mean=float(np.nanmean(tot)), om_mean=float(sh.mean(1).sum())))
    return np.concatenate(out).astype("float32"), flags, totals
