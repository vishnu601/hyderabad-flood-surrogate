"""Check every raw file from scripts/get_data.sh. Reads only; changes nothing.

Run:  .venv/bin/python scripts/check_data.py
Prints a plain-text report. Values are read inside the study area
(lon 78.20-78.70, lat 17.20-17.65) unless a line says otherwise.
"""
import collections
import glob
import json
import os
import sys

import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.windows import from_bounds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "hyderabad", "raw")
AOI = (78.20, 17.20, 78.70, 17.65)       # study area: W, S, E, N
DL = (78.10, 17.10, 78.80, 17.75)        # download window
IGH = CRS.from_proj4("+proj=igh +datum=WGS84 +units=m +no_defs")

problems = []


def note(msg):
    problems.append(msg)
    print("  PROBLEM:", msg)


def covers(bounds, box):
    return bounds[0] <= box[0] and bounds[1] <= box[1] and bounds[2] >= box[2] and bounds[3] >= box[3]


def read_window(path, box, crs_override=None):
    with rasterio.open(path) as s:
        crs = crs_override or s.crs
        if crs.to_epsg() == 4326:
            win = from_bounds(*box, transform=s.transform)
        else:
            t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            xs, ys = t.transform([box[0], box[2], box[0], box[2]], [box[1], box[1], box[3], box[3]])
            win = from_bounds(min(xs), min(ys), max(xs), max(ys), transform=s.transform)
        a = s.read(1, window=win.round_offsets().round_lengths(), boundless=False)
        return a, s


def lonlat_bounds(s, crs_override=None):
    crs = crs_override or s.crs
    if crs.to_epsg() == 4326:
        return tuple(s.bounds)
    t = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    b = s.bounds
    # corner points; for Homolosine the narrowest longitude is at the top edge
    lons, lats = t.transform([b.left, b.right, b.left, b.right], [b.bottom, b.bottom, b.top, b.top])
    return (max(lons[0], lons[2]), min(lats), min(lons[1], lons[3]), max(lats))


def raster_checks():
    print("\n== Rasters")
    for name in ["dem.tif", "landcover.tif", "water.tif"] + sorted(os.path.basename(p) for p in glob.glob(os.path.join(RAW, "soil_*.tif"))):
        p = os.path.join(RAW, name)
        if not os.path.exists(p):
            note(f"{name} missing")
            continue
        soil = name.startswith("soil")
        with rasterio.open(p) as s:
            crs = IGH if soil else s.crs
            lb = lonlat_bounds(s, crs)
            print(f"{name}: {os.path.getsize(p)/1e6:.1f} MB, {s.width}x{s.height} {s.dtypes[0]}, "
                  f"lon {lb[0]:.3f}-{lb[2]:.3f}, lat {lb[1]:.3f}-{lb[3]:.3f}")
            if not covers(lb, DL):
                note(f"{name} does not cover the download window {DL}")
        a, _ = read_window(p, AOI, IGH if soil else None)
        a = a.astype("float64")
        if name == "dem.tif":
            bad = ~np.isfinite(a)
            print(f"  study area: {a.size} px, NaN {bad.sum()}, min {np.nanmin(a):.1f} m, "
                  f"p1 {np.nanpercentile(a,1):.1f}, median {np.nanmedian(a):.1f}, p99 {np.nanpercentile(a,99):.1f}, max {np.nanmax(a):.1f}")
            if bad.any():
                note("dem.tif has NaN in the study area")
            if np.nanmin(a) < 300 or np.nanmax(a) > 900:
                note("dem.tif heights outside 300-900 m in the study area")
        elif name == "landcover.tif":
            vals, cnt = np.unique(a, return_counts=True)
            lab = {0: "no data", 10: "trees", 20: "shrub", 30: "grass", 40: "crop", 50: "built-up", 60: "bare",
                   70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss"}
            print("  study area classes: " + ", ".join(f"{lab.get(int(v), v)} {100*c/a.size:.1f}%" for v, c in zip(vals, cnt)))
            if set(vals.astype(int)) - set(lab):
                note(f"landcover.tif has unknown class values {set(vals.astype(int)) - set(lab)}")
            if (a == 0).any():
                note(f"landcover.tif has {int((a == 0).sum())} no-data pixels in the study area")
        elif name == "water.tif":
            nd = a > 100
            v = a[~nd]
            print(f"  study area: {a.size} px, no-data (>100) {nd.sum()} ({100*nd.mean():.2f}%), "
                  f"ever-wet (>0) {100*(v>0).mean():.1f}%, permanent-ish (>=75) {100*(v>=75).mean():.2f}%, max {v.max():.0f}")
        else:
            print(f"  study area: min {a.min():.0f}, median {np.median(a):.0f}, max {a.max():.0f} g/kg "
                  f"(= {a.min()/10:.0f}-{a.max()/10:.0f} %), zeros {int((a == 0).sum())}")
            if (a <= 0).any():
                note(f"{name} has zero or negative cells in the study area (likely no-data)")
            if a.max() > 1000:
                note(f"{name} has values above 1000 g/kg")


def osm_checks():
    print("\n== osm.json")
    p = os.path.join(RAW, "osm.json")
    d = json.load(open(p))
    el = d["elements"]
    print(f"{os.path.getsize(p)/1e6:.1f} MB, {len(el)} elements, OSM data timestamp {d.get('osm3s', {}).get('timestamp_osm_base')}")
    if d.get("remark"):
        note(f"osm.json remark: {d['remark']}")
    kinds = collections.Counter()
    names = collections.Counter()
    nogeom = 0
    for e in el:
        t = e.get("tags", {})
        if "waterway" in t:
            kinds["waterway=" + t["waterway"]] += 1
        if t.get("natural") == "water":
            kinds[f"natural=water ({e['type']}) water={t.get('water', '-')}"] += 1
        if t.get("landuse") == "reservoir":
            kinds["landuse=reservoir"] += 1
        if "highway" in t:
            kinds["highway" + (" bridge" if "bridge" in t else "") + (" tunnel" if "tunnel" in t else "")] += 1
        if e["type"] == "way" and "geometry" not in e:
            nogeom += 1
        if e["type"] == "relation" and not any("geometry" in m for m in e.get("members", [])):
            nogeom += 1
        n = t.get("name:en") or t.get("name")
        if n and ("waterway" in t or t.get("natural") == "water" or t.get("landuse") == "reservoir"):
            names[n] += 1
    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}")
    if nogeom:
        note(f"osm.json: {nogeom} ways/relations have no geometry")
    for want in ["Musi", "Hussain Sagar", "Osman Sagar", "Himayat Sagar", "Durgam Cheruvu", "Saroornagar", "Fox Sagar",
                 "Mir Alam", "Shamirpet", "Ramanthapur", "Balkapur", "Kukatpally", "Esi"]:
        hits = sorted({n for n in names if want.lower() in n.lower()})
        print(f"  name contains '{want}': {len(hits)} {hits[:6]}")
    return el


def places_checks():
    print("\n== places.json")
    p = os.path.join(RAW, "places.json")
    d = json.load(open(p))
    el = d["elements"]
    print(f"{os.path.getsize(p)/1e6:.1f} MB, {len(el)} elements")
    c = collections.Counter()
    for e in el:
        t = e.get("tags", {})
        c[t.get("place") or f"admin_level={t.get('admin_level')}"] += 1
    print("  " + ", ".join(f"{k}: {v}" for k, v in c.most_common()))
    names = {(e.get("tags", {}).get("name:en") or e.get("tags", {}).get("name") or "") for e in el}
    look = ["Tolichowki", "Saroornagar", "Hayathnagar", "Uppal", "Malkajgiri", "Musheerabad", "LB Nagar", "Nagole",
            "Bandlaguda", "Peerzadiguda", "Hastinapuram", "Lingojiguda", "Rasoolpura", "Al Jubail"]
    for w in look:
        hits = sorted(n for n in names if w.lower().replace(" ", "") in n.lower().replace(" ", ""))
        print(f"  '{w}': {hits[:4] if hits else 'NOT FOUND'}")


def rain_checks():
    print("\n== Open-Meteo rain files")
    out = {}
    for p in sorted(glob.glob(os.path.join(RAW, "rain_*.json"))):
        y = os.path.basename(p)[5:9]
        d = json.load(open(p))
        locs = d if isinstance(d, list) else [d]
        line = []
        for L in locs:
            h = L["hourly"]
            pr = np.array([np.nan if v is None else v for v in h["precipitation"]], dtype=float)
            line.append((L["latitude"], L["longitude"], len(pr), int(np.isnan(pr).sum()), np.nanmax(pr), np.nansum(pr)))
            out.setdefault(y, []).append((L["latitude"], L["longitude"], h["time"], pr))
            if (pr < 0).any():
                note(f"rain_{y}: negative values")
        print(f"rain_{y}.json: {len(locs)} points, {line[0][2]} hours, tz {locs[0].get('timezone')}, "
              f"missing {sum(l[3] for l in line)}, max hour {max(l[4] for l in line):.1f} mm, "
              f"year total {min(l[5] for l in line):.0f}-{max(l[5] for l in line):.0f} mm")
        if any(l[3] for l in line):
            note(f"rain_{y}: {sum(l[3] for l in line)} missing hours")
    return out


def oct2020(rain):
    print("\n== 13 Oct 2020: Open-Meteo vs gauges")
    for lat, lon, t, pr in rain["2020"]:
        t = np.array(t)
        # gauge day = 08:30 on 13 Oct to 08:30 on 14 Oct (as in the Telangana Weather Data, dated 14 Oct)
        m = (t >= "2020-10-13T09:00") & (t <= "2020-10-14T08:00")
        cal = np.array([s.startswith("2020-10-13") for s in t])
        pk = pr[m].argmax()
        print(f"  point {lat:.2f},{lon:.2f}: 08:30-08:30 total {pr[m].sum():.1f} mm, calendar 13 Oct {pr[cal].sum():.1f} mm, "
              f"peak hour {pr[m].max():.1f} mm at {t[m][pk]}")


if __name__ == "__main__":
    raster_checks()
    osm_checks()
    places_checks()
    r = rain_checks()
    oct2020(r)
    print(f"\n{len(problems)} problem(s) flagged")
    for p in problems:
        print(" -", p)
    sys.exit(0)
