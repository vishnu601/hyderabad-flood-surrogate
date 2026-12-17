"""Step 2: build data/hyderabad/static_layers_150m.nc from the raw downloads.

Run:  .venv/bin/python scripts/build_static.py
Follows docs/FLOOD_GUIDE.md D1 (grid + resampling rules), D2 (DEM), D4 (nalas), D5 (lakes), D7 (land cover),
D8 (soils) and CLAUDE.md traps 2-4. Every assumed number comes from configs/assumptions.yaml.
"""
import heapq
import json
import os
import time

import numpy as np
import rasterio
import xarray as xr
import yaml
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.fill import fillnodata
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "hyderabad", "raw")
OUT = os.path.join(ROOT, "data", "hyderabad", "static_layers_150m.nc")
A = yaml.safe_load(open(os.path.join(ROOT, "configs", "assumptions.yaml")))
UTM = CRS.from_epsg(32644)
AOI = (78.20, 17.20, 78.70, 17.65)
CELL, PAD = 150.0, 16


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------- grid (guide D1) ----------
def make_grid():
    t = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)
    lons = np.r_[np.linspace(AOI[0], AOI[2], 50), np.full(50, AOI[2]), np.linspace(AOI[2], AOI[0], 50), np.full(50, AOI[0])]
    lats = np.r_[np.full(50, AOI[1]), np.linspace(AOI[1], AOI[3], 50), np.full(50, AOI[3]), np.linspace(AOI[3], AOI[1], 50)]
    xs, ys = t.transform(lons, lats)
    x0, y1 = np.floor(min(xs) / CELL) * CELL, np.ceil(max(ys) / CELL) * CELL
    nx, ny = int(np.ceil((max(xs) - x0) / CELL)), int(np.ceil((y1 - min(ys)) / CELL))
    px, py = (-nx) % PAD, (-ny) % PAD
    x0 -= (px // 2) * CELL
    y1 += (py // 2) * CELL
    nx, ny = nx + px, ny + py
    return x0, y1, nx, ny


X0, Y1, NX, NY = make_grid()
T150 = from_origin(X0, Y1, CELL, CELL)
T30 = from_origin(X0, Y1, 30, 30)
T10 = from_origin(X0, Y1, 10, 10)


def warp(src_path, dst_shape, dst_transform, resampling, src_crs=None, dtype="float32", src_nodata=None, dst_nodata=np.nan):
    with rasterio.open(src_path) as s:
        dst = np.full(dst_shape, dst_nodata, dtype=dtype)
        reproject(rasterio.band(s, 1), dst, src_crs=src_crs or s.crs, dst_transform=dst_transform, dst_crs=UTM,
                  resampling=resampling, src_nodata=src_nodata if src_nodata is not None else s.nodata, dst_nodata=dst_nodata)
    return dst


def blocks(a, f):
    """(NY*f, NX*f) -> (NY, NX, f*f)"""
    ny, nx = a.shape[0] // f, a.shape[1] // f
    return a[:ny * f, :nx * f].reshape(ny, f, nx, f).transpose(0, 2, 1, 3).reshape(ny, nx, f * f)


# ---------- OSM ----------
OSM = json.load(open(os.path.join(RAW, "osm.json")))["elements"]
TO_UTM = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)


def line_geoms(pred):
    for e in OSM:
        t = e.get("tags", {})
        if not pred(t):
            continue
        parts = [e["geometry"]] if "geometry" in e else [m["geometry"] for m in e.get("members", []) if "geometry" in m]
        for g in parts:
            if len(g) >= 2:
                x, y = TO_UTM.transform([p["lon"] for p in g], [p["lat"] for p in g])
                yield {"type": "LineString", "coordinates": list(zip(x, y))}, t


def poly_geoms(pred):
    for e in OSM:
        t = e.get("tags", {})
        if not pred(t):
            continue
        if e["type"] == "way" and "geometry" in e and len(e["geometry"]) >= 4:
            x, y = TO_UTM.transform([p["lon"] for p in e["geometry"]], [p["lat"] for p in e["geometry"]])
            yield {"type": "Polygon", "coordinates": [list(zip(x, y))]}
        for m in e.get("members", []):
            if m.get("role") == "outer" and "geometry" in m and len(m["geometry"]) >= 4:
                g = m["geometry"]
                if (g[0]["lon"], g[0]["lat"]) == (g[-1]["lon"], g[-1]["lat"]):
                    x, y = TO_UTM.transform([p["lon"] for p in g], [p["lat"] for p in g])
                    yield {"type": "Polygon", "coordinates": [list(zip(x, y))]}


def raster_lines(shape, transform, pred, value_fn=lambda t: 1, all_touched=True, dtype="float32"):
    shapes = [(g, value_fn(t)) for g, t in line_geoms(pred)]
    return rasterize(shapes, out_shape=shape, transform=transform, all_touched=all_touched, fill=0, dtype=dtype) if shapes else np.zeros(shape, dtype)


# ---------- priority-flood + D8 (guide C7.5) at 150 m ----------
D8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def priority_flood(z, eps=0.001):
    ny, nx = z.shape
    f = z.astype("float64").copy()
    seen = np.zeros(z.shape, bool)
    pq = []
    for j in range(ny):
        for i in range(nx):
            if j in (0, ny - 1) or i in (0, nx - 1):
                heapq.heappush(pq, (f[j, i], j, i)); seen[j, i] = True
    order = []
    while pq:
        e, j, i = heapq.heappop(pq)
        order.append((j, i))
        for dj, di in D8:
            jj, ii = j + dj, i + di
            if 0 <= jj < ny and 0 <= ii < nx and not seen[jj, ii]:
                seen[jj, ii] = True
                f[jj, ii] = max(f[jj, ii], e + eps)
                heapq.heappush(pq, (f[jj, ii], jj, ii))
    return f, order


def d8_dir(f):
    ny, nx = f.shape
    dj = np.full(f.shape, -9, np.int8); di = np.zeros(f.shape, np.int8)
    best = np.zeros(f.shape)
    for a, b in D8:
        dist = CELL * (np.sqrt(2) if a and b else 1)
        sh = np.full(f.shape, np.inf)
        sh[max(0, -a):ny - max(0, a), max(0, -b):nx - max(0, b)] = f[max(0, a):ny + min(0, a) or None, max(0, b):nx + min(0, b) or None]
        s = (f - sh) / dist
        m = s > best
        best[m] = s[m]; dj[m] = a; di[m] = b
    return dj, di  # dj == -9: outlet (edge or no lower neighbour)


def accumulate(order, dj, di):
    acc = np.ones(dj.shape)
    for j, i in reversed(order):  # highest first
        if dj[j, i] != -9:
            jj, ii = j + int(dj[j, i]), i + int(di[j, i])
            if 0 <= jj < acc.shape[0] and 0 <= ii < acc.shape[1]:
                acc[jj, ii] += acc[j, i]
    return acc


def hand(f, order, dj, di, stream):
    ref = np.full(f.shape, np.nan)
    for j, i in order:  # lowest first
        if stream[j, i] or dj[j, i] == -9:
            ref[j, i] = f[j, i]
        else:
            ref[j, i] = ref[j + int(dj[j, i]), i + int(di[j, i])]
    return np.clip(f - ref, 0, None)


def usda_texture(sand, clay):
    silt = 100 - sand - clay
    t = np.full(sand.shape, "", dtype=object)
    t[(silt + 1.5 * clay) < 15] = "sand"
    t[(t == "") & ((silt + 1.5 * clay) >= 15) & ((silt + 2 * clay) < 30)] = "loamy sand"
    sl = (t == "") & (((clay >= 7) & (clay < 20) & (sand > 52) & ((silt + 2 * clay) >= 30)) | ((clay < 7) & (silt < 50) & ((silt + 2 * clay) >= 30)))
    t[sl] = "sandy loam"
    t[(t == "") & (clay >= 7) & (clay < 27) & (silt >= 28) & (silt < 50) & (sand <= 52)] = "loam"
    t[(t == "") & (((silt >= 50) & (clay >= 12) & (clay < 27)) | ((silt >= 50) & (silt < 80) & (clay < 12)))] = "silt loam"
    t[(t == "") & (silt >= 80) & (clay < 12)] = "silt"
    t[(t == "") & (clay >= 20) & (clay < 35) & (silt < 28) & (sand > 45)] = "sandy clay loam"
    t[(t == "") & (clay >= 27) & (clay < 40) & (sand > 20) & (sand <= 45)] = "clay loam"
    t[(t == "") & (clay >= 27) & (clay < 40) & (sand <= 20)] = "silty clay loam"
    t[(t == "") & (clay >= 35) & (sand > 45)] = "sandy clay"
    t[(t == "") & (clay >= 40) & (silt >= 40)] = "silty clay"
    t[(t == "") & (clay >= 40)] = "clay"
    t[t == ""] = "loam"
    return t


def enforce_descent(z, lake_mask, tol=0.5):
    """Walk every OSM waterway downhill (oriented by its end elevations) over the 150 m cells it crosses, and lower any
    cell that stands more than `tol` above the lowest channel cell upstream of it. Removes road crossings and
    embankments that survived bridge removal (CLAUDE.md trap 2). Lake cells reset the walk, so tank bunds are kept."""
    z = z.copy()
    cuts = []
    for g, t in line_geoms(lambda t: t.get("waterway") in ("river", "canal", "drain", "stream")):
        xy = np.array(g["coordinates"])
        seg = np.hypot(*np.diff(xy, axis=0).T)
        dist = np.r_[0, np.cumsum(seg)]
        s = np.arange(0, dist[-1] + 1, 30.0)
        px, py = np.interp(s, dist, xy[:, 0]), np.interp(s, dist, xy[:, 1])
        ci = ((px - X0) // CELL).astype(int); ri = ((Y1 - py) // CELL).astype(int)
        ok = (ci >= 0) & (ci < NX) & (ri >= 0) & (ri < NY)
        cells = [c for k, c in enumerate(zip(ri[ok], ci[ok])) if k == 0 or c != tuple(zip(ri[ok], ci[ok]))[k - 1]]
        if len(cells) < 3:
            continue
        if z[cells[0]] < z[cells[-1]]:
            cells = cells[::-1]
        ref = np.inf
        for c in cells:
            if lake_mask[c]:
                ref = np.inf
                continue
            if z[c] > ref + tol:
                cuts.append(z[c] - ref)
                z[c] = ref
            ref = min(ref, z[c])
    cuts = np.array(cuts)
    log(f"descent enforcement: {len(cuts)} channel cells lowered, {(cuts > 5).sum()} by more than 5 m (largest {cuts.max() if len(cuts) else 0:.1f} m)")
    return z


HSG_OF = {"sand": 1, "loamy sand": 1, "sandy loam": 2, "loam": 2, "silt loam": 2, "silt": 2, "sandy clay loam": 3,
          "clay loam": 4, "silty clay loam": 4, "sandy clay": 4, "silty clay": 4, "clay": 4}


def scs_q(p, cn, lam=0.2):
    s = 25400.0 / np.maximum(cn, 1e-3) - 254.0
    ia = lam * s
    return np.where(p > ia, (p - ia) ** 2 / np.maximum(p - ia + s, 1e-9), 0.0)


def cn_from_q(p, q):
    """Invert Q = (P-0.2S)^2/(P+0.8S) for S (the root with P > 0.2S)."""
    b = 0.4 * p + 0.8 * q
    disc = np.maximum(b * b - 0.16 * (p * p - q * p), 0)
    s = (b - np.sqrt(disc)) / 0.08
    return 25400.0 / (254.0 + np.maximum(s, 0))


def main():
    log(f"grid {NX} x {NY} cells, origin x={X0:.0f} y={Y1:.0f} (EPSG:32644), {NX*CELL/1000:.1f} x {NY*CELL/1000:.1f} km")
    s30, s10 = (NY * 5, NX * 5), (NY * 15, NX * 15)

    # ---- DEM at 30 m, bridges removed (trap 2, guide D2.2 step 5)
    dem30 = warp(os.path.join(RAW, "dem.tif"), s30, T30, Resampling.bilinear)
    bridge = raster_lines(s30, T30, lambda t: "highway" in t and "bridge" in t and t["bridge"] != "no", dtype="uint8")
    bridge = ndimage.binary_dilation(bridge > 0, iterations=int(A["terrain"]["bridge_buffer_m"]["value"] // 30))
    log(f"bridges: {bridge.sum()} 30 m cells masked and interpolated from the ground around them")
    dem30_nb = dem30.copy(); dem30_nb[bridge] = np.nan
    dem30_nb = fillnodata(dem30_nb, mask=(~np.isnan(dem30_nb)).astype("uint8"), max_search_distance=20)

    # ---- land cover at 10 m -> class fractions at 150 m and 30 m
    lc10 = warp(os.path.join(RAW, "landcover.tif"), s10, T10, Resampling.nearest, dtype="uint8", dst_nodata=0)
    classes = {10: "tree", 20: "shrub", 30: "grass", 40: "crop", 50: "built_up", 60: "bare", 80: "water", 90: "wetland"}
    b = blocks(lc10, 15)
    frac = {name: (b == code).mean(-1).astype("float32") for code, name in classes.items()}
    built30 = blocks(lc10, 3)
    built30 = (built30 == 50).mean(-1)
    del lc10, b
    log("land cover fractions: " + ", ".join(f"{k} {v.mean()*100:.1f}%" for k, v in frac.items()))

    # ---- ground elevation at 150 m: mean, or p20 in built-up cells (trap 2)
    blk = blocks(dem30_nb, 5)
    p = A["terrain"]["built_up_percentile"]["value"]
    ground = np.where(frac["built_up"] > 0.5, np.percentile(blk, p, axis=-1), blk.mean(-1)).astype("float32")

    # ---- nalas: burn at 30 m, aggregate with min (trap 3, guide D2.2 step 7)
    bd = A["burn_depth_m"]
    kinds = {k: bd[k]["value"] for k in ("river", "canal", "drain", "stream")}
    burn30 = raster_lines(s30, T30, lambda t: t.get("waterway") in kinds, lambda t: kinds[t["waterway"]])
    nala_kind30 = raster_lines(s30, T30, lambda t: t.get("waterway") in kinds,
                               lambda t: {"river": 4, "canal": 3, "drain": 2, "stream": 1}[t["waterway"]], dtype="uint8")
    burned30 = dem30_nb - burn30
    nala_mask = (blocks(burn30, 5).max(-1) > 0)
    burned_min = blocks(burned30, 5).min(-1).astype("float32")
    nala_class = blocks(nala_kind30, 5).max(-1).astype("int8")

    # ---- lakes: OSM polygons + JRC >= 50 % occurrence, at 30 m (guide D5)
    lake_pred = lambda t: (t.get("natural") == "water" and t.get("water") not in ("river", "canal", "wastewater", "stream")) or t.get("landuse") == "reservoir"
    lake30 = rasterize([(g, 1) for g in poly_geoms(lake_pred)], out_shape=s30, transform=T30, fill=0, dtype="uint8")
    jrc30 = warp(os.path.join(RAW, "water.tif"), s30, T30, Resampling.average, src_nodata=255)
    jrc30[jrc30 > 100] = np.nan
    lake30 = (lake30 > 0) | (np.nan_to_num(jrc30) >= 50)
    lake_frac = blocks(lake30.astype("float32"), 5).mean(-1)
    lake_mask = lake_frac >= A["lakes"]["lake_mask_threshold"]["value"]
    log(f"lakes: {lake_mask.sum()} cells ({lake_mask.mean()*100:.2f}%), nala cells: {nala_mask.sum()}")

    # ---- simulator bed: ground, burned min in nala cells, lake beds lowered (guide D2.2 steps 7-8)
    dem_m = ground
    dem_burned_m = np.where(nala_mask, np.minimum(burned_min, ground), ground).astype("float32")
    dem_burned_m = enforce_descent(dem_burned_m, lake_mask)
    lake_depth = A["lakes"]["bed_depth_m"]["value"]
    bed_m = np.where(lake_mask, dem_burned_m - lake_depth, dem_burned_m).astype("float32")

    # ---- soils -> HSG (guide D8.2)
    igh = CRS.from_proj4("+proj=igh +datum=WGS84 +units=m +no_defs")
    sand = warp(os.path.join(RAW, "soil_sand_0-5cm.tif"), (NY, NX), T150, Resampling.nearest, src_crs=igh, src_nodata=0)
    clay = warp(os.path.join(RAW, "soil_clay_0-5cm.tif"), (NY, NX), T150, Resampling.nearest, src_crs=igh, src_nodata=0)
    soil_missing = np.isnan(sand) | np.isnan(clay)
    tex = usda_texture(np.nan_to_num(sand) / 10, np.nan_to_num(clay) / 10)
    hsg = np.vectorize(HSG_OF.get)(tex).astype("int8")
    hsg[soil_missing] = "ABCD".index(A["soil"]["missing_soil_hsg"]["value"]) + 1
    log(f"soil missing in {soil_missing.mean()*100:.1f}% of grid -> HSG {A['soil']['missing_soil_hsg']['value']} (assumed). "
        "HSG shares: " + ", ".join(f"{'ABCD'[k-1]} {100*(hsg==k).mean():.1f}%" for k in range(1, 5)))
    texs, cnt = np.unique(tex[~soil_missing], return_counts=True)
    log("textures: " + ", ".join(f"{a} {c}" for a, c in zip(texs, cnt)))

    # ---- curve number (B5.2), runoff-weighted at 50 mm (guide D1); manning n and imperviousness (D7)
    cnA = A["curve_number"]
    P = 50.0
    qsum = np.zeros((NY, NX)); fsum = np.zeros((NY, NX))
    n_sum = np.zeros((NY, NX)); imp = np.zeros((NY, NX))
    nn, ii = A["manning_n"], A["impervious_frac"]
    for name, f in frac.items():
        if name in ("water",):
            cn = np.full((NY, NX), 100.0)
        elif name == "wetland":
            cn = np.full((NY, NX), float(cnA["wetland"]["value"]))
        else:
            row = cnA[name]
            cn = np.choose(hsg - 1, [row["A"], row["B"], row["C"], row["D"]]).astype(float)
            if name == "bare":
                cn = np.full((NY, NX), float(row["D"]))  # rock -> D
        qsum += f * scs_q(P, cn); fsum += f
        n_sum += f * nn[name]
        imp += f * ii.get(name, ii["others"])
    fsum = np.maximum(fsum, 1e-6)
    curve_number = cn_from_q(P, qsum / fsum).astype("float32")
    manning_n = np.where(nala_mask & ~lake_mask, nn["nala_cells"]["value"] * 0.5 + (n_sum / fsum) * 0.5, n_sum / fsum).astype("float32")
    imperv = (imp / fsum).astype("float32")

    # ---- drains (C7.9): capacity x built-up fraction
    drain_cap = (A["drains"]["capacity_mmph_mid"]["value"] * frac["built_up"]).astype("float32")

    # ---- terrain analysis at 150 m (guide C7.5): fill only for routing (trap 4)
    log("priority-flood fill, D8, accumulation, HAND ...")
    filled, order = priority_flood(dem_burned_m)
    dj, di = d8_dir(filled)
    acc = accumulate(order, dj, di)
    stream = (acc >= 100) | (nala_class >= 3)
    hand_m = hand(filled, order, dj, di, stream).astype("float32")
    gy, gx = np.gradient(dem30_nb, 30.0)
    slope30 = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope_deg = blocks(slope30, 5).mean(-1).astype("float32")
    twi = np.log(acc * CELL / np.maximum(np.tan(np.radians(np.maximum(slope_deg, 0.1))), 1e-4)).astype("float32")
    dist_drain = (ndimage.distance_transform_edt(~nala_mask) * CELL).astype("float32")
    rel = {s: (dem_m - ndimage.gaussian_filter(dem_m, s, mode="nearest")).astype("float32") for s in (3, 15, 40)}

    # ---- domain mask: inside the study-area box
    cols, rows = np.meshgrid(np.arange(NX), np.arange(NY))
    xc, yc = X0 + (cols + 0.5) * CELL, Y1 - (rows + 0.5) * CELL
    lon, lat = Transformer.from_crs(UTM, "EPSG:4326", always_xy=True).transform(xc, yc)
    domain = ((lon >= AOI[0]) & (lon <= AOI[2]) & (lat >= AOI[1]) & (lat <= AOI[3])).astype("int8")

    x = X0 + (np.arange(NX) + 0.5) * CELL
    y = Y1 - (np.arange(NY) + 0.5) * CELL
    V = lambda a, u, d: (("y", "x"), a, {"units": u, "long_name": d})
    ds = xr.Dataset({
        "domain_mask": V(domain, "1", "1 inside lon 78.20-78.70, lat 17.20-17.65"),
        "lon": V(lon.astype("float32"), "degrees_east", "cell centre"), "lat": V(lat.astype("float32"), "degrees_north", "cell centre"),
        "dem_m": V(dem_m, "m", "ground, bridges removed, mean (p20 in built-up cells), EGM2008"),
        "dem_burned_m": V(dem_burned_m, "m", "dem_m with OSM waterways burned in, min-aggregated in nala cells"),
        "bed_m": V(bed_m, "m", "simulator bed: dem_burned_m with lake beds lowered"),
        "dem_filled_m": V(filled.astype("float32"), "m", "priority-flood filled dem_burned_m, routing only"),
        "slope_deg": V(slope_deg, "degree", "mean 30 m slope"),
        "hand_m": V(hand_m, "m", "height above nearest drainage (acc>=100 cells or river/canal)"),
        "flow_acc_cells": V(acc.astype("float32"), "150 m cells", "D8 flow accumulation"),
        "twi": V(twi, "1", "ln(a/tan b)"),
        "relief_s3": V(rel[3], "m", ""), "relief_s15": V(rel[15], "m", ""), "relief_s40": V(rel[40], "m", ""),
        "nala_mask": V(nala_mask.astype("int8"), "1", "any OSM waterway"),
        "nala_class": V(nala_class, "1", "0 none, 1 stream, 2 drain, 3 canal, 4 river"),
        "dist_to_drain_m": V(dist_drain, "m", ""),
        "lake_mask": V(lake_mask.astype("int8"), "1", "lake_frac >= 0.5"),
        "lake_frac": V(lake_frac.astype("float32"), "1", ""),
        "manning_n": V(manning_n, "s m-1/3", ""),
        "curve_number": V(curve_number, "1", "AMC II, runoff-weighted at 50 mm"),
        "imperv_frac": V(imperv, "1", ""),
        "built_frac": V(frac["built_up"], "1", "ESA built-up fraction"),
        "drain_capacity_mmph": V(drain_cap, "mm/h", "mid scenario, assumed"),
        "hsg_code": V(hsg, "1", "1 A .. 4 D"),
        "soil_missing": V(soil_missing.astype("int8"), "1", "SoilGrids no-data, HSG assumed"),
    }, coords={"x": ("x", x, {"units": "m"}), "y": ("y", y, {"units": "m"})},
        attrs={"crs": "EPSG:32644", "cell_size_m": CELL, "vertical_datum": "EGM2008",
               "transform": list(T150)[:6], "created": time.strftime("%Y-%m-%d %H:%M"),
               "sources": "Copernicus GLO-30, ESA WorldCover 2021, JRC GSW 2021, SoilGrids, OpenStreetMap",
               "assumptions": "configs/assumptions.yaml"})
    enc = {k: {"zlib": True, "complevel": 4} for k in ds.data_vars}
    ds.to_netcdf(OUT, encoding=enc)
    log(f"wrote {OUT} ({os.path.getsize(OUT)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
