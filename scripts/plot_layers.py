"""One check picture per map layer, saved to data/hyderabad/checks/.

Run:  .venv/bin/python scripts/plot_layers.py
Plots the raw downloads in lon/lat over the download window (78.10-78.80, 17.10-17.75).
The dashed box is the study area (78.20-78.70, 17.20-17.65). Nothing is filled in or smoothed:
no-data shows as grey.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "hyderabad", "raw")
OUT = os.path.join(ROOT, "data", "hyderabad", "checks")
DL = (78.10, 17.10, 78.80, 17.75)
AOI = (78.20, 17.20, 78.70, 17.65)
EXT = (DL[0], DL[2], DL[1], DL[3])
INK, INK2, NODATA = "#191919", "#666666", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "figure.dpi": 150})
LAKES_SHOWN = ["Hussain Sagar", "Osman Sagar", "Himayat Sagar", "Shamirpet Lake", "Durgam Cheruvu", "Fox Sagar",
               "Mir Alam Tank"]


def frame(ax, title, sub):
    ax.add_patch(Rectangle((AOI[0], AOI[1]), AOI[2] - AOI[0], AOI[3] - AOI[1], fill=False, ec=INK, lw=1, ls="--"))
    ax.set_xlim(DL[0], DL[2]); ax.set_ylim(DL[1], DL[3]); ax.set_aspect(1 / np.cos(np.radians(17.4)))
    ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°N)")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=16)
    ax.text(0, 1.005, sub, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


def read(name, box=DL, max_px=2400, resampling=Resampling.nearest):
    with rasterio.open(os.path.join(RAW, name)) as s:
        w = from_bounds(*box, transform=s.transform).round_offsets().round_lengths()
        f = max(1, int(np.ceil(max(w.width, w.height) / max_px)))
        return s.read(1, window=w, out_shape=(int(w.height // f), int(w.width // f)), resampling=resampling)


def osm():
    return json.load(open(os.path.join(RAW, "osm.json")))["elements"]


def ways_of(e):
    if e["type"] == "way" and "geometry" in e:
        yield e["geometry"], "outer"
    for m in e.get("members", []):
        if "geometry" in m:
            yield m["geometry"], m.get("role", "")


def water_polys(el):
    for e in el:
        t = e.get("tags", {})
        if t.get("natural") == "water" or t.get("landuse") == "reservoir":
            for g, role in ways_of(e):
                if role != "inner" and len(g) > 2:
                    yield t, np.array([[p["lon"], p["lat"]] for p in g])


def label_lakes(ax, el):
    done = set()
    for t, xy in water_polys(el):
        n = t.get("name:en") or t.get("name")
        if n in LAKES_SHOWN and n not in done and np.ptp(xy[:, 0]) > 0.005:
            done.add(n)
            off = (-70, 8) if n == "Durgam Cheruvu" else (6, 6)
            ax.annotate(n, xy.mean(0), xytext=off, textcoords="offset points", fontsize=7.5, color=INK,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def elevation(el):
    z = read("dem.tif", resampling=Resampling.bilinear)
    dy = 0.000278 * 111000 * (3600 / z.shape[0]) * (DL[3] - DL[1])
    dx = dy * np.cos(np.radians(17.4))
    gy, gx = np.gradient(z, dy, dx)
    slope = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - asp), 0, 1)
    fig, ax = plt.subplots(figsize=(8, 7.6))
    lo, hi = np.percentile(z, [1, 99])
    im = ax.imshow(z, extent=EXT, cmap="Oranges", vmin=lo, vmax=hi, origin="upper")
    ax.imshow(hs, extent=EXT, cmap="Greys_r", alpha=0.45, origin="upper")
    for t, xy in water_polys(el):
        if np.ptp(xy[:, 0]) > 0.01:
            ax.plot(xy[:, 0], xy[:, 1], color="#1757ac", lw=0.6)
    label_lakes(ax, el)
    cb = fig.colorbar(im, ax=ax, shrink=0.7, label="height (m, EGM2008)")
    frame(ax, "Elevation — Copernicus GLO-30 (surface model)",
          f"dem.tif, shaded relief, colour clipped to 1st–99th percentile ({lo:.0f}–{hi:.0f} m). Blue outlines: OSM lakes > 1 km.")
    fig.savefig(os.path.join(OUT, "elevation.png"), bbox_inches="tight"); plt.close(fig)


def landcover():
    a = read("landcover.tif", max_px=2800)
    cls = [(10, "Tree cover", "#006400"), (20, "Shrubland", "#ffbb22"), (30, "Grassland", "#ffff4c"),
           (40, "Cropland", "#f096ff"), (50, "Built-up", "#fa0000"), (60, "Bare / sparse", "#b4b4b4"),
           (80, "Permanent water", "#0064c8"), (90, "Herbaceous wetland", "#0096a0")]
    present = [c for c in cls if (a == c[0]).any()]
    lut = np.full(256, len(present), dtype=int)
    for i, c in enumerate(present):
        lut[c[0]] = i
    idx = lut[a]
    cmap = ListedColormap([c[2] for c in present] + [NODATA])
    fig, ax = plt.subplots(figsize=(8, 7.6))
    ax.imshow(idx, extent=EXT, cmap=cmap, norm=BoundaryNorm(np.arange(len(present) + 2) - 0.5, len(present) + 1),
              interpolation="nearest", origin="upper")
    share = {c[0]: 100 * (a == c[0]).mean() for c in present}
    ax.legend(handles=[Patch(color=c[2], label=f"{c[1]} ({share[c[0]]:.1f}%)") for c in present],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="ESA class (share of window)")
    frame(ax, "Land cover — ESA WorldCover 2021, 10 m",
          "landcover.tif, official ESA class colours, shown at ~25 m (nearest pixel). Grey = no data.")
    fig.savefig(os.path.join(OUT, "landcover.png"), bbox_inches="tight"); plt.close(fig)


def water(el):
    a = read("water.tif", max_px=2800).astype(float)
    a[a > 100] = np.nan
    a[a == 0] = np.nan  # never seen wet: leave white
    fig, ax = plt.subplots(figsize=(8, 7.6))
    im = ax.imshow(a, extent=EXT, cmap="Blues", vmin=0, vmax=100, interpolation="nearest", origin="upper")
    label_lakes(ax, el)
    fig.colorbar(im, ax=ax, shrink=0.7, label="% of observations with water, 1984–2021")
    frame(ax, "Surface water — JRC Global Surface Water occurrence",
          "water.tif at native 30 m. White = never seen wet. Values >100 (no data) would be grey; none found here.")
    fig.savefig(os.path.join(OUT, "water.png"), bbox_inches="tight"); plt.close(fig)


def soil():
    igh = CRS.from_proj4("+proj=igh +datum=WGS84 +units=m +no_defs")
    fig, axs = plt.subplots(2, 2, figsize=(11, 10))
    for ax, (v, d) in zip(axs.flat, [(v, d) for v in ("clay", "sand") for d in ("0-5cm", "15-30cm")]):
        with rasterio.open(os.path.join(RAW, f"soil_{v}_{d}.tif")) as s:
            a = s.read(1).astype(float)
            rows, cols = np.mgrid[0:s.height, 0:s.width]
            xs, ys = rasterio.transform.xy(s.transform, rows.ravel(), cols.ravel())
        lon, lat = Transformer.from_crs(igh, "EPSG:4326", always_xy=True).transform(xs, ys)
        lon = np.array(lon).reshape(a.shape); lat = np.array(lat).reshape(a.shape)
        nod = a <= 0
        pct = np.where(nod, np.nan, a / 10)
        ax.pcolormesh(lon, lat, np.where(nod, 1, np.nan), cmap=ListedColormap([NODATA]), shading="nearest")
        im = ax.pcolormesh(lon, lat, pct, cmap="YlOrBr" if v == "clay" else "Oranges", shading="nearest",
                           vmin=np.nanpercentile(pct, 1), vmax=np.nanpercentile(pct, 99))
        fig.colorbar(im, ax=ax, shrink=0.8, label=f"{v} (%)")
        frame(ax, f"{v.title()} {d}", f"grey = 0 / no data ({100*nod.mean():.0f}% of file)")
    fig.suptitle("Soil — SoilGrids 250 m, mean prediction (g/kg ÷ 10 = %)", x=0.02, ha="left", fontweight="bold")
    fig.savefig(os.path.join(OUT, "soil.png"), bbox_inches="tight"); plt.close(fig)


def nalas_lakes(el):
    style = {"river": ("#257de0", 1.6, "-"), "drain": ("#f47230", 0.9, "-"),
             "stream": ("#00b894", 0.7, "-"), "canal": ("#f2a600", 0.9, (0, (4, 1.5)))}
    fig, ax = plt.subplots(figsize=(9, 8.5))
    for t, xy in water_polys(el):
        ax.fill(xy[:, 0], xy[:, 1], fc="#9dc8f7", ec="#2370cd", lw=0.3)
    count = {k: 0 for k in style}
    km = {k: 0.0 for k in style}
    for e in el:
        k = e.get("tags", {}).get("waterway")
        if k in style:
            c, lw, ls = style[k]
            for g, _ in ways_of(e):
                xy = np.array([[p["lon"], p["lat"]] for p in g])
                ax.plot(xy[:, 0], xy[:, 1], color=c, lw=lw, ls=ls, solid_capstyle="round")
                d = np.diff(xy, axis=0) * [111.0 * np.cos(np.radians(17.4)), 111.0]
                km[k] += np.hypot(*d.T).sum()
            count[k] += 1
    label_lakes(ax, el)
    n_lake = sum(1 for _ in water_polys(el))
    h = [Line2D([], [], color=style[k][0], lw=style[k][1] + 0.6, ls=style[k][2],
                label=f"waterway={k}: {count[k]} ways, {km[k]:.0f} km") for k in style]
    h.append(Patch(fc="#9dc8f7", ec="#2370cd", label=f"lakes / ponds / reservoirs: {n_lake} polygons"))
    ax.legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, title="OpenStreetMap")
    frame(ax, "Nalas and lakes — OpenStreetMap", "osm.json. Nalas are mostly tagged waterway=drain or stream. Only what volunteers mapped.")
    fig.savefig(os.path.join(OUT, "nalas_lakes.png"), bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    el = osm()
    elevation(el); print("elevation.png")
    landcover(); print("landcover.png")
    water(el); print("water.png")
    soil(); print("soil.png")
    nalas_lakes(el); print("nalas_lakes.png")
