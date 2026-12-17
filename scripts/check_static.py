"""Step 2 checks (CLAUDE.md): no NaN inside; hillshade, lakes and nalas plotted; Musi bed falls west to east.

Run:  .venv/bin/python scripts/check_static.py
Writes data/hyderabad/checks/static_layers.png and static_musi_profile.png.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ds = xr.open_dataset(os.path.join(ROOT, "data", "hyderabad", "static_layers_150m.nc"))
OUT = os.path.join(ROOT, "data", "hyderabad", "checks")
dom = ds.domain_mask.values == 1
ok = True
print(f"grid {ds.sizes['x']} x {ds.sizes['y']}, domain cells {dom.sum()}")
for v in ds.data_vars:
    a = ds[v].values.astype(float)
    nan_in = int(np.isnan(a[dom]).sum())
    if nan_in:
        ok = False
    print(f"  {v:20s} NaN inside {nan_in:5d}  min {np.nanmin(a[dom]):9.3f}  median {np.nanmedian(a[dom]):9.3f}  max {np.nanmax(a[dom]):9.3f}")
cn, n = ds.curve_number.values[dom], ds.manning_n.values[dom]
print(f"guide D18: CN in 30-100: {cn.min():.1f}-{cn.max():.1f} {'OK' if 30 <= cn.min() and cn.max() <= 100 else 'FAIL'}; "
      f"n in 0.012-0.2: {n.min():.3f}-{n.max():.3f} {'OK' if 0.012 <= n.min() and n.max() <= 0.2 else 'FAIL'}")

# ---- Musi profile: bed elevation of cells under the OSM Musi line, west to east
el = json.load(open(os.path.join(ROOT, "data", "hyderabad", "raw", "osm.json")))["elements"]
pts = []
for e in el:
    t = e.get("tags", {})
    if t.get("waterway") == "river" and (t.get("name:en") or t.get("name", "")).lower().startswith("musi"):
        g = [(p["lon"], p["lat"]) for p in e.get("geometry", [])]
        # OSM also names the Esi (through Himayat Sagar, south of 17.34 N) "Musi"; keep only the main stem
        if g and min(q[1] for q in g) > 17.34:
            pts += g
pts = np.array(pts)
x, y = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True).transform(pts[:, 0], pts[:, 1])
tr = ds.attrs["transform"]
ci = ((np.array(x) - tr[2]) / tr[0]).astype(int); ri = ((np.array(y) - tr[5]) / tr[4]).astype(int)
inside = (ci >= 0) & (ci < ds.sizes["x"]) & (ri >= 0) & (ri < ds.sizes["y"])
cells = sorted(set(zip(ci[inside], ri[inside])))
xs = np.array([c for c, r in cells]); zb = np.array([ds.dem_burned_m.values[r, c] for c, r in cells])
zg = np.array([ds.dem_m.values[r, c] for c, r in cells])
order = np.argsort(xs); xs, zb, zg = xs[order], zb[order], zg[order]
# per-column minimum = the channel; check it falls (allow 1 m noise)
uc = np.unique(xs); prof = np.array([zb[xs == c].min() for c in uc])
rises = np.maximum.accumulate(prof[::-1])[::-1]  # not used for pass/fail, just plotted
bins = np.array_split(np.arange(len(uc)), 8)
means = [prof[b].mean() for b in bins]
falls = all(a >= b - 1.0 for a, b in zip(means, means[1:]))
lon_c = Transformer.from_crs("EPSG:32644", "EPSG:4326", always_xy=True).transform(tr[2] + (uc + .5) * tr[0], np.full(len(uc), tr[5]))[0]
print("Musi bed (min burned elevation per grid column), 8 bins west->east: " + " ".join(f"{m:.0f}" for m in means)
      + f" -> {'FALLS west to east' if falls else 'DOES NOT fall steadily'}")
up = np.diff(prof); print(f"  column-to-column rises > 2 m: {(up > 2).sum()} of {len(up)} (largest {up.max():.1f} m)")
ok &= falls

fig, ax = plt.subplots(figsize=(9, 3.6))
ax.plot(lon_c, prof, color="#257de0", lw=2, label="bed used by the simulator (burned, min)")
ax.plot(lon_c, [zg[xs == c].min() for c in uc], color="#f47230", lw=1, label="ground (dem_m)")
ax.set_xlabel("longitude (°E)"); ax.set_ylabel("elevation (m)"); ax.grid(color="#e7e7e7", lw=0.5)
ax.set_title("Musi river profile across the model grid", loc="left", fontweight="bold")
ax.legend(frameon=False); fig.savefig(os.path.join(OUT, "static_musi_profile.png"), bbox_inches="tight", dpi=150)

# ---- map panels
z = ds.dem_m.values
gy, gx = np.gradient(z, 150.0)
sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
hs = np.clip(np.sin(np.radians(45)) * np.cos(sl) + np.cos(np.radians(45)) * np.sin(sl) * np.cos(np.radians(315) - asp), 0, 1)
fig, axs = plt.subplots(2, 3, figsize=(16, 10.5))
panels = [("dem_m", "Oranges", "Ground elevation (m) + hillshade"), ("hand_m", "Blues_r", "HAND (m), clipped 0-30"),
          ("curve_number", "Oranges", "Curve Number (AMC II)"), ("manning_n", "Greens", "Manning n"),
          ("drain_capacity_mmph", "Purples", "Drain capacity (mm/h), assumed"), (None, None, "Lakes (blue) and nalas (orange) on hillshade")]
for ax, (v, cm, title) in zip(axs.flat, panels):
    ax.imshow(hs, cmap="Greys_r", alpha=1.0)
    if v:
        a = ds[v].values.astype(float)
        if v == "hand_m":
            a = np.clip(a, 0, 30)
        im = ax.imshow(a, cmap=cm, alpha=0.75)
        fig.colorbar(im, ax=ax, shrink=0.75)
    else:
        lk = np.where(ds.lake_mask.values == 1, 1.0, np.nan)
        nl = np.where((ds.nala_mask.values == 1) & (ds.lake_mask.values == 0), 1.0, np.nan)
        ax.imshow(lk, cmap=matplotlib.colors.ListedColormap(["#257de0"]))
        ax.imshow(nl, cmap=matplotlib.colors.ListedColormap(["#f47230"]))
    ax.contour(dom, [0.5], colors=["#191919"], linewidths=0.8, linestyles="--")
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("static_layers_150m.nc — model grid (dashed = study area)", x=0.01, ha="left", fontweight="bold")
fig.savefig(os.path.join(OUT, "static_layers.png"), bbox_inches="tight", dpi=120)
print("ALL STEP 2 CHECKS PASS" if ok else "STEP 2 CHECKS FAILED")
