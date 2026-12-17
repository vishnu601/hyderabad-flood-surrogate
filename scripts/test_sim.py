"""Step 3 checks (CLAUDE.md): still water stays still; no rain gives no flood; mass error < 1 %;
one 100 mm storm looks sensible on the map.

Run:  .venv/bin/python scripts/test_sim.py
Runs go to runs/tests/. Writes data/hyderabad/checks/sim_100mm.png.
"""
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sim_lib as L

OUT = os.path.join(L.ROOT, "runs", "tests")
s = L.static()
NY, NX = s.sizes["y"], s.sizes["x"]
lake = s.lake_mask.values == 1
dom = s.domain_mask.values == 1
results = {}


def timed(name, sc, **kw):
    d = os.path.join(OUT, name)
    L.prepare(d, sc, **kw)
    t0 = time.time()
    r = L.run(d)
    r["seconds"] = time.time() - t0
    print(f"[{name}] {r['seconds']:.1f} s, {int(r['steps'])} steps, mass error {r['mass_error_pct']:.4f} %, "
          f"max speed {r['max_speed_ms']:.3f} m/s")
    return d, r


# 1. still water: flat water surface at 650 m over the real (bumpy) bed, closed box, 6 h, no rain
bed = s.bed_m.values
h0 = np.maximum(650.0 - bed, 0).astype("float32")
d, r = timed("still_water", {"rain_mm": L.uniform_rain(np.zeros(1)), "t_out": 24, "drain": "off"}, closed=True, h0=h0)
dep, spd = L.outputs(d)
eta = bed + dep[-1] / 100.0
vol_err = abs(r["storage_end_m3"] - r["storage_start_m3"]) / r["storage_start_m3"] * 100
still = (spd.max() / 100 < 0.01) and (np.abs(eta - 650).max() < 0.02) and vol_err < 1e-6
print(f"  max speed {spd.max()/100:.4f} m/s, max surface change {np.abs(eta-650).max()*100:.2f} cm, volume change {vol_err:.2e} % "
      f"-> {'PASS' if still else 'FAIL'}")
results["still water stays still"] = still

# 2. no rain: real lakes at their initial level, open edges, 24 h
d, r = timed("no_rain", {"rain_mm": L.uniform_rain(np.zeros(1)), "t_out": 96})
dep, _ = L.outputs(d)
dmax = dep.max(0) / 100.0
near_lake = __import__("scipy.ndimage", fromlist=["x"]).binary_dilation(lake, iterations=2)
flood_cells = int(((dmax >= 0.15) & ~near_lake & dom).sum())
spill = int(((dmax >= 0.15) & ~lake & dom).sum())
dry_ok = flood_cells <= 0.001 * dom.sum()
print(f"  cells >= 0.15 m outside lakes: {spill} (beyond 2 cells of a lake: {flood_cells}) -> {'PASS' if dry_ok else 'FAIL'}")
results["no rain gives no flood"] = dry_ok

# 3. 100 mm in 3 h (alternating block, peak at 40 %), then 21 h of drainage
n = 12
cum = 100 * (np.arange(1, n + 1) / n) ** (1 / 3)   # IMD ratio shape inside the storm (assumptions.yaml)
inc = np.diff(np.r_[0, cum])
blocks = np.zeros(n); order = np.argsort(-inc)
pos = [4]; k = 1
while len(pos) < n:
    for p in (4 - k, 4 + k):
        if 0 <= p < n and len(pos) < n:
            pos.append(p)
    k += 1
for p, v in zip(pos, inc[order]):
    blocks[p] = v
d, r = timed("storm_100mm", {"rain_mm": L.uniform_rain(blocks), "t_out": 96})
dep, spd = L.outputs(d)
results["mass error < 1 % (100 mm storm)"] = r["mass_error_pct"] < 1
results["mass error < 1 % (no rain)"] = L.result(os.path.join(OUT, "no_rain"))["mass_error_pct"] < 1
hmax = np.fromfile(os.path.join(d, "hmax.f32"), dtype="float32").reshape(NY, NX)
wet = (hmax >= 0.15) & dom & ~lake
print(f"  rain 100 mm: excess {r['excess_m3']/r['rain_m3']*100:.0f} % of rain, drained {r['drain_m3']/r['rain_m3']*100:.0f} %, "
      f"left the grid {r['boundary_out_m3']/r['rain_m3']*100:.0f} %, peak flooded (>=0.15 m, outside lakes) "
      f"{wet.sum()*0.0225:.1f} km2, deepest {hmax[dom & ~lake].max():.2f} m")
print(f"  hyetograph mm/15min: {np.round(blocks, 1).tolist()}")

fig, axs = plt.subplots(1, 2, figsize=(14, 6.2))
z = s.dem_m.values
gy, gx = np.gradient(z, 150.0)
sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
hs = np.clip(np.sin(np.radians(45)) * np.cos(sl) + np.cos(np.radians(45)) * np.sin(sl) * np.cos(np.radians(315) - asp), 0, 1)
for ax, (a, title) in zip(axs, [(hmax, "Peak depth, 100 mm in 3 h (simulation)"), (dep[-1] / 100, "Depth 24 h after the start")]):
    ax.imshow(hs, cmap="Greys_r")
    a = np.where((a >= 0.05) & ~lake, a, np.nan)
    im = ax.imshow(a, cmap="Blues", vmin=0, vmax=1.5)
    ax.imshow(np.where(lake, 1, np.nan), cmap=matplotlib.colors.ListedColormap(["#9c9c9c"]))
    ax.contour(dom, [0.5], colors=["#191919"], linewidths=0.8, linestyles="--")
    ax.set_title(title, loc="left", fontweight="bold"); ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axs, shrink=0.8, label="water depth (m); grey = lakes (masked); shown from 0.05 m")
fig.savefig(os.path.join(L.ROOT, "data", "hyderabad", "checks", "sim_100mm.png"), bbox_inches="tight", dpi=120)

print()
for k, v in results.items():
    print(f"{'PASS' if v else 'FAIL'}  {k}")
print("ALL STEP 3 CHECKS PASS" if all(results.values()) else "SOME STEP 3 CHECKS FAILED")
