"""Step 4 check: peak flooded area per storm and peak-depth maps of a few storms (simulation)."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_lib as L
s = L.static(); dom = s.domain_mask.values == 1; lake = s.lake_mask.values == 1; m = dom & ~lake
df = pd.read_csv(os.path.join(L.ROOT, "data", "hyderabad", "scenarios.csv"))
rows = []
for sid in df.id:
    d = os.path.join(L.ROOT, "runs", "storms", sid)
    dep, _ = L.outputs(d); r = L.result(d)
    area = ((dep[:, m] >= 15).sum(1) * 0.0225)
    rows.append(dict(id=sid, peak_flooded_km2=round(float(area.max()), 1), peak_step=int(area.argmax()),
                     max_depth_m=round(float(dep[:, m].max()) / 100, 2), mass_error_pct=r["mass_error_pct"],
                     left_grid_pct=round(100 * r["boundary_out_m3"] / max(r["rain_m3"], 1), 1),
                     runoff_pct=round(100 * r["excess_m3"] / max(r["rain_m3"], 1), 1)))
out = df.drop(columns=[c for c in rows[0] if c != "id" and c in df.columns]).merge(pd.DataFrame(rows), on="id")
out.to_csv(os.path.join(L.ROOT, "data", "hyderabad", "scenarios.csv"), index=False)
print(out[["id", "split", "rain_mean_mm", "peak_flooded_km2", "max_depth_m", "runoff_pct", "left_grid_pct", "mass_error_pct"]].to_string())
z = s.dem_m.values; gy, gx = np.gradient(z, 150.0)
sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
hs = np.clip(np.sin(np.radians(45)) * np.cos(sl) + np.cos(np.radians(45)) * np.sin(sl) * np.cos(np.radians(315) - asp), 0, 1)
pick = ["real_20201014", "real_20201018", "design_T25_3h", "cell_2", "real_20230721", "design_T2_1h"]
fig, axs = plt.subplots(2, 3, figsize=(16, 10.5))
for ax, sid in zip(axs.flat, pick):
    dep, _ = L.outputs(os.path.join(L.ROOT, "runs", "storms", sid))
    mx = dep.max(0) / 100.0
    ax.imshow(hs, cmap="Greys_r")
    im = ax.imshow(np.where((mx >= 0.05) & ~lake, mx, np.nan), cmap="Blues", vmin=0, vmax=1.5)
    ax.imshow(np.where(lake, 1, np.nan), cmap=matplotlib.colors.ListedColormap(["#9c9c9c"]))
    ax.contour(dom, [0.5], colors=["#191919"], linewidths=0.8, linestyles="--")
    r = out.set_index("id").loc[sid]
    ax.set_title(f"{sid}: {r.rain_mean_mm:.0f} mm mean, {r.peak_flooded_km2:.0f} km² ≥0.15 m", loc="left", fontsize=10, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axs, shrink=0.6, label="peak water depth (m), simulation; grey = lakes")
fig.savefig(os.path.join(L.ROOT, "data", "hyderabad", "checks", "storms_peak_depth.png"), bbox_inches="tight", dpi=110)
