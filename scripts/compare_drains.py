"""Compare v1 drains (delete water) with v2 drains (carry water to nalas, can back up) on storms other than Oct 2020."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rain_lib as R, sim_lib as L
s = L.static(); shape = (s.sizes["y"], s.sizes["x"])
dom = s.domain_mask.values == 1; lake = s.lake_mask.values == 1; nala = s.nala_mask.values == 1
built = (s.built_frac.values > 0.5) & dom & ~lake & ~nala
df = pd.read_csv(os.path.join(L.ROOT, "data", "hyderabad", "scenarios.csv")).set_index("id")
STORMS = ["real_20230721", "real_20220723", "real_20210715", "design_T10_3h"]
rows, peaks = [], {}
for sid in STORMS:
    r = df.loc[sid]; rc = np.load(os.path.join(L.ROOT, "runs", "storms", sid, "rain_coarse.npy"))
    for mode in (0, 1):
        d = os.path.join(L.ROOT, "runs", "compare", f"{sid}_mode{mode}")
        if not os.path.exists(os.path.join(d, "result.txt")):
            L.prepare(d, {"rain_mm": R.upsample(rc, *shape), "t_out": int(r.t_out), "amc": r.amc, "drain": r.drain, "drain_mode": mode})
            L.run(d)
        res = L.result(d); dep, _ = L.outputs(d); pk = dep.max(0) / 100
        peaks[(sid, mode)] = pk
        rows.append(dict(storm=sid, drains="v1 delete" if mode == 0 else "v2 to nala", mass_error_pct=res["mass_error_pct"],
                         built_flooded_km2=round(float((pk[built] >= 0.15).sum() * 0.0225), 1),
                         all_flooded_km2=round(float((pk[dom & ~lake] >= 0.15).sum() * 0.0225), 1),
                         drain_lost_pct=round(100 * res["drain_m3"] / res["rain_m3"], 1),
                         drain_moved_pct=round(100 * res.get("drain_moved_m3", 0) / res["rain_m3"], 1),
                         left_grid_pct=round(100 * res["boundary_out_m3"] / res["rain_m3"], 1)))
t = pd.DataFrame(rows); print(t.to_string(index=False))
t.to_csv(os.path.join(L.ROOT, "runs", "compare", "drains_v1_v2.csv"), index=False)
fig, axs = plt.subplots(1, 2, figsize=(14, 6.5))
for ax, mode in zip(axs, (0, 1)):
    pk = peaks[(STORMS[0], mode)]
    ax.imshow(np.where(dom, s.dem_m.values, np.nan), cmap="Greys", alpha=0.5)
    im = ax.imshow(np.where((pk >= 0.05) & ~lake, pk, np.nan), cmap="Blues", vmin=0, vmax=1.5)
    ax.set_title(f"{STORMS[0]} peak depth — drains {'v1: delete water' if mode == 0 else 'v2: carry to nalas'}", loc="left", fontweight="bold", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im, ax=axs, shrink=0.8, label="peak depth (m), simulation")
fig.savefig(os.path.join(L.ROOT, "data", "hyderabad", "checks", "drains_v1_v2.png"), bbox_inches="tight", dpi=110)
