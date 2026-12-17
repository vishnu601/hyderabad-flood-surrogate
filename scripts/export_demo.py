"""Step 6: export storms for the static demo page (demo/index.html).

  .venv/bin/python scripts/export_demo.py
  python3 -m http.server -d demo 8000     # then open http://localhost:8000

Per storm: depth as uint8 in 2 cm units (0-5.1 m), lakes set to 0 (normal lake water is not flooding, trap 9),
gzipped, for the simulation and (if predicted) the AI surrogate. Plus a base map, place points and rain series.
"""
import gzip
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pyproj import Transformer  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_lib as L  # noqa: E402

DEMO = os.path.join(L.ROOT, "demo")
DATA = os.path.join(DEMO, "data")
STORMS = ["real_20201014", "real_20201018", "real_20201014_lowdrain", "design_T25_3h", "design_T10_24h", "cell_2", "cell_18",
          "real_20230721", "design_T100_3h", "real_20220723"]
NAMES = {
    "real_20201014": "13–14 Oct 2020 cloudburst (gauges)", "real_20201018": "17–18 Oct 2020 second storm (gauges)",
    "real_20201014_lowdrain": "13–14 Oct 2020, drains at half capacity", "design_T25_3h": "Design storm: 25-year, 3 hours",
    "design_T10_24h": "Design storm: 10-year, 24 hours", "cell_2": "Moving storm cell, 120 mm/h peak", "cell_18": "Slow moving storm cell, 50 mm/h peak, 5 hours",
    "real_20230721": "20–21 Jul 2023 (gauges)", "design_T100_3h": "Design storm: 100-year, 3 hours",
    "real_20220723": "22–23 Jul 2022 (gauges)",
}


def base_map(s):
    z = s.dem_m.values
    gy, gx = np.gradient(z, 150.0)
    sl = np.arctan(np.hypot(gx, gy)); asp = np.arctan2(-gx, gy)
    hs = np.clip(np.sin(np.radians(45)) * np.cos(sl) + np.cos(np.radians(45)) * np.sin(sl) * np.cos(np.radians(315) - asp), 0, 1)
    zz = (z - np.percentile(z, 2)) / (np.percentile(z, 98) - np.percentile(z, 2))
    g = 0.80 + 0.12 * (hs - 0.7) + 0.05 * np.clip(zz, 0, 1)
    rgb = np.stack([g, g, g], -1)
    rgb[s.built_frac.values > 0.5] *= np.array([0.97, 0.96, 0.95])
    lake = s.lake_mask.values == 1
    rgb[lake] = np.array([0.70, 0.78, 0.86])
    out = s.domain_mask.values == 0
    rgb[out] = rgb[out] * 0.6 + 0.4
    plt.imsave(os.path.join(DATA, "base.png"), np.clip(rgb, 0, 1))


def places(s):
    tr = s.attrs["transform"]
    to = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True)
    pts = []
    for fname in ("places.json",):
        for e in json.load(open(os.path.join(L.ROOT, "data", "hyderabad", "raw", fname)))["elements"]:
            t = e.get("tags", {})
            if e.get("type") != "node" or t.get("place") not in ("suburb", "neighbourhood") or not t.get("name"):
                continue
            if not (78.20 <= e["lon"] <= 78.70 and 17.20 <= e["lat"] <= 17.65):
                continue
            x, y = to.transform(e["lon"], e["lat"])
            c, r = int((x - tr[2]) / tr[0]), int((y - tr[5]) / tr[4])
            pts.append(dict(name=t.get("name:en") or t["name"], kind=t["place"], c=c, r=r, lon=round(e["lon"], 5), lat=round(e["lat"], 5)))
    json.dump(pts, open(os.path.join(DATA, "places.json"), "w"))
    return len(pts)


def pack(depth_cm, lake):
    d = np.asarray(depth_cm, dtype="int32")
    q = np.clip((d + 1) // 2, 0, 255).astype("uint8")
    q[:, lake] = 0
    return gzip.compress(q.tobytes(), 6)


def main():
    s = L.static()
    os.makedirs(DATA, exist_ok=True)
    base_map(s)
    n = places(s)
    open(os.path.join(DATA, "nala.u8.gz"), "wb").write(gzip.compress((s.nala_mask.values == 1).astype("uint8").tobytes()))
    df = pd.read_csv(os.path.join(L.ROOT, "data", "hyderabad", "scenarios.csv")).set_index("id")
    lake = s.lake_mask.values == 1
    meta = dict(ny=s.sizes["y"], nx=s.sizes["x"], cell_m=150, transform=[float(v) for v in s.attrs["transform"]], storms=[])
    ai_info = {}
    p = os.path.join(L.ROOT, "runs", "model", "test_metrics.csv")
    if os.path.exists(p):
        tm = pd.read_csv(p)
        for sid, g in tm.groupby("storm"):
            a = g[g.method == "surrogate"].iloc[0]
            ai_info[sid] = dict(csi=a.csi, far=a.far, wet_rmse=a.wet_rmse, peak_area_err_pct=a.peak_area_err_pct)
    for sid in STORMS:
        r = df.loc[sid]
        d = os.path.join(L.ROOT, "runs", "storms", sid)
        dep, _ = L.outputs(d)
        open(os.path.join(DATA, f"{sid}_sim.u8.gz"), "wb").write(pack(dep, lake))
        has_ai = False
        pd_path = os.path.join(L.ROOT, "runs", "pred", sid, "depth_cm.i16")
        if os.path.exists(pd_path):
            ai = np.fromfile(pd_path, dtype="int16").reshape(dep.shape)
            open(os.path.join(DATA, f"{sid}_ai.u8.gz"), "wb").write(pack(ai, lake))
            has_ai = True
        rc = np.load(os.path.join(d, "rain_coarse.npy"))
        rain = np.zeros(dep.shape[0]); rain[:rc.shape[0]] = rc.mean((1, 2))
        meta["storms"].append(dict(id=sid, name=NAMES.get(sid, sid), cls=r.cls, split=r.split, T=int(dep.shape[0]),
                                   start=r.start if isinstance(r.start, str) else "", rain_mm=[round(float(v), 2) for v in rain],
                                   rain_total_mm=float(r.rain_mean_mm), rain_max_cell_mm=float(r.rain_max_cell_mm),
                                   amc=r.amc, drain=r.drain, note=r.note if isinstance(r.note, str) else "", has_ai=has_ai,
                                   ai_scores=ai_info.get(sid)))
        print(f"{sid}: {dep.shape[0]} frames, AI {'yes' if has_ai else 'no'}")
    json.dump(meta, open(os.path.join(DATA, "meta.json"), "w"))
    print(f"{n} places; wrote {DATA}")


if __name__ == "__main__":
    main()
