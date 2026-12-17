"""Step 4: build ~50 storms, run the simulator on each, write data/hyderabad/scenarios.csv.

  .venv/bin/python scripts/make_storms.py --plan        # list storms, write scenarios.csv, no simulation
  .venv/bin/python scripts/make_storms.py --dry 1       # simulate the first storm only (timing)
  .venv/bin/python scripts/make_storms.py --workers 6   # simulate all; resumable (skips finished runs)

Classes (CLAUDE.md step 4):
  real    ~20  gauge-day totals (IDW) x Open-Meteo hourly shape (VALIDATION.md recipe), 2 gauge days + 12 h tail
  design  ~20  Gumbel 24 h depths, IMD reduction, alternating blocks, uniform; plus moving storm cells
  variant ~10  scaled copies, wet ground (AMC III), low/high drains; always on the same split side as the parent
Rain is built on a 2.4 km grid and upsampled to 150 m (the surrogate gets exactly the same rain).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rain_lib as R  # noqa: E402
import sim_lib as L  # noqa: E402

RUNS = os.path.join(L.ROOT, "runs", "storms")
CSV = os.path.join(L.ROOT, "data", "hyderabad", "scenarios.csv")
TAIL = 48   # 12 h of drainage after the rain (15-min steps)
AOI = (78.20, 78.70, 17.20, 17.65)


def study_gauges():
    tab, gp = R.daily_table()
    inside = (gp.lon.between(AOI[0], AOI[1]) & gp.lat.between(AOI[2], AOI[3])).values
    return tab, gp, inside


def antecedent_amc(tab, inside, first_day):
    """AMC from 5-day antecedent rain (area mean of study gauges), growing season thresholds (guide B5.2)."""
    days = pd.date_range(first_day - pd.Timedelta(days=5), periods=5)
    p5 = float(np.nansum([np.nanmean(tab.loc[d].values[inside]) if d in tab.index else 0 for d in days]))
    return ("I" if p5 < 36 else "II" if p5 <= 53 else "III"), p5


def pick_real(tab, inside, n=20):
    area = tab.loc[:, tab.columns[inside]].mean(axis=1, skipna=True)
    area = area[tab.loc[:, tab.columns[inside]].notna().sum(axis=1) >= 10]       # need >= 10 study gauges reporting
    chosen = []
    for d, v in area.sort_values(ascending=False).items():
        if len(chosen) >= n:
            break
        if any(abs((d - c).days) <= 2 for c in chosen):
            continue
        chosen.append(d)
    must = [pd.Timestamp("2020-10-14"), pd.Timestamp("2020-10-18")]       # the two Oct 2020 storms (gauge days)
    for m in must:
        if m not in chosen:
            chosen = chosen[:-1] + [m] if len(chosen) >= n else chosen + [m]
    return sorted(chosen), area


def gumbel_p24(tab, inside):
    t = tab.loc[:, tab.columns[inside]]
    amax = t.groupby(t.index.year).max()
    amax = amax.loc[[y for y in amax.index if y <= 2025]]  # 2026 incomplete
    x = amax.values.ravel(); x = x[~np.isnan(x)]
    mu, sd = x.mean(), x.std(ddof=1)
    out = {}
    for T in (2, 5, 10, 25, 50, 100):
        K = -np.sqrt(6) / np.pi * (0.5772 + np.log(np.log(T / (T - 1))))
        out[T] = float(mu + K * sd)
    return out, len(x), int(amax.shape[0])


def alt_block(total_24, dur_h):
    """15-min alternating-block hyetograph of a dur_h-hour storm; depths from P_t = P24 (t/24)^(1/3)."""
    n = int(dur_h * 4)
    cum = total_24 * ((np.arange(1, n + 1) / 4) / 24) ** (1 / 3)
    inc = np.diff(np.r_[0, cum])
    order = np.argsort(-inc)
    peak = int(round(0.4 * (n - 1)))
    pos = [peak]; k = 1
    while len(pos) < n:
        for p in (peak - k, peak + k):
            if 0 <= p < n and len(pos) < n:
                pos.append(p)
        k += 1
    b = np.zeros(n)
    for p, v in zip(pos, inc[order]):
        b[p] = v
    return b


def moving_cell(s, peak_mmph, speed_kmh, heading_deg, sigma_km, hours, start_offset_km=-35, lateral_km=0.0):
    clon, clat = R.coarse_centres(s)
    x, y = R._xy_km(clon, clat)
    x0, y0 = x.mean(), y.mean()
    th = np.radians(heading_deg)
    steps = int(hours * 4)
    out = np.zeros((steps,) + clon.shape, "float32")
    for k in range(steps):
        d = start_offset_km + speed_kmh * (k + 0.5) / 4
        cx = x0 + d * np.sin(th) + lateral_km * np.cos(th)
        cy = y0 + d * np.cos(th) - lateral_km * np.sin(th)
        out[k] = peak_mmph / 4 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma_km ** 2))
    return out


def plan():
    s = L.static()
    nyc, nxc = s.sizes["y"] // R.COARSE, s.sizes["x"] // R.COARSE
    tab, gp, inside = study_gauges()
    rows, rains = [], {}

    # ---- real storms
    peaks, area = pick_real(tab, inside)
    for d in peaks:
        days = [d - pd.Timedelta(days=1), d]
        rc, flags, totals = R.real_storm_coarse(days, s)
        amc, p5 = antecedent_amc(tab, inside, days[0])
        sid = f"real_{d:%Y%m%d}"
        rains[sid] = rc
        rows.append(dict(id=sid, cls="real", parent="", start=f"{days[0] - pd.Timedelta(hours=16):%Y-%m-%d %H:%M}",
                         amc=amc, antecedent_5d_mm=round(p5, 1), drain="mid", scale=1.0,
                         note="; ".join(flags) + f" gauge-day area means {[round(t['grid_mean'], 1) for t in totals]}"))

    # ---- design storms
    p24, nvals, nyears = gumbel_p24(tab, inside)
    json.dump(dict(p24_mm=p24, n_values=nvals, n_years=nyears), open(os.path.join(L.ROOT, "data", "hyderabad", "design_p24.json"), "w"), indent=1)
    for T in (2, 10, 25, 100):
        for dur in (1, 3, 6, 24):
            b = alt_block(p24[T], dur)
            sid = f"design_T{T}_{dur}h"
            rains[sid] = np.repeat(b[:, None, None], nyc, 1).repeat(nxc, 2).astype("float32")
            rows.append(dict(id=sid, cls="design", parent="", start="", amc="II", antecedent_5d_mm="", drain="mid", scale=1.0,
                             note=f"T={T} y, P24={p24[T]:.0f} mm, {dur} h total {b.sum():.0f} mm, uniform"))
    for i, (pk, sp, hd, sg) in enumerate([(80, 25, 90, 6), (120, 20, 60, 5), (60, 30, 135, 8), (100, 15, 45, 6)]):
        sid = f"cell_{i+1}"
        rains[sid] = moving_cell(s, pk, sp, hd, sg, hours=4)
        rows.append(dict(id=sid, cls="design_cell", parent="", start="", amc="II", antecedent_5d_mm="", drain="mid", scale=1.0,
                         note=f"moving cell: peak {pk} mm/h, {sp} km/h towards {hd} deg, sigma {sg} km, 4 h"))

    # ---- variants (same side as parent)
    def variant(parent, sid, scale=1.0, amc=None, drain=None, note=""):
        p = next(r for r in rows if r["id"] == parent)
        rains[sid] = rains[parent] * scale
        rows.append(dict(p, id=sid, cls="variant", parent=parent, scale=scale, amc=amc or p["amc"], drain=drain or p["drain"], note=note))
    reals = [r["id"] for r in rows if r["cls"] == "real" and not r["id"].startswith("real_202010")]
    for k, pid in enumerate(reals[:4]):
        variant(pid, pid + "_x1.5", scale=1.5, note="scaled x1.5")
    for pid in reals[4:6]:
        variant(pid, pid + "_wet", amc="III", note="wet ground (AMC III)")
    variant("design_T10_3h", "design_T10_3h_wet", amc="III", note="wet ground")
    variant("design_T25_6h", "design_T25_6h_lowdrain", drain="low", note="drains at half capacity")
    variant("design_T100_1h", "design_T100_1h_highdrain", drain="high", note="drains at 1.5x capacity")
    variant("real_20201014", "real_20201014_lowdrain", drain="low", note="Oct 2020 with drains at half capacity")

    # ---- split by storm (variants follow parents). Oct 2020 = headline test.
    test = {"real_20201014", "real_20201018", "design_T25_3h", "design_T10_24h", "cell_2"}
    val = set()
    others = [r["id"] for r in rows if r["cls"] == "real" and r["id"] not in test]
    rng = np.random.default_rng(7)
    val |= set(rng.choice(others, 2, replace=False)) | {"design_T2_6h", "cell_4"}
    for r in rows:
        root = r["parent"] or r["id"]
        r["split"] = "test" if root in test else "val" if root in val else "train"
        rr = rains[r["id"]]
        r["rain_steps"] = rr.shape[0]
        r["t_out"] = rr.shape[0] + TAIL
        dm = rr.mean((1, 2))
        r["rain_mean_mm"] = round(float(dm.sum()), 1)
        r["rain_max_cell_mm"] = round(float(rr.sum(0).max()), 1)
        r["peak_15min_mean_mm"] = round(float(dm.max()), 2)
    df = pd.DataFrame(rows)
    cols = ["id", "cls", "split", "parent", "start", "rain_steps", "t_out", "rain_mean_mm", "rain_max_cell_mm",
            "peak_15min_mean_mm", "amc", "antecedent_5d_mm", "drain", "scale", "note"]
    df[cols].to_csv(CSV, index=False)
    os.makedirs(RUNS, exist_ok=True)
    for sid, rr in rains.items():
        d = os.path.join(RUNS, sid); os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "rain_coarse.npy"), rr.astype("float32"))
    return df


def add_cells(n=14, seed=11):
    """Append n more moving cells to scenarios.csv (existing storms untouched). Track passes the centre line
    (shifted sideways by lateral_km) at mid-storm. Last 3: 1 val, 2 test; the rest train."""
    s = L.static()
    df = pd.read_csv(CSV)
    have = [int(i.split("_")[1]) for i in df.id if i.startswith("cell_") and i.split("_")[1].isdigit()]
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n):
        sid = f"cell_{max(have) + 1 + k}"
        pk, sp, hd = float(rng.uniform(40, 150)), float(rng.uniform(8, 40)), float(rng.uniform(0, 360))
        sg, hrs, lat = float(rng.uniform(3, 10)), int(rng.choice([3, 4, 5])), float(rng.uniform(-15, 15))
        rr = moving_cell(s, pk, sp, hd, sg, hrs, start_offset_km=-sp * hrs / 2, lateral_km=lat)
        d = os.path.join(RUNS, sid); os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "rain_coarse.npy"), rr.astype("float32"))
        dm = rr.mean((1, 2))
        split = "train" if k < n - 3 else "val" if k == n - 3 else "test"
        rows.append(dict(id=sid, cls="design_cell", split=split, parent="", start="", rain_steps=rr.shape[0], t_out=rr.shape[0] + TAIL,
                         rain_mean_mm=round(float(dm.sum()), 1), rain_max_cell_mm=round(float(rr.sum(0).max()), 1),
                         peak_15min_mean_mm=round(float(dm.max()), 2), amc="II", antecedent_5d_mm="", drain="mid", scale=1.0,
                         note=f"moving cell: peak {pk:.0f} mm/h, {sp:.0f} km/h towards {hd:.0f} deg, sigma {sg:.1f} km, {hrs} h, track {lat:+.0f} km off centre"))
    new = pd.DataFrame(rows)
    pd.concat([df, new], ignore_index=True).to_csv(CSV, index=False)
    return new


def add_more(seed=23, n_design=24, n_cells=24, n_shift=16):
    """v4 training storms (all split=train, none derived from val/test storms):
    - n_design non-uniform design storms: T 2-100 y (log-interpolated Gumbel P24), durations avoiding the 3 h and 24 h
      test storms, random peak position, smooth random spatial pattern (+-30 %, ~7 km), random AMC and drains;
    - n_cells moving cells (a third of them two cells at once), rejected if close to a test cell;
    - n_shift real training storms shifted 2-10 km and scaled 0.7-1.4 (parent = a training real storm)."""
    from scipy import ndimage
    s = L.static(); nyc, nxc = s.sizes["y"] // R.COARSE, s.sizes["x"] // R.COARSE
    df = pd.read_csv(CSV); rng = np.random.default_rng(seed)
    p24 = {int(k): v for k, v in json.load(open(os.path.join(L.ROOT, "data", "hyderabad", "design_p24.json")))["p24_mm"].items()}
    lT, lP = np.log(sorted(p24)), [p24[k] for k in sorted(p24)]
    test_cells = [(120, 20, 60, 5, 4), (64, 9, 72, 5.4, 3), (50, 9, 105, 8.1, 5)]
    rows, rains = [], {}

    def field():
        f = ndimage.gaussian_filter(rng.standard_normal((nyc, nxc)), 3, mode="reflect")
        f = np.exp(0.3 * f / f.std()); return f / f.mean()

    def row(sid, cls, rr, note, parent="", amc="II", p5="", drain="mid", scale=1.0):
        dm = rr.mean((1, 2))
        rows.append(dict(id=sid, cls=cls, split="train", parent=parent, start="", rain_steps=rr.shape[0], t_out=rr.shape[0] + TAIL,
                         rain_mean_mm=round(float(dm.sum()), 1), rain_max_cell_mm=round(float(rr.sum(0).max()), 1),
                         peak_15min_mean_mm=round(float(dm.max()), 2), amc=amc, antecedent_5d_mm=p5, drain=drain, scale=scale, note=note))
        rains[sid] = rr.astype("float32")

    for k in range(n_design):
        T = float(np.exp(rng.uniform(np.log(2), np.log(100)))); P = float(np.interp(np.log(T), lT, lP))
        dur = float(rng.choice([1.5, 2, 4, 5, 8, 12, 18])); n = int(dur * 4)
        b = alt_block(P, dur); pk = int(rng.uniform(0.15, 0.85) * (n - 1)); b = np.roll(b, pk - int(round(0.4 * (n - 1))))
        amc = str(rng.choice(["I", "II", "III"], p=[0.2, 0.55, 0.25])); drain = str(rng.choice(["low", "mid", "high"], p=[0.3, 0.5, 0.2]))
        row(f"rdesign_{k+1}", "design", b[:, None, None] * field()[None], f"T={T:.0f} y, {dur} h, peak at {pk/(n-1):.0%}, non-uniform +-30 %, AMC {amc}, drains {drain}",
            amc=amc, drain=drain)

    k = 0
    while k < n_cells:
        two = k % 3 == 2; parts = []; desc = []
        for _ in range(2 if two else 1):
            pk, sp, hd = float(rng.uniform(40, 150)), float(rng.uniform(6, 40)), float(rng.uniform(0, 360))
            sg, hrs, lat = float(rng.uniform(3, 10)), int(rng.choice([2, 3, 4, 5, 6])), float(rng.uniform(-15, 15))
            parts.append((pk, sp, hd, sg, hrs, lat)); desc.append(f"{pk:.0f} mm/h {sp:.0f} km/h {hd:.0f} deg s{sg:.1f} {hrs} h {lat:+.0f} km")
        if not two and any(abs(parts[0][0] - c[0]) < 0.2 * c[0] and abs(parts[0][1] - c[1]) < 0.3 * c[1] and
                           min(abs(parts[0][2] - c[2]), 360 - abs(parts[0][2] - c[2])) < 40 and abs(parts[0][3] - c[3]) < 0.3 * c[3]
                           and parts[0][4] == c[4] for c in test_cells):
            continue
        H = max(p[4] for p in parts) * 4
        rr = np.zeros((H, nyc, nxc), "float32")
        for (pk, sp, hd, sg, hrs, lat) in parts:
            c = moving_cell(s, pk, sp, hd, sg, hrs, start_offset_km=-sp * hrs / 2, lateral_km=lat); rr[:c.shape[0]] += c
        k += 1
        amc = str(rng.choice(["I", "II", "III"], p=[0.2, 0.55, 0.25]))
        row(f"rcell_{k}", "design_cell", rr, "moving cell(s): " + " + ".join(desc) + f", AMC {amc}", amc=amc)

    reals = df[(df.cls == "real") & (df.split == "train")].id.tolist()
    for k in range(n_shift):
        pid = reals[k % len(reals)]; pr = df.set_index("id").loc[pid]
        rc = np.load(os.path.join(RUNS, pid, "rain_coarse.npy"))
        dy, dx = rng.integers(-4, 5, 2); sc = float(rng.uniform(0.7, 1.4))
        rr = np.clip(ndimage.shift(rc, (0, dy, dx), order=1, mode="nearest"), 0, None) * sc
        row(f"{pid}_s{k+1}", "variant", rr, f"rain shifted ({dy * 2.4:+.1f}, {dx * 2.4:+.1f}) km, scaled x{sc:.2f}", parent=pid,
            amc=pr.amc, p5=pr.antecedent_5d_mm, drain=pr.drain, scale=round(sc, 2))

    new = pd.DataFrame(rows)
    assert not set(new.id) & set(df.id)
    for sid, rr in rains.items():
        d = os.path.join(RUNS, sid); os.makedirs(d, exist_ok=True); np.save(os.path.join(d, "rain_coarse.npy"), rr)
    pd.concat([df, new], ignore_index=True).to_csv(CSV, index=False)
    return new


def run_one(sid):
    d = os.path.join(RUNS, sid)
    if os.path.exists(os.path.join(d, "result.txt")):
        r = L.result(d)
        if r["outputs"] > 0:
            return sid, r, 0.0, "cached"
    df = pd.read_csv(CSV).set_index("id")
    row = df.loc[sid]
    s = L.static()
    rc = np.load(os.path.join(d, "rain_coarse.npy"))
    rain = R.upsample(rc, s.sizes["y"], s.sizes["x"])
    L.prepare(d, {"rain_mm": rain, "t_out": int(row.t_out), "amc": row.amc, "drain": row.drain})
    t0 = time.time()
    r = L.run(d)
    return sid, r, time.time() - t0, "ran"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--add-cells", type=int, default=0)
    ap.add_argument("--add-more", action="store_true")
    ap.add_argument("--dry", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.add_more:
        print(add_more()[["id", "rain_mean_mm", "rain_max_cell_mm", "note"]].to_string())
    if a.add_cells:
        print(add_cells(a.add_cells)[["id", "split", "rain_mean_mm", "rain_max_cell_mm", "note"]].to_string())
    if a.plan or not os.path.exists(CSV):
        df = plan()
        print(df[["id", "cls", "split", "rain_mean_mm", "rain_max_cell_mm", "peak_15min_mean_mm", "amc", "drain"]].to_string())
        print(df.groupby(["cls", "split"]).size().unstack(fill_value=0))
        if a.plan:
            sys.exit(0)
    ids = list(pd.read_csv(CSV)["id"])
    if a.dry:
        ids = ids[:a.dry]
    bad = []
    with Pool(a.workers) as pool:
        for sid, r, sec, how in pool.imap_unordered(run_one, ids):
            ok = r["mass_error_pct"] < 1
            if not ok:
                bad.append(sid)
            print(f"{sid:32s} {how:6s} {sec:6.1f} s  mass error {r['mass_error_pct']:.4f} %  {'OK' if ok else 'REJECT'}", flush=True)
    print(f"done {len(ids)} storms, {len(bad)} rejected {bad}")
