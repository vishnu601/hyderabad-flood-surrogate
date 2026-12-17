"""Step 7 / VALIDATION.md level 2: does the October 2020 simulation (and the AI) flood the places that really flooded?

PASS MARKS (written before running, do not move):
  1. At least 70 % of listed places (tank breaches excluded) have peak water >= 0.15 m within 300 m.
     Water inside lakes and inside mapped nalas/rivers does not count (it is not street flooding).
  2. Clearly better than random: the hit rate is above the 95th percentile of 1000 draws of the same number of
     random built-up points (built-up fraction > 0.5, inside the study area, not lake), scored the same way.
  Tank-breach places are scored separately (rain alone cannot predict a breach).
  Place coordinates are OSM name matches, NOT checked by a person: results are provisional until someone signs
  data/validation/flooded_places_oct2020_candidates.csv.

  .venv/bin/python scripts/reality_check.py
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from pyproj import Transformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rain_lib as R  # noqa: E402
import sim_lib as L  # noqa: E402

VAL = os.path.join(L.ROOT, "data", "validation")
OUT = os.path.join(L.ROOT, "runs", "validation")
THR_CM = 15
RADIUS_CELLS = 2          # 300 m at 150 m cells
STORM_OF = {"2020-10-13": "real_20201014", "2020-10-14": "real_20201014", "2020-10-17": "real_20201018", "2020-10-18": "real_20201018"}
AMBIGUOUS = {"indiranagar", "shivajinagar", "rajivnagar"}   # the file itself says "check which one"


def candidates():
    """Match each listed place name to OSM points (places.json + places_extra.json) inside the study area."""
    idx = {}
    for fname in ("places.json", "places_extra.json"):
        for e in json.load(open(os.path.join(R.RAW, fname)))["elements"]:
            t = e.get("tags", {})
            lat = e.get("lat") or e.get("center", {}).get("lat"); lon = e.get("lon") or e.get("center", {}).get("lon")
            if lat is None or not (78.20 <= lon <= 78.70 and 17.20 <= lat <= 17.65):
                continue
            for k in ("name", "name:en", "alt_name"):
                if t.get(k):
                    nm = re.sub(r"^ward \d+\s*", "", t[k], flags=re.I)
                    idx.setdefault(R._key(nm), []).append((lon, lat, t[k], t.get("place") or ("admin" + str(t.get("admin_level", "")))))
    df = pd.read_csv(os.path.join(VAL, "flooded_places_oct2020.csv"))
    rows = []
    for _, r in df.iterrows():
        tries = [r.place] + [p.strip() for p in str(r.place).split(",")]
        tries += [re.sub(r"\b(lake catchment|kunta|colony)\b", "", r.place, flags=re.I).strip()]
        tries += {"Hashamabad": ["Hashimabad"], "L. B. Nagar": ["LB Nagar", "L B Nagar"], "Hakeempet Kunta": ["Hakimpet"],
                  "Alinagar": ["Ali Nagar"], "Lalithabagh": ["Lalitha Bagh"], "Phoolbagh": ["Phool Bagh"]}.get(r.place, [])
        hit, used = None, None
        for q in tries:
            k = R._key(q)
            if k in idx:
                hit, used = idx[k], q
                break
        status = "no OSM match" if hit is None else "ambiguous" if (R._key(r.place) in AMBIGUOUS or len({(round(h[0], 2), round(h[1], 2)) for h in hit}) > 1) else "matched"
        lon = lat = None
        if hit:
            lon, lat = float(np.mean([h[0] for h in hit])), float(np.mean([h[1] for h in hit]))
        rows.append(dict(place=r.place, date=r.date, cause=r.cause, matched_query=used, osm_name=hit[0][2] if hit else "",
                         n_osm_points=len(hit) if hit else 0, lat=lat, lon=lon, match_status=status,
                         location_checked_by="UNCHECKED"))
    c = pd.DataFrame(rows)
    c.to_csv(os.path.join(VAL, "flooded_places_oct2020_candidates.csv"), index=False)
    return c


def run_drain_variants():
    """VALIDATION.md: run each validation storm with low, mid and high drains (outside the training set)."""
    df = pd.read_csv(os.path.join(L.ROOT, "data", "hyderabad", "scenarios.csv")).set_index("id")
    s = L.static()
    out = {}
    for sid in ("real_20201014", "real_20201018"):
        r = df.loc[sid]
        rc = np.load(os.path.join(L.ROOT, "runs", "storms", sid, "rain_coarse.npy"))
        for drain in ("low", "mid", "high"):
            d = os.path.join(L.ROOT, "runs", "storms", sid) if drain == "mid" else os.path.join(OUT, f"{sid}_{drain}")
            if not os.path.exists(os.path.join(d, "result.txt")):
                L.prepare(d, {"rain_mm": R.upsample(rc, s.sizes["y"], s.sizes["x"]), "t_out": int(r.t_out), "amc": r.amc, "drain": drain})
                res = L.run(d)
                assert res["mass_error_pct"] < 1, (sid, drain, res)
            out[(sid, drain)] = d
    return out


def peak_map(path_depth, shape):
    a = np.fromfile(path_depth, dtype="int16").reshape((-1,) + shape)
    return a.max(0)


def score_points(peak, cols, rows, ok):
    ny, nx = peak.shape
    res = []
    for c, r in zip(cols, rows):
        m = 0
        for dr in range(-RADIUS_CELLS, RADIUS_CELLS + 1):
            for dc in range(-RADIUS_CELLS, RADIUS_CELLS + 1):
                if dr * dr + dc * dc > RADIUS_CELLS ** 2 + 1:
                    continue
                rr, cc = r + dr, c + dc
                if 0 <= rr < ny and 0 <= cc < nx and ok[rr, cc]:
                    m = max(m, peak[rr, cc])
        res.append(m)
    return np.array(res)


def main():
    os.makedirs(OUT, exist_ok=True)
    s = L.static(); shape = (s.sizes["y"], s.sizes["x"]); tr = s.attrs["transform"]
    ok = (s.lake_mask.values == 0) & (s.nala_mask.values == 0)
    c = candidates()
    print(c[["place", "date", "cause", "osm_name", "n_osm_points", "match_status"]].to_string())
    runs = run_drain_variants()
    to = Transformer.from_crs("EPSG:4326", "EPSG:32644", always_xy=True)
    use = c[c.match_status == "matched"].copy()
    x, y = to.transform(use.lon.values, use.lat.values)
    use["col"] = ((np.array(x) - tr[2]) / tr[0]).astype(int); use["row"] = ((np.array(y) - tr[5]) / tr[4]).astype(int)
    use["storm"] = use.date.map(STORM_OF)
    built = (s.built_frac.values > 0.5) & (s.domain_mask.values == 1) & (s.lake_mask.values == 0)
    br, bc = np.nonzero(built)
    rng = np.random.default_rng(0)
    results, lines = [], []
    sources = {("sim", d): runs for d in ("low", "mid", "high")}
    for src in ("sim_low", "sim_mid", "sim_high", "ai"):
        for kind, sub in (("rain/nala/river/lake", use[use.cause != "tank_breach"]), ("tank_breach", use[use.cause == "tank_breach"])):
            hits = n = 0
            per = []
            rand_rates = []
            for storm, g in sub.groupby("storm"):
                if src == "ai":
                    p = os.path.join(L.ROOT, "runs", "pred", storm, "depth_cm.i16")
                    if not os.path.exists(p):
                        continue
                else:
                    p = os.path.join(runs[(storm, src.split("_")[1])], "depth_cm.i16")
                pk = peak_map(p, shape)
                v = score_points(pk, g.col.values, g.row.values, ok)
                hits += int((v >= THR_CM).sum()); n += len(g)
                per += [dict(place=pl, storm=storm, peak_depth_m=round(float(d) / 100, 2), hit=bool(d >= THR_CM)) for pl, d in zip(g.place, v)]
                rr = []
                for _ in range(1000):
                    k = rng.integers(0, len(br), len(g))
                    rr.append((score_points(pk, bc[k], br[k], ok) >= THR_CM).sum())
                rand_rates.append(np.array(rr))
            if n == 0:
                continue
            rand = np.sum(rand_rates, axis=0) / n
            rate = hits / n
            p95 = float(np.percentile(rand, 95))
            passed = (rate >= 0.70 and rate > p95) if kind != "tank_breach" else None
            results.append(dict(source=src, kind=kind, n_places=n, hits=hits, hit_rate=round(rate, 3), random_mean=round(float(rand.mean()), 3),
                                random_p95=round(p95, 3), pass_level2=passed))
            if src in ("sim_mid", "ai"):
                for q in per:
                    q.update(source=src, kind=kind)
                lines += per
    R_ = pd.DataFrame(results)
    print("\n" + R_.to_string(index=False))
    R_.to_csv(os.path.join(OUT, "level2_summary.csv"), index=False)
    pd.DataFrame(lines).to_csv(os.path.join(OUT, "level2_places.csv"), index=False)
    miss = pd.DataFrame(lines)
    if len(miss):
        print("\nmisses (simulation, mid drains):")
        print(miss[(miss.source == "sim_mid") & (~miss.hit)][["place", "storm", "kind", "peak_depth_m"]].to_string(index=False))


if __name__ == "__main__":
    main()
