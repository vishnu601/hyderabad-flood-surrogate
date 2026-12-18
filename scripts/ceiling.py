"""How high can CSI go? Re-run the simulator on each test storm with rain changed by a tiny amount
(1-2 %, far below what any rain gauge or radar can measure) and score it against the original run,
exactly as the surrogate is scored. If the simulator only agrees with itself at X, CSI above X is not meaningful."""
import os, sys, shutil
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim_lib as L, rain_lib as R, surrogate as S

RUNS = os.path.join(L.ROOT, "runs", "storms"); OUT = os.path.join(L.ROOT, "runs", "ceiling")
FACTORS = (0.98, 0.99, 1.01, 1.02)

def job(a):
    sid, f = a
    row = pd.read_csv(S.CSV).set_index("id").loc[sid]
    s = L.static()
    rain = R.upsample(np.load(os.path.join(RUNS, sid, "rain_coarse.npy")), s.sizes["y"], s.sizes["x"]) * f
    d = os.path.join(OUT, f"{sid}_x{f:.2f}")
    L.prepare(d, {"rain_mm": rain, "t_out": int(row.t_out), "amc": row.amc, "drain": row.drain})
    r = L.run(d)
    return sid, f, r["mass_error_pct"]

if __name__ == "__main__":
    df = pd.read_csv(S.CSV); ids = list(df[df.split == "test"].id)
    with Pool(8) as p:
        for sid, f, me in p.imap_unordered(job, [(i, f) for i in ids for f in FACTORS]):
            print(f"ran {sid} x{f}  mass error {me:.4f} %", flush=True)
    m = S.mask_eval(); ny, nx = L.static().sizes["y"], L.static().sizes["x"]
    rows = []
    for sid in ids:
        t, _ = L.outputs(os.path.join(RUNS, sid)); t = np.asarray(t, "float32") / 100
        for f in FACTORS:
            p, _ = L.outputs(os.path.join(OUT, f"{sid}_x{f:.2f}")); p = np.asarray(p, "float32") / 100
            r = S.scores(p, t, m); rows.append(dict(storm=sid, rain_change_pct=round(100 * (f - 1)), csi=r["csi"], far=r["far"], peak_area_err_pct=r["peak_area_err_pct"]))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, "ceiling.csv"), index=False)
    print(d.pivot(index="storm", columns="rain_change_pct", values="csi").round(3).to_string())
    print("\nmean CSI of simulator vs itself:"); print(d.groupby("rain_change_pct").csi.mean().round(3).to_string())
    for sid in ids:
        for f in FACTORS:
            shutil.rmtree(os.path.join(OUT, f"{sid}_x{f:.2f}", ), ignore_errors=True) if False else None
