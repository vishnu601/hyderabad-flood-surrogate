"""Where is the surrogate wrong? Breaks errors down by storm phase, place type and depth. Scored against the simulator."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surrogate as S, sim_lib as L
model, run = S.load_model()
st = L.static(); m = S.mask_eval()
nala = st.nala_mask.values == 1; chan = st.flow_acc_cells.values >= 100
place = {"nala/channel": m & (nala | chan), "elsewhere": m & ~(nala | chan)}
rows = []
for split in ("test", "train"):
    ds = S.Storms(split)
    ids = ds.ids if split == "test" else ds.ids[::6]
    for sid in ids:
        it = ds.items[sid]
        ts, D, _, _ = S.predict_storm(model, run, it)
        T = np.asarray(it["depth"][:], "float32") / 100
        r = it["rc"].mean((1, 2)); wetsteps = np.where(r > 0.02)[0]; end = wetsteps.max() if len(wetsteps) else 0
        phase = np.where(np.arange(len(ts)) <= end, "raining", np.where(np.arange(len(ts)) <= end + 24, "0-6 h after", ">6 h after"))
        for ph in ("raining", "0-6 h after", ">6 h after"):
            k = phase == ph
            if not k.any():
                continue
            for pn, pm in place.items():
                p, t = D[k][:, pm], T[k][:, pm]
                pw, tw = p >= 0.15, t >= 0.15
                h, mi, fa = (pw & tw).sum(), (~pw & tw).sum(), (pw & ~tw).sum()
                rows.append(dict(split=split, storm=sid, phase=ph, place=pn, hits=h, miss=mi, fa=fa,
                                 bias_wet_m=float((p - t)[tw].mean()) if tw.any() else np.nan))
d = pd.DataFrame(rows)
g = d.groupby(["split", "phase", "place"])[["hits", "miss", "fa"]].sum()
g["csi"] = g.hits / (g.hits + g.miss + g.fa); g["miss_share"] = g.miss / (g.miss + g.fa)
g["cells_wrong_share"] = (g.miss + g.fa) / (g.miss + g.fa).groupby(level=0).transform("sum")
print(g.round(3).to_string())
print("\nper storm CSI, train vs test:")
c = d.groupby(["split", "storm"])[["hits", "miss", "fa"]].sum(); c["csi"] = c.hits / (c.hits + c.miss + c.fa)
print(c.csi.groupby(level=0).describe().round(3).to_string())
print("\nmean depth bias on truly wet cells (m):"); print(d.groupby(["split", "phase"]).bias_wet_m.mean().round(3).to_string())
