"""Step 5: U-Net + FiLM flood surrogate (guide Part A4-A6, with the CLAUDE.md / Part B changes).

  .venv/bin/python scripts/surrogate.py train --steps 200            # dry run
  .venv/bin/python scripts/surrogate.py train --steps 6000           # full run, resumable (checkpoints every 500)
  .venv/bin/python scripts/surrogate.py eval                         # metrics vs simulator + two baselines
  .venv/bin/python scripts/surrogate.py predict --storm real_20201014  # writes runs/pred/<storm>/depth_cm.i16 ...

Model: widths 16, 32, 64, 96, 128 (CLAUDE.md); outputs log-depth, log-speed, wet logit.
Inputs: 16 static channels (elevation as z-score, trap 5) + 5 spatial rain channels (trailing 1/4/12/48-step sums and
cumulative, log1p) + a forcing vector for FiLM (15 rain features of guide A4, antecedent rain, AMC, drain multiplier,
rain centroid and spread). Targets log1p(10*m). One forward pass per output step, no autoregression (as Bangkok).
Scores are against OUR SIMULATOR, not real floods.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rain_lib as R  # noqa: E402
import sim_lib as L  # noqa: E402

RUNS = os.path.join(L.ROOT, "runs", "storms")
OUT = os.environ.get("SURR_OUT") or os.path.join(L.ROOT, "runs", "model")
CSV = os.path.join(L.ROOT, "data", "hyderabad", "scenarios.csv")
THR = 0.15
WIDTHS = tuple(int(v) for v in os.environ.get("SURR_WIDTHS", "16,32,64,96,128").split(","))
TRAIL = (1, 2, 4, 8, 12, 24, 48, 96, 192, 384)
SPATIAL = tuple(int(v) for v in os.environ.get("SURR_SPATIAL", "1,4,12,48").split(","))
DRAIN_MULT = {"low": 0.5, "mid": 1.0, "high": 1.5}
AMC_CODE = {"I": -1.0, "II": 0.0, "III": 1.0}
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- inputs
def static_channels():
    s = L.static()
    def z(a):
        return (a - a.mean()) / a.std()
    dem = s.dem_m.values.astype("float64")
    ny, nx = dem.shape
    yy, xx = np.meshgrid(np.linspace(-1, 1, ny), np.linspace(-1, 1, nx), indexing="ij")
    ch = [
        z(dem), z(s.dem_burned_m.values),
        (s.manning_n.values - 0.06) / 0.03, (s.curve_number.values - 80) / 15,
        np.clip(s.relief_s3.values, -5, 5) / 2, np.clip(s.relief_s15.values, -10, 10) / 5, np.clip(s.relief_s40.values, -40, 40) / 10,
        s.lake_mask.values, s.nala_mask.values, np.log1p(np.clip(s.hand_m.values, 0, None)) / 2 - 1,
        np.log1p(s.flow_acc_cells.values) / 5 - 1, s.imperv_frac.values, s.drain_capacity_mmph.values / 20,
        s.slope_deg.values / 10, s.twi.values / 10 - 1, np.log1p(s.dist_to_drain_m.values) / 8 - 0.5,
        xx, yy,
    ]
    a = np.stack(ch).astype("float32")
    return np.nan_to_num(a)


def forcing(rc, amc, p5, drain):
    """Per-step forcing vectors (T, G) from coarse rain rc (T, nyc, nxc) in mm per 15 min."""
    T = rc.shape[0]
    m = rc.mean((1, 2)).astype("float64")
    cs = np.r_[0, np.cumsum(m)]
    clon, clat = np.meshgrid(np.linspace(-1, 1, rc.shape[2]), np.linspace(-1, 1, rc.shape[1]))
    feats = []
    last_rain = -10 ** 6
    runmax = 0.0
    for t in range(T):
        f = [np.log1p(cs[t + 1] - cs[max(0, t + 1 - k)]) for k in TRAIL]
        runmax = max(runmax, m[t])
        if m[t] >= 0.5 / 4:
            last_rain = t
        f += [np.log1p(cs[t + 1]), np.log1p(runmax * 4), np.log1p(m[max(0, t - 23):t + 1].max() * 4),
              np.log1p(t * 0.25) / 5, min((t - last_rain) * 0.25, 72) / 24]
        w = rc[max(0, t - 11):t + 1].sum(0)
        ws = w.sum()
        cx, cy = ((w * clon).sum() / ws, (w * clat).sum() / ws) if ws > 1e-3 else (0.0, 0.0)
        spread = float(w.std() / (w.mean() + 1e-3)) if ws > 1e-3 else 0.0
        f += [np.log1p(p5), AMC_CODE[amc], DRAIN_MULT[drain], cx, cy, np.log1p(spread)]
        feats.append(f)
    return np.array(feats, "float32")


def rain_maps(rc, t):
    """Spatial rain channels at step t, coarse resolution: (len(SPATIAL)+1, nyc, nxc)."""
    out = [np.log1p(rc[max(0, t + 1 - k):t + 1].sum(0)) for k in SPATIAL]
    out.append(np.log1p(rc[:t + 1].sum(0)) / 2)
    return np.stack(out).astype("float32")


class Storms:
    def __init__(self, split=None):
        df = pd.read_csv(CSV)
        self.df = df if split is None else df[df.split.isin(split if isinstance(split, (list, tuple)) else [split])]
        s = L.static()
        self.ny, self.nx = s.sizes["y"], s.sizes["x"]
        self.items = {}
        for _, r in self.df.iterrows():
            d = os.path.join(RUNS, r.id)
            if not os.path.exists(os.path.join(d, "result.txt")):
                continue
            rc = np.load(os.path.join(d, "rain_coarse.npy"))
            T = int(r.t_out)
            rc_full = np.concatenate([rc, np.zeros((T - rc.shape[0],) + rc.shape[1:], "float32")])
            dep, spd = L.outputs(d)
            p5 = float(r.antecedent_5d_mm) if pd.notna(r.antecedent_5d_mm) else 20.0
            self.items[r.id] = dict(rc=rc_full, depth=dep, speed=spd, g=forcing(rc_full, r.amc, p5, r.drain), T=dep.shape[0], row=r)
        self.ids = list(self.items)


# ---------------------------------------------------------------- model
class FiLMBlock(nn.Module):
    def __init__(self, cin, c, gd=128, dil=1):
        super().__init__()
        self.c1 = nn.Conv2d(cin, c, 3, padding=dil, dilation=dil); self.n1 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv2d(c, c, 3, padding=dil, dilation=dil); self.n2 = nn.GroupNorm(8, c)
        self.film = nn.Linear(gd, 2 * c)
        self.skip = nn.Conv2d(cin, c, 1) if cin != c else nn.Identity()

    def forward(self, x, g):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        sc, sh = self.film(g).chunk(2, 1)
        h = h * (1 + sc[..., None, None]) + sh[..., None, None]
        return F.silu(h + self.skip(x))


class UNetFiLM(nn.Module):
    def __init__(self, cin, gdim, w=WIDTHS):
        super().__init__()
        self.g = nn.Sequential(nn.Linear(gdim, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.stem = nn.Conv2d(cin, w[0], 3, padding=1)
        self.enc = nn.ModuleList([FiLMBlock(w[0], w[0])] + [FiLMBlock(w[i - 1], w[i]) for i in range(1, len(w))])
        self.mid = nn.ModuleList([FiLMBlock(w[-1], w[-1], dil=2), FiLMBlock(w[-1], w[-1], dil=4)])
        self.dec = nn.ModuleList([FiLMBlock(w[i + 1] + w[i], w[i]) for i in reversed(range(len(w) - 1))])
        self.head = nn.Conv2d(w[0], 3, 1)

    def forward(self, x, g):
        g = self.g(g)
        h = self.stem(x)
        skips = []
        for i, b in enumerate(self.enc):
            if i:
                h = F.max_pool2d(h, 2)
            h = b(h, g); skips.append(h)
        for b in self.mid:
            h = b(h, g)
        for b, sk in zip(self.dec, reversed(skips[:-1])):
            h = F.interpolate(h, scale_factor=2, mode="nearest")
            h = b(torch.cat([h, sk], 1), g)
        return self.head(h)


class Runner:
    def __init__(self, gstats=None):
        self.st = torch.from_numpy(static_channels()).to(DEV)
        self.gstats = gstats

    def batch_inputs(self, items, ts):
        rm = torch.from_numpy(np.stack([rain_maps(it["rc"], t) for it, t in zip(items, ts)])).to(DEV)
        rm = F.interpolate(rm, size=self.st.shape[1:], mode="bilinear", align_corners=False)
        x = torch.cat([self.st[None].expand(len(items), -1, -1, -1), rm], 1)
        g = np.stack([it["g"][t] for it, t in zip(items, ts)])
        g = (g - self.gstats[0]) / self.gstats[1]
        return x, torch.from_numpy(g.astype("float32")).to(DEV)


def to_log(m):
    return np.log1p(10 * np.clip(m, 0, None))


def from_log(y):
    return np.clip(np.expm1(y) / 10, 0, None)


# ---------------------------------------------------------------- train
def train(steps, batch, lr, resume=True):
    torch.manual_seed(0); rng = np.random.default_rng(0)
    os.makedirs(OUT, exist_ok=True)
    tr = Storms("train")
    va = Storms("val")
    G = np.concatenate([it["g"] for it in tr.items.values()])
    gstats = (G.mean(0), G.std(0) + 1e-6)
    np.save(os.path.join(OUT, "gstats.npy"), np.stack(gstats))
    run = Runner(gstats)
    cin = run.st.shape[0] + len(SPATIAL) + 1
    model = UNetFiLM(cin, G.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    ck = os.path.join(OUT, "ckpt.pt")
    start = 0
    if resume and os.path.exists(ck):
        c = torch.load(ck, map_location=DEV)
        if c.get("steps_total") == steps:
            model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); start = c["step"]
            print(f"resumed at step {start}")
    ids = tr.ids
    Ts = np.array([tr.items[i]["T"] for i in ids], float)
    pw = Ts ** 0.5 / (Ts ** 0.5).sum()          # pick storm ∝ T^0.5, then uniform step  => pair prob ∝ T^-0.5
    lake = torch.from_numpy(L.static().lake_mask.values == 1).to(DEV)
    log = open(os.path.join(OUT, "train_log.txt"), "a")
    t0 = time.time()
    model.train()
    for step in range(start, steps):
        sel = rng.choice(len(ids), batch, p=pw)
        items = [tr.items[ids[k]] for k in sel]
        ts = [int(rng.integers(0, it["T"])) for it in items]
        x, g = run.batch_inputs(items, ts)
        d = np.stack([it["depth"][t] for it, t in zip(items, ts)]).astype("float32") / 100
        s = np.stack([it["speed"][t] for it, t in zip(items, ts)]).astype("float32") / 100
        yd = torch.from_numpy(to_log(d)).to(DEV); ys = torch.from_numpy(to_log(s)).to(DEV)
        wet = torch.from_numpy(d >= THR).to(DEV)
        out = model(x, g)
        w = 1 + 4 * (wet & ~lake).float()
        loss = (w * ((out[:, 0] - yd) ** 2 + 0.5 * (out[:, 1] - ys) ** 2)).sum() / w.sum() \
            + 0.2 * F.binary_cross_entropy_with_logits(out[:, 2], wet.float())
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % 50 == 0:
            msg = f"step {step+1} loss {loss.item():.5f} lr {sched.get_last_lr()[0]:.2e} {(time.time()-t0)/(step+1-start):.3f} s/step"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if (step + 1) % 500 == 0 or step + 1 == steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1,
                            steps_total=steps, cin=cin, gdim=G.shape[1], widths=WIDTHS, spatial=SPATIAL), ck)
            if va.ids:
                m = evaluate_set(model, run, va, max_steps=12)
                msg = f"  val@{step+1}: CSI {m['csi']:.3f} FAR {m['far']:.3f} wet RMSE {m['wet_rmse']:.3f} m"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
                model.train()
    torch.save(model.state_dict(), os.path.join(OUT, "model.pt"))
    print(f"done in {(time.time()-t0)/60:.1f} min")


def load_model():
    global SPATIAL
    c = torch.load(os.path.join(OUT, "ckpt.pt"), map_location=DEV)
    SPATIAL = tuple(c.get("spatial", (1, 4, 12, 48)))
    model = UNetFiLM(c["cin"], c["gdim"], tuple(c.get("widths", (16, 32, 64, 96, 128)))).to(DEV)
    sd = os.path.join(OUT, "model.pt")
    model.load_state_dict(torch.load(sd, map_location=DEV) if os.path.exists(sd) else c["model"])
    model.eval()
    gs = np.load(os.path.join(OUT, "gstats.npy"))
    return model, Runner((gs[0], gs[1]))


@torch.no_grad()
def predict_storm(model, run, it, every=1, bs=8):
    T = it["T"]; ts = list(range(0, T, every))
    D, S, P = [], [], []
    for k in range(0, len(ts), bs):
        tt = ts[k:k + bs]
        x, g = run.batch_inputs([it] * len(tt), tt)
        o = model(x, g).float().cpu().numpy()
        D.append(from_log(o[:, 0])); S.append(from_log(o[:, 1])); P.append(1 / (1 + np.exp(-o[:, 2])))
    return ts, np.concatenate(D), np.concatenate(S), np.concatenate(P)


# ---------------------------------------------------------------- metrics
def mask_eval():
    s = L.static()
    return (s.domain_mask.values == 1) & (s.lake_mask.values == 0)


def scores(pred, truth, m):
    """pred, truth: (T, ny, nx) metres. Flood = depth >= 0.15 m inside the study area, lakes excluded."""
    p, t = pred[:, m], truth[:, m]
    pw, tw = p >= THR, t >= THR
    hits = (pw & tw).sum(); miss = (~pw & tw).sum(); fa = (pw & ~tw).sum()
    wet = pw | tw
    pa, ta = pw.sum(1), tw.sum(1)
    pmax, tmax = p.max(0), t.max(0)
    hm, mm, fm = ((pmax >= THR) & (tmax >= THR)).sum(), ((pmax < THR) & (tmax >= THR)).sum(), ((pmax >= THR) & (tmax < THR)).sum()
    return dict(csi=hits / max(hits + miss + fa, 1), pod=hits / max(hits + miss, 1), far=fa / max(hits + fa, 1),
                rmse=float(np.sqrt(((p - t) ** 2).mean())), wet_rmse=float(np.sqrt(((p - t)[wet] ** 2).mean())) if wet.any() else 0.0,
                peak_area_err_pct=100 * (pa.max() - ta.max()) / max(ta.max(), 1), peak_area_truth_km2=ta.max() * 0.0225,
                maxdepth_csi=hm / max(hm + mm + fm, 1))


def evaluate_set(model, run, ds, max_steps=None):
    m = mask_eval(); agg = []
    for sid in ds.ids:
        it = ds.items[sid]
        every = max(1, it["T"] // max_steps) if max_steps else 1
        ts, D, _, _ = predict_storm(model, run, it, every)
        truth = np.asarray(it["depth"][ts], "float32") / 100
        agg.append(scores(D, truth, m))
    return {k: float(np.mean([a[k] for a in agg])) for k in agg[0]}


def storm_signature(it):
    r = it["rc"].mean((1, 2))
    return np.array([np.log1p(r.sum()), np.log1p(r.max() * 4), np.log1p((r > 0.05).sum() * 0.25), it["g"][0, 15], it["g"][0, 16]])


def evaluate():
    model, run = load_model()
    tr = Storms("train"); te = Storms("test")
    m = mask_eval()
    sig_tr = np.stack([storm_signature(tr.items[i]) for i in tr.ids]); mu, sd = sig_tr.mean(0), sig_tr.std(0) + 1e-6
    rows = []
    for sid in te.ids:
        it = te.items[sid]
        ts, D, S, P = predict_storm(model, run, it)
        truth = np.asarray(it["depth"][:], "float32") / 100
        r_ai = scores(D, truth, m)
        r_dry = scores(np.zeros_like(truth), truth, m)
        k = int(np.argmin((((sig_tr - storm_signature(it)) - 0) / sd) ** 2 @ np.ones(sig_tr.shape[1])))
        near = tr.items[tr.ids[k]]
        idx = np.minimum(np.arange(it["T"]), near["T"] - 1)
        r_nn = scores(np.asarray(near["depth"][idx], "float32") / 100, truth, m)
        for name, r in (("surrogate", r_ai), ("always_dry", r_dry), (f"nearest_storm({tr.ids[k]})", r_nn)):
            rows.append(dict(storm=sid, method=name, **{kk: round(float(v), 4) for kk, v in r.items()}))
        print(f"{sid:28s} AI CSI {r_ai['csi']:.3f} FAR {r_ai['far']:.3f} wetRMSE {r_ai['wet_rmse']:.3f} peakArea {r_ai['peak_area_err_pct']:+.1f}% | "
              f"nearest {tr.ids[k]} CSI {r_nn['csi']:.3f} | dry CSI {r_dry['csi']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "test_metrics.csv"), index=False)
    df["kind"] = df.method.str.replace(r"\(.*\)", "", regex=True)
    summ = df.groupby("kind")[["csi", "pod", "far", "rmse", "wet_rmse", "peak_area_err_pct", "maxdepth_csi"]].mean()
    print(f"\nmean over {len(te.ids)} test storms (scored against the SIMULATOR, threshold {THR} m, lakes excluded):")
    print(summ.round(3).to_string())
    summ.round(4).to_csv(os.path.join(OUT, "test_summary.csv"))
    json.dump(dict(n_test_storms=len(te.ids), test_storms=te.ids, threshold_m=THR), open(os.path.join(OUT, "test_info.json"), "w"))


def predict(storms):
    model, run = load_model()
    ds = Storms()
    for sid in storms:
        it = ds.items[sid]
        ts, D, S, P = predict_storm(model, run, it)
        d = os.path.join(L.ROOT, "runs", "pred", sid); os.makedirs(d, exist_ok=True)
        np.clip(D * 100 + 0.5, 0, 32767).astype("int16").tofile(os.path.join(d, "depth_cm.i16"))
        np.clip(S * 100 + 0.5, 0, 32767).astype("int16").tofile(os.path.join(d, "speed_cms.i16"))
        np.clip(P * 100 + 0.5, 0, 100).astype("int16").tofile(os.path.join(d, "wetprob_pct.i16"))
        print(f"{sid}: {len(ts)} steps -> {d}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "predict"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--storm", nargs="*", default=[])
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.steps, a.batch, a.lr, resume=not a.fresh)
    elif a.cmd == "eval":
        evaluate()
    else:
        predict(a.storm)
