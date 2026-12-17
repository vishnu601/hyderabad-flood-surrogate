"""Shared helpers: load the static layers, prepare a simulator run folder, run sim/flood_sim, read results.

A scenario is a dict:
  rain_mm        (T_rain, NY, NX) float32 array: mm per 15 min per cell
  t_out          number of 15-min outputs (>= T_rain; the tail lets water drain)
  amc            'I', 'II' or 'III' (CN adjustment, guide B5.2)
  drain          'low', 'mid' or 'high' (multiplier on drain capacity, VALIDATION.md)
  freeboard_m    initial lake level below full (configs/assumptions.yaml)
"""
import os
import subprocess

import numpy as np
import xarray as xr
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "sim", "flood_sim")
STATIC = os.path.join(ROOT, "data", "hyderabad", "static_layers_150m.nc")
A = yaml.safe_load(open(os.path.join(ROOT, "configs", "assumptions.yaml")))
_S = None


def static():
    global _S
    if _S is None:
        _S = xr.open_dataset(STATIC).load()
    return _S


def cn_amc(cn, amc):
    if amc == "I":
        return 4.2 * cn / (10 - 0.058 * cn)
    if amc == "III":
        return np.minimum(23 * cn / (10 + 0.13 * cn), 100.0)
    return cn


_LAKES = None


def lakes():
    """Connected lakes (8-neighbour) and each lake's spill level: the lowest ground cell on its rim."""
    global _LAKES
    if _LAKES is None:
        from scipy import ndimage
        s = static()
        lab, n = ndimage.label(s.lake_mask.values == 1, structure=np.ones((3, 3)))
        z = s.dem_burned_m.values
        spill = np.full(n + 1, np.nan)
        for k, sl in enumerate(ndimage.find_objects(lab), start=1):
            sl = tuple(slice(max(a.start - 1, 0), a.stop + 1) for a in sl)
            m = lab[sl] == k
            ring = ndimage.binary_dilation(m, structure=np.ones((3, 3))) & (lab[sl] == 0)
            if ring.any():
                spill[k] = z[sl][ring].min()
        _LAKES = (lab, spill)
    return _LAKES


def initial_depth(freeboard_m):
    """Each lake starts with one flat water level, freeboard_m below its spill level (guide D5: FTL - freeboard)."""
    s = static()
    lab, spill = lakes()
    level = np.where(lab > 0, spill[lab] - freeboard_m, -np.inf)
    return np.clip(level - s.bed_m.values, 0, None).astype("float32")


_DTO = None


def drain_targets():
    """Nearest receiving cell for every cell: mapped nala, DEM channel (>= 100 upstream cells) or lake.
    Receiving cells themselves get -1 (their drains, if any, have nowhere else to go)."""
    global _DTO
    if _DTO is None:
        from scipy import ndimage
        s = static()
        thr = A["drains"]["receiver_min_upstream_cells"]["value"]
        recv = (s.nala_mask.values == 1) | (s.flow_acc_cells.values >= thr) | (s.lake_mask.values == 1)
        _, (ri, ci) = ndimage.distance_transform_edt(~recv, return_indices=True)
        to = (ri * s.sizes["x"] + ci).astype("int32")
        to[recv] = -1
        _DTO = to
    return _DTO


def prepare(run_dir, sc, closed=False, h0=None, bed=None):
    s = static()
    os.makedirs(run_dir, exist_ok=True)
    ny, nx = s.sizes["y"], s.sizes["x"]
    rain = np.ascontiguousarray(sc["rain_mm"], dtype="float32")
    assert rain.shape[1:] == (ny, nx), rain.shape
    mult = 0.0 if sc.get("drain") == "off" else A["drains"]["scenario_multipliers"][sc.get("drain", "mid")]
    mode = sc.get("drain_mode", A["drains"]["mode"]["value"])
    if mode == 1:
        mult *= 1 - A["drains"]["blockage"]["value"]
        np.ascontiguousarray(drain_targets()).tofile(os.path.join(run_dir, "drain_to.i32"))
    cn = cn_amc(s.curve_number.values.astype("float64"), sc.get("amc", "II"))
    arrays = {
        "bed.f32": s.bed_m.values if bed is None else bed,
        "manning.f32": s.manning_n.values,
        "cn.f32": cn,
        "drain_mmph.f32": s.drain_capacity_mmph.values * mult,
        "h0.f32": initial_depth(sc.get("freeboard_m", A["lakes"]["initial_freeboard_m"]["value"])) if h0 is None else h0,
        "rain.f32": rain,
    }
    for k, v in arrays.items():
        np.ascontiguousarray(v, dtype="float32").tofile(os.path.join(run_dir, k))
    with open(os.path.join(run_dir, "params.txt"), "w") as f:
        f.write(f"nx {nx}\nny {ny}\nt_rain {rain.shape[0]}\nt_out {sc['t_out']}\ndx 150\nclosed {int(closed)}\n"
                f"drain_mode {mode}\nbackwater_m {A['drains']['backwater_m']['value']}\n")


def run(run_dir, keep_inputs=False):
    r = subprocess.run([SIM, run_dir], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    if not keep_inputs:
        for k in ("rain.f32", "bed.f32", "manning.f32", "cn.f32", "drain_mmph.f32", "h0.f32", "drain_to.i32"):
            p = os.path.join(run_dir, k)
            if os.path.exists(p):
                os.remove(p)
    return result(run_dir)


def result(run_dir):
    out = {}
    for line in open(os.path.join(run_dir, "result.txt")):
        k, v = line.split()
        out[k] = float(v)
    return out


def outputs(run_dir, t_out=None):
    s = static()
    ny, nx = s.sizes["y"], s.sizes["x"]
    d = np.memmap(os.path.join(run_dir, "depth_cm.i16"), dtype="int16", mode="r").reshape(-1, ny, nx)
    v = np.memmap(os.path.join(run_dir, "speed_cms.i16"), dtype="int16", mode="r").reshape(-1, ny, nx)
    return d, v


def uniform_rain(series_mm, ny=None, nx=None):
    s = static()
    ny, nx = s.sizes["y"], s.sizes["x"]
    return np.repeat(np.asarray(series_mm, dtype="float32")[:, None, None], ny, 1).repeat(nx, 2)
