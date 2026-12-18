# Hyderabad flood surrogate (prototype)

An AI model that predicts flood water depth and speed across Hyderabad on a 150 m grid, every 15 minutes, for a given storm.
It learns to copy a physics flood simulator, but runs much faster.

Team: Vishnu, Varun and Rishanth (MGIT, Hyderabad). This is a **prototype, not a warning system**.

## What is in this repo

| Path | What |
|---|---|
| `runs/model/model.pt` | Trained U-Net + FiLM weights (v4) |
| `runs/model/gstats.npy` | Normalisation stats the model needs at run time |
| `runs/model/ckpt.pt` | Full checkpoint (with optimiser state) to resume training |
| `runs/model/test_*.csv` | Test scores against the simulator |
| `scripts/surrogate.py` | Model code: `train`, `eval`, `predict` |
| `sim/flood_sim.c` | Local-inertial flood simulator in C |
| `data/hyderabad/static_layers_150m.nc` | City layers on the 150 m grid (elevation, lakes, nalas, land cover, soil) |
| `data/hyderabad/scenarios.csv` | The 128 storms and their train / val / test split |
| `configs/assumptions.yaml` | Every assumed value, with its source or "assumed" |
| `demo/` | Static demo page with pre-computed simulator and AI floods |
| `PROGRESS.md` | What was done at each step and the results |

Raw downloads (`data/hyderabad/raw/`) and the simulated storms (`runs/storms/`) are not in the repo because of their size.
`bash scripts/get_data.sh` downloads the raw data again.

## Results (v4)

Scored on 8 held-out test storms **against our simulator, not real floods**:

- CSI at 0.15 m: **0.89** (always-dry baseline 0.00, nearest-training-storm baseline 0.50)
- False alarm ratio 0.05, wet-cell RMSE 0.14 m, peak flooded area error −1.6 %
- One test storm (moving cell 2, CSI 0.76) is below the long-term target of 0.80

Real-world check (October 2020): the model and the simulator flood 10 of 15 places reported flooded,
which is no better than random built-up points. So this does **not** yet pass a real-flood test. See `PROGRESS.md`, step 7.

## Run it

Python 3.12 with: torch 2.16, numpy 2.5, scipy 1.18, xarray, netCDF4, rasterio, pandas, matplotlib, PyYAML.

```bash
python3 -m http.server -d demo 8765      # demo page at http://localhost:8765
```

```bash
python scripts/surrogate.py eval                          # scores vs simulator
python scripts/surrogate.py predict --storm real_20201014 # writes runs/pred/<storm>/
```

`eval` and `predict` read the storm runs in `runs/storms/`; rebuild them with `scripts/make_storms.py` and the simulator (see `PROGRESS.md`).
Device is `mps` on a Mac and `cuda` on an NVIDIA GPU.

## Data credits

Copernicus DEM GLO-30 (© DLR / Airbus, ESA), ESA WorldCover 2021, EC JRC / Google Global Surface Water,
SoilGrids (ISRIC), OpenStreetMap contributors (ODbL), Open-Meteo. Check each licence before any commercial use.
