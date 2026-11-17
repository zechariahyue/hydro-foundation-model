"""Stride-1 re-score of TimesFM and persistence on EVERY benchmark basin.

Why: the benchmark scores one-day-ahead targets at a seven-day stride (offset 0, i.e. days
512, 519, ... of each basin's five-year window). On the 1,230 precipitation basins, where
stride-1 TimesFM forecasts were already stored, the seven possible offsets give TimesFM
win rates over persistence that differ by up to 20 points, and offset 0 is the most
favourable. Per-basin NSE from ~185 points is dominated by a few flood days, so the
across-basin median and the paired win rate both carry day-sampling noise that a
basin-level bootstrap cannot see. This script forecasts every day (t >= 512) of every
basin with the SAME loader, checkpoint and context as the benchmark, stores the per-day
forecasts, and writes per-basin NSE at stride 1 and at the benchmark's offset-0 stride 7
(the latter must reproduce the shipped CSVs).

Outputs (experiments/results/):
  timesfm_s1_<DS>_perday.npz      <bid>__sim (float32 per-day TimesFM forecast), <bid>__idx
  timesfm_stride1_<DS>.csv        per basin: n_s1, nse_tfm_s1, nse_pers_s1,
                                  nse_tfm_s7, nse_pers_s7 (offset 0), ac1
Usage (repo root, venv python, GPU):  python experiments/models/run_timesfm_stride1.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from run_foundation_models import load_basin_series, RESULTS_DIR  # noqa: E402

CTX, HORIZON = 512, 1
DS = ["CAMELS-US", "CAMELS-AUS", "CAMELS-IND", "CAMELS-CL", "LamaH-CE", "CAMELS-BR"]


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def main():
    import timesfm
    tfm = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=128,
                                       horizon_len=HORIZON, input_patch_len=32,
                                       output_patch_len=128),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"),
    )
    for ds in DS:
        out_csv = RESULTS_DIR / f"timesfm_stride1_{ds}.csv"
        if out_csv.exists():
            print(f"[skip] {ds}: {out_csv.name} exists", flush=True)
            continue
        basins = load_basin_series(ds, last_years=5)
        t0 = time.time()
        rows, sims = [], {}
        for k, (bid, q_series) in enumerate(basins.items()):
            q = q_series.values.astype(np.float32)
            if len(q) < CTX + HORIZON:
                continue
            starts = np.arange(0, len(q) - CTX - HORIZON + 1)      # stride 1
            idx = starts + CTX
            preds = []
            for i in range(0, len(starts), 256):
                b = [q[s:s + CTX] for s in starts[i:i + 256]]
                f, _ = tfm.forecast(b, freq=[0] * len(b))
                preds.extend([x[0] for x in f])
            sim = np.asarray(preds, np.float32)
            q64 = q.astype(np.float64)
            obs, pers, s64 = q64[idx], q64[idx - 1], sim.astype(np.float64)
            sims[f"{bid}__sim"] = sim
            sims[f"{bid}__idx"] = idx
            rows.append(dict(basin_id=bid, dataset=ds, n_s1=len(idx),
                             nse_tfm_s1=nse(obs, s64), nse_pers_s1=nse(obs, pers),
                             nse_tfm_s7=nse(obs[::7], s64[::7]), nse_pers_s7=nse(obs[::7], pers[::7]),
                             ac1=float(pd.Series(q64).autocorr(1))))
            if (k + 1) % 100 == 0:
                print(f"  {ds} {k + 1}/{len(basins)}  {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(RESULTS_DIR / f"timesfm_s1_{ds}_perday.npz", **sims)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[OK] {ds}: {len(rows)} basins in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
