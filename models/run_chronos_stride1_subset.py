"""Chronos (20 samples) scored on EVERY day for a stratified subset of the benchmark basins.

The benchmark scores every seventh day; TimesFM, persistence and AR(2) were re-scored on every
day (run_timesfm_stride1.py) but Chronos at twenty samples costs ~80 GPU-hours for all 6,569
basins. This script does it for a stratified subset: N_PER_Q basins per within-archive rho_1
quartile per archive (seeded), same loader, checkpoint, context and sampling as the benchmark,
every target t >= 512. Per-day mean forecasts are stored so the seven offsets can be rescored.

Outputs (experiments/results/):
  chronos_s1_subset_<DS>_perday.npz   <bid>__sim (per-day mean of 20 samples), <bid>__idx
  chronos_stride1_subset.csv          per basin: ac1, quartile, nse_chr_s1, nse_chr_s7 (offset 0),
                                      nse_chr_csv (shipped seventh-day value, different sample draw)
Usage (repo root, venv python, GPU): python experiments/models/run_chronos_stride1_subset.py [--n_per_q 25]
         [--seed S] [--out_suffix _tag]
  --seed       torch seed for the Chronos sampling draw. The original run (2026-11-21) set NO torch seed,
               so the default (None) keeps that behaviour; the basin selection uses its own fixed seed
               (SEED) and is the same 600 basins whatever --seed is.
  --out_suffix appended to the per-day npz and CSV names (e.g. _seed2) so a re-draw does not overwrite
               the original outputs.
"""
import os
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_foundation_models import load_basin_series, RESULTS_DIR, DEVICE  # noqa: E402

CTX, HORIZON, NS, BATCH, SEED = 512, 1, 20, 8, 20261121   # batch 32 x 20 samples filled the 32 GB card and starved everything else
DS = ["CAMELS-US", "CAMELS-AUS", "CAMELS-IND", "CAMELS-CL", "LamaH-CE", "CAMELS-BR"]


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_q", type=int, default=25)
    ap.add_argument("--seed", type=int, default=None, help="torch seed for the sampling draw (default: unseeded, as the original run)")
    ap.add_argument("--out_suffix", default="", help="suffix for the output file names (default: none)")
    a = ap.parse_args()
    if a.seed is not None:
        torch.manual_seed(a.seed)
    per = pd.read_csv(RESULTS_DIR / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_csv", "pers_csv"])
    rng = np.random.default_rng(SEED)
    pick = []
    for ds in DS:
        g = per[per.dataset == ds].copy()
        g["q_arch"] = pd.qcut(g.ac1, 4, labels=["Q1", "Q2", "Q3", "Q4"])
        for q in ["Q1", "Q2", "Q3", "Q4"]:
            ids = g.loc[g.q_arch == q, "basin_id"].values
            pick.extend((ds, b, q) for b in rng.choice(ids, size=min(a.n_per_q, len(ids)), replace=False))
    pick = pd.DataFrame(pick, columns=["dataset", "basin_id", "q_arch"])
    pick.to_csv(RESULTS_DIR / f"chronos_stride1_subset_basins{a.out_suffix}.csv", index=False)
    print(f"subset: {len(pick)} basins", flush=True)

    from chronos import ChronosPipeline
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-large", device_map=DEVICE, torch_dtype=torch.float32)
    out_csv = RESULTS_DIR / f"chronos_stride1_subset{a.out_suffix}.csv"
    rows = []
    for ds in DS:
        want = pick[pick.dataset == ds].set_index("basin_id")
        shipped = pd.read_csv(RESULTS_DIR / f"chronos_zero_shot_{ds}_l5s7.csv", dtype={"basin_id": str}).set_index("basin_id")["NSE"]
        basins = load_basin_series(ds, last_years=5)
        t0 = time.time()
        sims = {}
        for k, bid in enumerate(want.index):
            if bid not in basins:
                continue
            q = basins[bid].values.astype(np.float32)
            if len(q) < CTX + HORIZON:
                continue
            starts = np.arange(0, len(q) - CTX - HORIZON + 1)
            idx = starts + CTX
            preds = []
            for i in range(0, len(starts), BATCH):
                ctxs = [torch.tensor(q[s:s + CTX]) for s in starts[i:i + BATCH]]
                f = pipe.predict(ctxs, prediction_length=HORIZON, num_samples=NS)   # (B, NS, 1)
                preds.append(f.numpy()[:, :, 0].mean(axis=1))
            sim = np.concatenate(preds).astype(np.float32)
            torch.cuda.empty_cache()
            q64 = q.astype(np.float64)
            obs, pers, s64 = q64[idx], q64[idx - 1], sim.astype(np.float64)
            sims[f"{bid}__sim"] = sim
            sims[f"{bid}__idx"] = idx
            rows.append(dict(dataset=ds, basin_id=bid, q_arch=want.loc[bid, "q_arch"], n_s1=len(idx),
                             nse_chr_s1=nse(obs, s64), nse_chr_s7=nse(obs[::7], s64[::7]),
                             nse_pers_s1=nse(obs, pers), nse_pers_s7=nse(obs[::7], pers[::7]),
                             nse_chr_csv=float(shipped.get(bid, np.nan))))
            pd.DataFrame(rows).to_csv(out_csv, index=False)      # checkpoint after every basin
            print(f"  {ds} {k + 1}/{len(want)}  {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(RESULTS_DIR / f"chronos_s1_subset_{ds}{a.out_suffix}_perday.npz", **sims)
        print(f"[OK] {ds}: {len(sims) // 2} basins in {time.time() - t0:.0f}s", flush=True)
    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
