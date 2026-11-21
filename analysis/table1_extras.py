#!/usr/bin/env python3
"""
Numbers quoted in the Letter that no other script writes down:
  * AR(2) median NSE per archive with a 10,000-resample bootstrap CI (Table 1, AR(2) column)
  * the TimesFM-vs-global-LSTM gap on the basins common to both ("within 0.01-0.06 NSE")
  * Chronos vs TimesFM and Chronos vs AR(2) win rates by rho_1 quartile (SI S11)
Writes experiments/results/TABLE1_EXTRAS.txt.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
lines = []


def say(s=""):
    print(s); lines.append(s)


attr = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
ar = pd.concat([pd.read_csv(RES / f"ar2_zero_shot_{d}_l5s7.csv", dtype={"basin_id": str})[["basin_id", "dataset", "NSE"]]
                for d in DS]).rename(columns={"basin_id": "bid", "NSE": "nse_ar2"})
for d_ in (attr, ar):
    us = d_.dataset == "CAMELS-US"
    d_.loc[us, "bid"] = d_.loc[us, "bid"].astype(str).str.zfill(8)
    la = d_.dataset == "LamaH-CE"
    d_.loc[la, "bid"] = d_.loc[la, "bid"].astype(str).str.replace("ID_", "", regex=False)
    au = d_.dataset == "CAMELS-AUS"          # "003303A" in the result CSVs, "3303A" in basin_attributes.csv
    d_.loc[au, "bid"] = d_.loc[au, "bid"].astype(str).str.lstrip("0")
df = attr.merge(ar, on=["dataset", "bid"], how="left").replace([np.inf, -np.inf], np.nan)
ev = df.dropna(subset=["nse_timesfm", "nse_chronos", "nse_patchtst", "nse_persistence"])
say(f"Evaluated basins: {len(ev)}  {ev.groupby('dataset').size().to_dict()}")

rng = np.random.default_rng(0)
say("\nAR(2) median NSE [95% bootstrap CI], and the LSTM - TimesFM gap on common basins")
for d in DS:
    g = ev[ev.dataset == d]
    a = g.nse_ar2.dropna().values
    bs = np.median(rng.choice(a, (10000, len(a))), axis=1)
    c = g.dropna(subset=["nse_lstm"])
    say(f"  {d:11s} AR2 n={len(a):4d} {np.median(a):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]"
        f" | common n={len(c):4d}: LSTM {c.nse_lstm.median():.3f}  TimesFM {c.nse_timesfm.median():.3f}"
        f"  gap {c.nse_lstm.median() - c.nse_timesfm.median():+.3f}")

say("\nChronos win rates by rho_1 quartile")
q = pd.qcut(ev.ac1, 4, labels=[1, 2, 3, 4])
for k in (1, 2, 3, 4):
    g = ev[q == k]
    say(f"  Q{k} n={len(g)}: Chronos>TimesFM {100 * (g.nse_chronos > g.nse_timesfm).mean():.1f}%"
        f"   Chronos>AR(2) {100 * (g.nse_chronos > g.nse_ar2).mean():.1f}%")
(RES / "TABLE1_EXTRAS.txt").write_text("\n".join(lines), encoding="utf-8")
