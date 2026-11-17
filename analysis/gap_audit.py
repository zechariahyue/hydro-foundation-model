#!/usr/bin/env python3
"""
How many 'one-day-ahead' targets are really one day ahead?

The loader drops missing discharge values before windows are cut, so a target at sequence
position t and its predecessor at t-1 can be more than one calendar day apart, and a 512-value
context can span more than 512 days. This audit counts, per archive, on the benchmark's own
stride-7 target points: the share of targets whose predecessor is not the previous calendar day,
and the share of contexts containing any gap. CAMELS-BR cannot be audited this way (its stored
index is degenerate) and is reported as such.
Writes experiments/results/GAP_AUDIT.txt.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import run_foundation_models as rfm

RES = Path(__file__).resolve().parents[1] / "results"
CTX, STRIDE = 512, 7
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


say(f"{'archive':11s} {'basins':>6s} {'targets':>8s} {'target gap>1d':>14s} {'context has gap':>16s} {'basins w/ any gap':>18s}")
tot_t = tot_bad = 0
for ds in ["CAMELS-US", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND", "CAMELS-BR"]:
    nb = nt = bad = ctxgap = basins_gap = 0
    for bid, s in rfm.load_basin_series(ds, last_years=5).items():
        if len(s) < CTX + 1:
            continue
        idx = s.index
        try:
            days = (idx[1:] - idx[:-1]).days.to_numpy()
        except Exception:
            continue
        if ds == "CAMELS-BR" or (pd.Series(idx).dt.normalize().nunique() < 0.5 * len(idx)):
            continue
        nb += 1
        gap_before = np.concatenate([[1], days]) != 1          # position i: gap between i-1 and i
        t = np.arange(CTX, len(s), STRIDE)
        nt += len(t); bad += int(gap_before[t].sum())
        cum = np.cumsum(gap_before)
        ctxgap += int(((cum[t] - cum[t - CTX]) > 0).sum())     # any gap inside (t-512, t]
        basins_gap += int(gap_before.any())
    if nb == 0:
        say(f"{ds:11s} {'--':>6s}   not auditable: stored date index is degenerate (positional window)")
        continue
    tot_t += nt; tot_bad += bad
    say(f"{ds:11s} {nb:6d} {nt:8d} {100 * bad / nt:13.2f}% {100 * ctxgap / nt:15.1f}% {100 * basins_gap / nb:17.1f}%")
say(f"\nAll auditable archives: {tot_bad} of {tot_t} targets ({100 * tot_bad / tot_t:.2f}%) have a predecessor that is not the previous calendar day.")
(RES / "GAP_AUDIT.txt").write_text("\n".join(lines), encoding="utf-8")
