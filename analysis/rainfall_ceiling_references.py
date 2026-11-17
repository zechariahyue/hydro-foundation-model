#!/usr/bin/env python3
"""
Reference values for the rain-day / dry-day error ratio.

rainfall_ceiling_test_v2.py reports that TimesFM's absolute residual is ~6.5x larger on rain
days than dry days. On its own that ratio is not diagnostic: flow is more variable on rain
days for ANY forecaster. This script computes the same ratio, on the same basins and the same
stride-1 forecast days, for the two discharge-only references that need no GPU -- lag-1
persistence and the context-fitted AR(2) -- so the foundation-model ratio can be read against
them. Joined per basin with rainfall_ceiling_v2_per_basin.csv (TimesFM).
Writes experiments/results/RAINFALL_CEILING_REFERENCES.txt and
rainfall_ceiling_references_per_basin.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "models"))
import rainfall_ceiling_test_v2 as v2  # same loader, thresholds and window
from run_ar_baseline import ar_forecast

RES = v2.RES
CTX = v2.CTX
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def ratios(ds):
    rows = []
    for bid, (q, p) in v2.load_with_precip(ds).items():
        idx = np.arange(CTX, len(q))
        if len(idx) < 300:
            continue
        q64 = q.astype(np.float64)
        obs, pers = q64[idx], q64[idx - 1]
        ar2 = np.array([ar_forecast(q64[t - CTX:t], 2) for t in idx])
        mu = obs.mean()
        P0 = p[idx]
        wet, dry = P0 > 1.0, P0 <= 0.1
        if mu <= 0 or wet.sum() < 40 or dry.sum() < 40:
            continue
        r = {"dataset": ds, "basin_id": bid}
        for name, sim in (("pers", pers), ("ar2", ar2)):
            e = np.abs(obs - sim)
            r[f"err_wet_{name}"] = float(e[wet].mean() / mu)
            r[f"err_dry_{name}"] = float(e[dry].mean() / mu)
            r[f"wet_dry_{name}"] = r[f"err_wet_{name}"] / r[f"err_dry_{name}"] if r[f"err_dry_{name}"] > 0 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ref = pd.concat([ratios("CAMELS-US"), ratios("CAMELS-AUS")], ignore_index=True)
    tfm = pd.read_csv(RES / "rainfall_ceiling_v2_per_basin.csv", dtype={"basin_id": str})
    df = tfm.merge(ref, on=["dataset", "basin_id"], how="inner").replace([np.inf, -np.inf], np.nan)
    df.to_csv(RES / "rainfall_ceiling_references_per_basin.csv", index=False)
    say(f"Basins: {len(df)} (TimesFM v2 file {len(tfm)}, references {len(ref)})")

    say("\nMedian per-basin rain-day / dry-day |error| ratio (same basins, same days)")
    for name, col in (("TimesFM", "wet_dry"), ("persistence", "wet_dry_pers"), ("AR(2)", "wet_dry_ar2")):
        d = df[col].dropna()
        say(f"  {name:12s} {d.median():5.2f}x   wet>dry in {100*(d > 1).mean():.1f}% of basins   "
            f"Spearman(rho_1, ratio) = {stats.spearmanr(df.ac1, df[col], nan_policy='omit')[0]:+.3f}")

    say("\nBy rho_1 quartile: ratio, and TimesFM's error relative to each reference on rain / dry days")
    qs = df.ac1.quantile([0.25, 0.5, 0.75]).values
    df["q"] = pd.cut(df.ac1, [-np.inf, *qs, np.inf], labels=["Q1 flashy", "Q2", "Q3", "Q4 damped"])
    say(f"{'bin':10s} {'n':>4s} | ratio TFM  pers   AR2 | TFM/pers wet  dry | TFM/AR2 wet  dry")
    for b, g in list(df.groupby("q", observed=True)) + [("ALL", df)]:
        say(f"{str(b):10s} {len(g):4d} | {g.wet_dry.median():8.2f} {g.wet_dry_pers.median():5.2f} {g.wet_dry_ar2.median():5.2f} | "
            f"{(g.err_wet / g.err_wet_pers).median():11.3f} {(g.err_dry / g.err_dry_pers).median():5.3f} | "
            f"{(g.err_wet / g.err_wet_ar2).median():10.3f} {(g.err_dry / g.err_dry_ar2).median():5.3f}")

    for name, col in (("persistence", "wet_dry_pers"), ("AR(2)", "wet_dry_ar2")):
        d = df.dropna(subset=["wet_dry", col])
        w = stats.wilcoxon(d.wet_dry, d[col])
        say(f"\nPaired TimesFM ratio vs {name} ratio: median difference {np.median(d.wet_dry - d[col]):+.2f}, "
            f"TimesFM ratio larger in {100*(d.wet_dry > d[col]).mean():.1f}% of basins, Wilcoxon p={w.pvalue:.1e}")

    (RES / "RAINFALL_CEILING_REFERENCES.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] wrote {RES / 'RAINFALL_CEILING_REFERENCES.txt'}")
