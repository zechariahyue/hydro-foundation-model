#!/usr/bin/env python3
"""
Rainfall ceiling, measured: discharge-only forecasters against LSTMs that see rainfall,
on identical days.

Brings together, per basin and per forecast day (last five years, stride 1, t >= 512), on the
1,230 CAMELS-US / CAMELS-AUS basins with daily precipitation:
  * TimesFM           -- re-forecast here with rainfall_ceiling_test_v2.forecast and STORED per day
  * persistence, AR(2) fitted to each 512-day context
  * three global LSTMs from models/run_lstm_rainfall_reference.py: univariate, forcings to t-1
    ('lagged'), forcings to t ('sameday' = perfect knowledge of the forecast day's rainfall)
and reports by rho_1 quartile: median NSE, the rain-day/dry-day error ratio (per unit mean
flow, as in v2) and a flow-of-the-day version (log-space error), and how much of TimesFM's
rain-day error each rainfall-informed model removes.

Outputs: experiments/results/timesfm_rainref_<DS>_perday.npz, rainfall_ceiling_v3_per_basin.csv,
RAINFALL_CEILING_V3.txt.   Usage: python rainfall_ceiling_v3.py [--no-forecast]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "models"))
import rainfall_ceiling_test_v2 as v2
from run_ar_baseline import ar_forecast

RES, CTX = v2.RES, v2.CTX
DS = ["CAMELS-US", "CAMELS-AUS"]
MODELS = ["tfm", "pers", "ar2", "uni", "lagged", "sameday"]
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def timesfm_perday(ds, basins):
    f = RES / f"timesfm_rainref_{ds}_perday.npz"
    if f.exists():
        z = np.load(f)
        return {k[:-5]: z[k] for k in z.files if k.endswith("__sim")}
    fc = v2.forecast(basins)                      # {bid: (idx, obs, sim, pers)}
    np.savez_compressed(f, **{f"{b}__sim": r[2] for b, r in fc.items()},
                        **{f"{b}__idx": r[0] for b, r in fc.items()})
    return {b: r[2] for b, r in fc.items()}


def load_lstm(ds):
    z = np.load(RES / f"lstm_rainref_{ds}_perday.npz")
    out = {}
    for k in z.files:
        bid, key = k.rsplit("__", 1)
        out.setdefault(bid, {})[key] = z[k]
    return out


def main(do_forecast=True):
    rows = []
    for ds in DS:
        basins = v2.load_with_precip(ds)
        lstm = load_lstm(ds)
        tfm = timesfm_perday(ds, basins)      # loads the stored per-day forecasts when they exist
        for bid, (q, p) in basins.items():
            if bid not in lstm or bid not in tfm:
                continue
            rec = lstm[bid]
            idx = rec["idx"]
            q64 = q.astype(np.float64)
            obs = q64[idx]
            if len(tfm[bid]) != len(idx) or not np.allclose(rec["obs"], obs):
                print(f"  day mismatch {ds} {bid}: lstm {len(idx)} tfm {len(tfm[bid])}", flush=True)
                continue
            sims = {"tfm": tfm[bid].astype(np.float64), "pers": q64[idx - 1],
                    "ar2": np.array([ar_forecast(q64[t - CTX:t], 2) for t in idx]),
                    "uni": rec["uni"].astype(np.float64), "lagged": rec["lagged"].astype(np.float64),
                    "sameday": rec["sameday"].astype(np.float64)}
            mu = obs.mean()
            P0 = p[idx]
            wet, dry = P0 > 1.0, P0 <= 0.1
            if mu <= 0 or wet.sum() < 40 or dry.sum() < 40:
                continue
            c = 0.01 * mu                             # floor for the log-space (flow-of-the-day) error
            r = {"dataset": ds, "basin_id": bid, "n": len(idx), "ac1": float(pd.Series(q).autocorr(1))}
            for m, s in sims.items():
                e = np.abs(obs - s)
                le = np.abs(np.log((np.maximum(s, 0) + c) / (obs + c)))
                r[f"nse_{m}"] = nse(obs, s)
                r[f"wet_{m}"] = e[wet].mean() / mu
                r[f"dry_{m}"] = e[dry].mean() / mu
                r[f"ratio_{m}"] = r[f"wet_{m}"] / r[f"dry_{m}"] if r[f"dry_{m}"] > 0 else np.nan
                r[f"logratio_{m}"] = le[wet].mean() / le[dry].mean() if le[dry].mean() > 0 else np.nan
                # squared error (what NSE scores): rain-day and dry-day MSE per unit mean flow^2,
                # and the share of the model's total squared error that falls on rain days
                r[f"wmse_{m}"] = (e[wet] ** 2).mean() / mu ** 2
                r[f"dmse_{m}"] = (e[dry] ** 2).mean() / mu ** 2
                r[f"wetshare_{m}"] = (e[wet] ** 2).sum() / (e ** 2).sum()
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "rainfall_ceiling_v3_per_basin.csv", index=False)
    say(f"Basins with all six forecasters on identical days: {len(df)} "
        f"({df.groupby('dataset').size().to_dict()})")

    qs = df.ac1.quantile([0.25, 0.5, 0.75]).values
    df["q"] = pd.cut(df.ac1, [-np.inf, *qs, np.inf], labels=["Q1 flashy", "Q2", "Q3", "Q4 damped"])
    groups = list(df.groupby("q", observed=True)) + [("ALL", df)]
    hdr = f"{'bin':10s} {'n':>4s} | " + " ".join(f"{m:>8s}" for m in MODELS)
    for title, key in (("MEDIAN NSE (stride 1, last five years)", "nse"),
                       ("RAIN-DAY / DRY-DAY |error| RATIO, per unit mean flow (median of per-basin ratios)", "ratio"),
                       ("RAIN-DAY / DRY-DAY RATIO of LOG-SPACE error (flow-of-the-day normalisation)", "logratio"),
                       ("RAIN-DAY |error| per unit mean flow (median)", "wet"),
                       ("DRY-DAY |error| per unit mean flow (median)", "dry")):
        say(f"\n{title}"); say(hdr)
        for b, g in groups:
            say(f"{str(b):10s} {len(g):4d} | " + " ".join(f"{g[f'{key}_{m}'].median():8.3f}" for m in MODELS))

    for title, key in (("RAIN-DAY MEAN SQUARED error / mean flow^2 (median)", "wmse"),
                       ("DRY-DAY MEAN SQUARED error / mean flow^2 (median)", "dmse"),
                       ("SHARE OF EACH MODEL'S TOTAL SQUARED ERROR THAT FALLS ON RAIN DAYS (median)", "wetshare")):
        say(f"\n{title}"); say(hdr)
        for b, g in groups:
            say(f"{str(b):10s} {len(g):4d} | " + " ".join(f"{g[f'{key}_{m}'].median():8.3f}" for m in MODELS))
    say("\nShare of TimesFM's rain-day SQUARED error removed (median of per-basin 1 - wmse_m/wmse_tfm)")
    say(f"{'bin':10s} | " + " ".join(f"{m:>8s}" for m in MODELS[1:]))
    for b, g in groups:
        say(f"{str(b):10s} | " + " ".join(f"{(1 - g[f'wmse_{m}'] / g['wmse_tfm']).median():8.1%}" for m in MODELS[1:]))
    say("\nShare of TimesFM's rain-day error removed by each model (median of per-basin 1 - wet_m/wet_tfm)")
    say(f"{'bin':10s} | " + " ".join(f"{m:>8s}" for m in MODELS[1:]))
    for b, g in groups:
        say(f"{str(b):10s} | " + " ".join(f"{(1 - g[f'wet_{m}'] / g['wet_tfm']).median():8.1%}" for m in MODELS[1:]))
    say("\nShare of TimesFM's dry-day error removed (median of per-basin 1 - dry_m/dry_tfm)")
    for b, g in groups:
        say(f"{str(b):10s} | " + " ".join(f"{(1 - g[f'dry_{m}'] / g['dry_tfm']).median():8.1%}" for m in MODELS[1:]))

    say("\nPaired NSE comparisons (median difference; % basins where first is higher)")
    for a_, b_ in (("sameday", "tfm"), ("lagged", "tfm"), ("uni", "tfm"), ("sameday", "uni"), ("lagged", "uni")):
        d = df[f"nse_{a_}"] - df[f"nse_{b_}"]
        say(f"  {a_:8s} - {b_:4s}: {d.median():+.3f}; higher in {100 * (d > 0).mean():.1f}% "
            f"(Wilcoxon p={stats.wilcoxon(d).pvalue:.1e})")
    say("\nSpearman(rho_1, rain/dry ratio): " + ", ".join(
        f"{m} {stats.spearmanr(df.ac1, df[f'ratio_{m}'], nan_policy='omit')[0]:+.2f}" for m in MODELS))
    (RES / "RAINFALL_CEILING_V3.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] wrote {RES / 'RAINFALL_CEILING_V3.txt'}")


if __name__ == "__main__":
    main(do_forecast="--no-forecast" not in sys.argv)
