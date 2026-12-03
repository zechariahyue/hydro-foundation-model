#!/usr/bin/env python3
"""
Does the memory partition hold beyond a one-day lead?

Every result in the Letter is one-day-ahead. Here TimesFM forecasts seven days from each of
the benchmark's own origins (512-day context, last five years, stride 7) and is scored at
leads 1, 3 and 7 against (a) persistence -- the last observed flow held for k days -- and
(b) the context-fitted AR(2) iterated k steps. Same target points for all three at each lead.

Per-basin NSE -> experiments/results/lead_time_per_basin.csv; summary by whole-window rho_1
quartile (the Letter's bins) -> LEAD_TIME_REPORT.txt.

Usage:  python lead_time_test.py            (forecast + report; needs the GPU for TimesFM)
        python lead_time_test.py --report   (report only, from the saved CSV)
        python lead_time_test.py --store    (forecast again and STORE the per-origin 7-day TimesFM paths as
                                             experiments/results/timesfm_lead_<DS>_perday.npz, keys <bid>__sim
                                             [n_origins x 7] and <bid>__t0 [index of the lead-1 target in the
                                             basin's last-5-year series]; the CSV and report are left untouched.
                                             Consumed by analysis/review4_lead_references.py.)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import run_foundation_models as rfm

RES = Path(__file__).resolve().parents[1] / "results"
DATASETS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
CTX, HMAX, STRIDE, LEADS = 512, 7, 7, (1, 3, 7)
RIDGE = 1e-6
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def ar2_path(ctx, h):
    """AR(2)+intercept fitted by OLS on ctx, iterated h steps."""
    n = len(ctx)
    X = np.column_stack([np.ones(n - 2), ctx[1:n - 1], ctx[0:n - 2]])
    b = np.linalg.solve(X.T @ X + RIDGE * np.eye(3), X.T @ ctx[2:])
    y1, y2, out = ctx[-1], ctx[-2], []
    for _ in range(h):
        y = b[0] + b[1] * y1 + b[2] * y2
        out.append(y); y1, y2 = y, y1
    return out


def forecast(store=False):
    import timesfm
    from tqdm import tqdm
    tfm = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=128, horizon_len=HMAX,
                                       input_patch_len=32, output_patch_len=128),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))
    rows = []
    for ds in DATASETS:
        basins = rfm.load_basin_series(ds, last_years=5)
        stored = {}
        for bid, s in tqdm(basins.items(), desc=ds):
            q = s.values.astype(np.float64)
            starts = list(range(0, len(q) - CTX - HMAX + 1, STRIDE))
            if len(starts) < 30:
                continue
            ctxs = [q[a:a + CTX].astype(np.float32) for a in starts]
            pred = []
            for i in range(0, len(ctxs), 128):
                f, _ = tfm.forecast(ctxs[i:i + 128], freq=[0] * len(ctxs[i:i + 128]))
                pred.extend(np.asarray(x[:HMAX], float) for x in f)
            pred = np.array(pred)
            ar = np.array([ar2_path(q[a:a + CTX], HMAX) for a in starts])
            t0 = np.array(starts) + CTX            # index of the lead-1 target
            if store:
                stored[f"{bid}__sim"] = pred.astype(np.float32); stored[f"{bid}__t0"] = t0.astype(np.int32)
            r = {"dataset": ds, "bid": str(bid), "n_origins": len(starts)}
            for k in LEADS:
                obs = q[t0 + k - 1]
                r[f"nse_tfm_{k}"] = nse(obs, pred[:, k - 1])
                r[f"nse_pers_{k}"] = nse(obs, q[t0 - 1])
                r[f"nse_ar2_{k}"] = nse(obs, ar[:, k - 1])
            rows.append(r)
        if store:
            np.savez_compressed(RES / f"timesfm_lead_{ds}_perday.npz", **stored)
    if store:   # keep the published CSV; write the re-run beside it for the agreement check
        pd.DataFrame(rows).to_csv(RES / "lead_time_per_basin_rerun.csv", index=False)
    else:
        pd.DataFrame(rows).to_csv(RES / "lead_time_per_basin.csv", index=False)


def report():
    lt = pd.read_csv(RES / "lead_time_per_basin.csv", dtype={"bid": str})
    attr = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
    for d in (lt, attr):
        us = d.dataset == "CAMELS-US"
        d.loc[us, "bid"] = d.loc[us, "bid"].astype(str).str.zfill(8)
        la = d.dataset == "LamaH-CE"
        d.loc[la, "bid"] = d.loc[la, "bid"].astype(str).str.replace("ID_", "", regex=False)
    df = attr[["dataset", "bid", "ac1", "nse_timesfm", "nse_persistence"]].merge(lt, on=["dataset", "bid"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    say(f"Basins: {len(df)}")
    say(f"Sanity (lead 1 vs benchmark): median |NSE_TFM diff| = {np.median(np.abs(df.nse_tfm_1 - df.nse_timesfm)):.4f}, "
        f"persistence {np.median(np.abs(df.nse_pers_1 - df.nse_persistence)):.4f}")
    df["q"] = pd.qcut(df.ac1, 4, labels=["Q1 flashiest", "Q2", "Q3", "Q4 damped"])
    out = []
    for k in LEADS:
        say(f"\nLEAD {k} d   {'n':>5s}  NSE pers   AR2    TFM | %TFM>pers %TFM>AR2 %AR2>pers | median PSS(TFM|pers)")
        for b, g in list(df.groupby("q", observed=True)) + [("ALL", df)]:
            t, p, a = g[f"nse_tfm_{k}"], g[f"nse_pers_{k}"], g[f"nse_ar2_{k}"]
            with np.errstate(divide="ignore", invalid="ignore"):
                pss = np.nanmedian(np.where(np.abs(1 - p) < 1e-6, np.nan, 1 - (1 - t) / (1 - p)))
            r = dict(lead=k, bin=str(b), n=len(g), pers=p.median(), ar2=a.median(), tfm=t.median(),
                     tfm_gt_pers=100 * (t > p).mean(), tfm_gt_ar2=100 * (t > a).mean(),
                     ar2_gt_pers=100 * (a > p).mean(), pss_tfm_pers=pss)
            out.append(r)
            say(f"  {r['bin']:13s} {r['n']:5d}  {r['pers']:7.3f} {r['ar2']:6.3f} {r['tfm']:6.3f} | "
                f"{r['tfm_gt_pers']:8.1f} {r['tfm_gt_ar2']:8.1f} {r['ar2_gt_pers']:9.1f} | {r['pss_tfm_pers']:+.3f}")
    pd.DataFrame(out).to_csv(RES / "lead_time_quartiles.csv", index=False)
    (RES / "LEAD_TIME_REPORT.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] wrote {RES / 'LEAD_TIME_REPORT.txt'}")


if __name__ == "__main__":
    # self-check: an exact AR(2) process must be continued exactly
    x = np.zeros(600); x[:2] = [0.3, -0.1]
    for t in range(2, 600):
        x[t] = 0.5 + 0.6 * x[t - 1] + 0.3 * x[t - 2]
    assert np.allclose(ar2_path(x[:593], 7), x[593:600], atol=1e-5)
    if "--store" in sys.argv:
        forecast(store=True)
    else:
        if "--report" not in sys.argv:
            forecast()
        report()
