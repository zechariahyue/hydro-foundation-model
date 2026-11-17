#!/usr/bin/env python3
"""
Is TimesFM's loss to persistence in damped basins just a level (volume) bias?

TimesFM under-predicts volume (PBIAS -5 to -20 %). Where persistence already reaches NSE ~0.97
a small level bias would be enough to lose to it, so the "harm where memory is strong" half of
the regime partition could be a calibration defect of one checkpoint rather than anything about
memory. Test: re-run TimesFM on the benchmark's own points (512-day context, last five years,
stride 7, one day ahead), estimate a level correction on the FIRST half of each basin's scored
points and apply it to the SECOND half (causal: a forecaster would have those past forecasts).
Two corrections: multiplicative (volume ratio) and additive (mean error). Also reports how much
of TimesFM's mean squared error is mean bias at all.

Outputs: experiments/results/bias_correction_per_basin.csv, BIAS_CORRECTION_REPORT.txt
Usage: python bias_correction_test.py [--report]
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
CTX, STRIDE = 512, 7
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def forecast():
    import timesfm
    from tqdm import tqdm
    tfm = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=128, horizon_len=1,
                                       input_patch_len=32, output_patch_len=128),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))
    rows = []
    for ds in DATASETS:
        for bid, s in tqdm(rfm.load_basin_series(ds, last_years=5).items(), desc=ds):
            q = s.values.astype(np.float64)
            starts = list(range(0, len(q) - CTX, STRIDE))
            if len(starts) < 60:          # need >= 30 points in each half
                continue
            ctxs = [q[a:a + CTX].astype(np.float32) for a in starts]
            pred = []
            for i in range(0, len(ctxs), 128):
                f, _ = tfm.forecast(ctxs[i:i + 128], freq=[0] * len(ctxs[i:i + 128]))
                pred.extend(float(x[0]) for x in f)
            pred = np.array(pred)
            t = np.array(starts) + CTX
            obs, pers = q[t], q[t - 1]
            h = len(obs) // 2
            e = obs - pred
            scale = obs[:h].sum() / pred[:h].sum() if pred[:h].sum() > 0 else np.nan
            shift = e[:h].mean()
            o2 = obs[h:]
            rows.append({
                "dataset": ds, "bid": str(bid), "n": len(obs),
                "nse_tfm_full": nse(obs, pred), "nse_pers_full": nse(obs, pers),
                "pbias_tfm": 100 * (pred.sum() - obs.sum()) / obs.sum() if obs.sum() > 0 else np.nan,
                "bias_share_mse": e.mean() ** 2 / (e ** 2).mean() if (e ** 2).mean() > 0 else np.nan,
                "nse_pers_h2": nse(o2, pers[h:]),
                "nse_tfm_h2": nse(o2, pred[h:]),
                "nse_tfm_mult_h2": nse(o2, pred[h:] * scale) if np.isfinite(scale) else np.nan,
                "nse_tfm_add_h2": nse(o2, pred[h:] + shift),
            })
    pd.DataFrame(rows).to_csv(RES / "bias_correction_per_basin.csv", index=False)


def report():
    d = pd.read_csv(RES / "bias_correction_per_basin.csv", dtype={"bid": str})
    attr = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
    for x in (d, attr):
        us = x.dataset == "CAMELS-US"
        x.loc[us, "bid"] = x.loc[us, "bid"].astype(str).str.zfill(8)
        la = x.dataset == "LamaH-CE"
        x.loc[la, "bid"] = x.loc[la, "bid"].astype(str).str.replace("ID_", "", regex=False)
    df = attr[["dataset", "bid", "ac1", "nse_timesfm", "nse_persistence"]].merge(d, on=["dataset", "bid"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    say(f"Basins: {len(df)}")
    say(f"Sanity vs benchmark: median |NSE_TFM diff| = {np.median(np.abs(df.nse_tfm_full - df.nse_timesfm)):.4f}")
    df["q"] = pd.qcut(df.ac1, 4, labels=["Q1 flashiest", "Q2", "Q3", "Q4 damped"])
    say("\nSECOND-HALF sign test: % basins beating persistence (correction estimated on the first half)")
    say(f"{'bin':13s} {'n':>5s} {'PBIAS%':>7s} {'bias share of MSE':>18s} | {'raw':>6s} {'x volume':>9s} {'+ shift':>8s} | median NSE pers / raw / x volume")
    out = []
    for b, g in list(df.groupby("q", observed=True)) + [("ALL", df)]:
        r = dict(bin=str(b), n=len(g), pbias=g.pbias_tfm.median(), bias_share=g.bias_share_mse.median(),
                 raw=100 * (g.nse_tfm_h2 > g.nse_pers_h2).mean(),
                 mult=100 * (g.nse_tfm_mult_h2 > g.nse_pers_h2).mean(),
                 add=100 * (g.nse_tfm_add_h2 > g.nse_pers_h2).mean(),
                 nse_pers=g.nse_pers_h2.median(), nse_raw=g.nse_tfm_h2.median(), nse_mult=g.nse_tfm_mult_h2.median())
        out.append(r)
        say(f"{r['bin']:13s} {r['n']:5d} {r['pbias']:7.1f} {r['bias_share']:18.3f} | {r['raw']:6.1f} {r['mult']:9.1f} {r['add']:8.1f} | "
            f"{r['nse_pers']:.3f} / {r['nse_raw']:.3f} / {r['nse_mult']:.3f}")
    pd.DataFrame(out).to_csv(RES / "bias_correction_quartiles.csv", index=False)
    (RES / "BIAS_CORRECTION_REPORT.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] wrote {RES / 'BIAS_CORRECTION_REPORT.txt'}")


if __name__ == "__main__":
    if "--report" not in sys.argv:
        forecast()
    report()
