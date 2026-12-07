"""Stride-1 re-score of TimesFM with a CAUSAL EXTERNAL NORMALISATION of every context (review #6).

TimesFM-1.0-200m normalises each context by the mean and std of its FIRST 32-value patch and
replaces a std below 1e-6 by 1.0, so a context that opens with 32 constant values (typically
zero flow) is forecast in the archive's native unit instead of unit-free (REVIEW4_SCALE_CHECK.txt:
4.2 % of seventh-day contexts; CAMELS-IND 21.6 %, CAMELS-AUS 15.1 %). This script is
run_timesfm_stride1.py with ONE change: each 512-observation context c is divided by
    s = std(c)            if std(c) > 0
      = |mean(c)|         if std(c) == 0 and mean(c) > 0
      = 1                 otherwise
before the forecast and the forecast is multiplied by s. Whenever the first patch has a positive
std, TimesFM's own (x - mu) / sigma is scale-free and the forecast is unchanged to float32
rounding; only the fallback contexts change (they become unit-free). Same loader, checkpoint,
hparams, context, horizon, stride and batching as run_timesfm_stride1.py.
Matmul precision is left as the package sets it (TF32), the setting that reproduces the stored
run bit for bit, so unflagged forecasts agree with the original to TF32 rounding (median 1e-6
relative, tail up to ~1e-2 where the forecast is small against the first-patch mean; NSE unchanged
to 1e-6), and the comparison in review6_timesfm_scaled.py isolates the fallback contexts.

Per target a flag byte records bit0 = the ORIGINAL first patch is constant (std < 1e-6 computed
with TimesFM's float32 formula sqrt(E[x^2] - E[x]^2)), bit1 = the SCALED first patch is constant.

Outputs (experiments/results/):
  timesfm_s1scaled_<DS>_perday.npz   <bid>__sim (float32 per-day forecast), <bid>__idx, <bid>__flag (uint8)
  timesfm_stride1_scaled_<DS>.csv    basin_id, dataset, n_s1, nse_tfm_scaled_s1, nse_pers_s1,
                                     n_flag_orig, n_flag_scaled
Usage (repo root, venv python, GPU):
  python experiments/models/run_timesfm_stride1_scaled.py              # all six archives (skips existing CSVs)
  python experiments/models/run_timesfm_stride1_scaled.py --selfcheck  # one unflagged CAMELS-US basin vs timesfm_s1_<DS>_perday.npz
"""
import os
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from run_foundation_models import load_basin_series, RESULTS_DIR  # noqa: E402

CTX, HORIZON, PATCH, TOL = 512, 1, 32, 1e-6
DS = ["CAMELS-US", "CAMELS-AUS", "CAMELS-IND", "CAMELS-CL", "LamaH-CE", "CAMELS-BR"]


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def patch_std_f32(w):
    """TimesFM's first-patch std: float32, sqrt(max(E[x^2] - E[x]^2, 0)), over the first 32 values. w: (n, >=32)."""
    p = w[:, :PATCH].astype(np.float32)
    m = p.sum(1, dtype=np.float32) / np.float32(PATCH)
    v = (p * p).sum(1, dtype=np.float32) / np.float32(PATCH) - m * m
    return np.sqrt(np.maximum(v, np.float32(0)))


def scale_of(w):
    """s per context (float32 contexts, rows of w): std if > 0, else |mean| if > 0, else 1."""
    sd = w.std(1).astype(np.float32)
    mu = w.mean(1).astype(np.float32)
    return np.where(sd > 0, sd, np.where(mu > 0, np.abs(mu), np.float32(1))).astype(np.float32)


def forecast_basin(tfm, q):
    """Scaled per-day forecasts for one basin. Returns sim (float32), idx, flag (uint8)."""
    starts = np.arange(0, len(q) - CTX - HORIZON + 1)                   # stride 1
    idx = starts + CTX
    W = np.lib.stride_tricks.sliding_window_view(q, CTX)[starts]        # (n, 512) float32 views
    s = scale_of(W)
    flag = (patch_std_f32(W) < TOL).astype(np.uint8)                    # bit0: original first patch constant
    preds = []
    for i in range(0, len(starts), 256):
        b = [(W[j] / s[j]).astype(np.float32) for j in range(i, min(i + 256, len(starts)))]
        flag[i:i + len(b)] |= (patch_std_f32(np.stack(b)) < TOL).astype(np.uint8) << 1   # bit1: scaled patch constant
        f, _ = tfm.forecast(b, freq=[0] * len(b))
        preds.extend(np.asarray([x[0] for x in f], np.float32) * s[i:i + len(b)])
    return np.asarray(preds, np.float32), idx, flag


def load_model():
    import timesfm
    return timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=128,
                                       horizon_len=HORIZON, input_patch_len=32,
                                       output_patch_len=128),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"),
    )


def selfcheck(ds="CAMELS-US"):
    """Scaled forecasts on the first basin with no flagged context must equal the stored original per-day forecasts."""
    ref = np.load(RESULTS_DIR / f"timesfm_s1_{ds}_perday.npz")
    basins = load_basin_series(ds, last_years=5)
    tfm = load_model()
    done = 0
    for bid, qs in basins.items():
        q = qs.values.astype(np.float32)
        if len(q) < CTX + HORIZON or f"{bid}__sim" not in ref:
            continue
        W = np.lib.stride_tricks.sliding_window_view(q, CTX)[: len(q) - CTX - HORIZON + 1]
        nflag = int((patch_std_f32(W) < TOL).sum())
        if done == 0 and nflag > 0:
            continue                                                   # first: an unflagged basin
        if done == 1 and nflag == 0:
            continue                                                   # second: a flagged basin, for contrast
        sim, idx, flag = forecast_basin(tfm, q)
        r = ref[f"{bid}__sim"].astype(np.float64)
        assert np.array_equal(idx, ref[f"{bid}__idx"])
        d = np.abs(sim.astype(np.float64) - r)
        rel = d / np.maximum(np.abs(r), 1e-6)
        unfl = flag == 0
        print(f"[selfcheck] {ds} {bid}: n={len(idx)} flagged_orig={int((flag & 1).sum())} flagged_scaled={int((flag >> 1).sum())}", flush=True)
        print(f"  unflagged contexts (n={int(unfl.sum())}): max |diff| {d[unfl].max():.3e}, max rel diff {rel[unfl].max():.3e}, "
              f"median rel diff {np.median(rel[unfl]):.3e}", flush=True)
        if (~unfl).any():
            print(f"  flagged contexts   (n={int((~unfl).sum())}): max |diff| {d[~unfl].max():.3e}, median rel diff {np.median(rel[~unfl]):.3e}, "
                  f"max rel diff {rel[~unfl].max():.3e}", flush=True)
        if done == 0:
            # TimesFM runs its matmuls in TF32 (torch.backends.cuda.matmul.allow_tf32 is True after loading; the stored
            # run is reproduced bit for bit with it on). A float32-rounding change of the normalised input therefore
            # moves a forecast by up to ~1e-3 relative in normalised units, and the de-normalisation (mu + sigma * y)
            # amplifies that where the forecast is small against the first-patch mean. With TF32 off the scaled and
            # unscaled forecasts agree to 5e-5 relative (checked 2026-12-06). Pass = median at float32 level and no
            # material NSE change.
            o = ref[f"{bid}__idx"]
            q64 = q.astype(np.float64)
            dn = abs(nse(q64[o], sim.astype(np.float64)) - nse(q64[o], r))
            ok = np.median(rel[unfl]) < 1e-5 and dn < 1e-4
            print(f"  |dNSE| = {dn:.2e}; RESULT: {'PASS' if ok else 'FAIL'} (median rel diff < 1e-5 and |dNSE| < 1e-4 on an unflagged basin; "
                  f"the tail of the relative differences is TF32 matmul noise, see comment)", flush=True)
            if not ok:
                sys.exit(1)
        done += 1
        if done == 2:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=DS)
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
        return
    tfm = load_model()
    for ds in a.datasets:
        out_csv = RESULTS_DIR / f"timesfm_stride1_scaled_{ds}.csv"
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
            sim, idx, flag = forecast_basin(tfm, q)
            q64 = q.astype(np.float64)
            obs, pers = q64[idx], q64[idx - 1]
            sims[f"{bid}__sim"], sims[f"{bid}__idx"], sims[f"{bid}__flag"] = sim, idx, flag
            rows.append(dict(basin_id=bid, dataset=ds, n_s1=len(idx),
                             nse_tfm_scaled_s1=nse(obs, sim.astype(np.float64)), nse_pers_s1=nse(obs, pers),
                             n_flag_orig=int((flag & 1).sum()), n_flag_scaled=int((flag >> 1).sum())))
            if (k + 1) % 100 == 0:
                print(f"  {ds} {k + 1}/{len(basins)}  {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(RESULTS_DIR / f"timesfm_s1scaled_{ds}_perday.npz", **sims)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[OK] {ds}: {len(rows)} basins in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
