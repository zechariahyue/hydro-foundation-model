"""TimesFM context-length sweep on IDENTICAL targets, all archives.

The earlier CAMELS-US sweep re-ran the benchmark with a shorter context, which also moves the
first target earlier and so changes the scored set. Here the targets are fixed to the benchmark's
(t = 512, 519, ... of each window) and only the number of past days handed to TimesFM changes:
90, 180, 365, 512. Persistence on the same targets is the reference.

Outputs: context_sweep_per_basin.csv (nse_ctx90/180/365/512, nse_pers, ac1), CONTEXT_SWEEP.txt
Usage (repo root, venv python, GPU): python experiments/models/run_context_sweep.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_foundation_models import load_basin_series, RESULTS_DIR  # noqa: E402

T0, STRIDE, HORIZON = 512, 7, 1
CTXS = [90, 180, 365, 512]
DS = ["CAMELS-US", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND", "CAMELS-BR"]


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def main():
    import timesfm
    tfm = timesfm.TimesFm(
        hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=128, horizon_len=HORIZON,
                                       input_patch_len=32, output_patch_len=128),
        checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))
    rows = []
    for ds in DS:
        basins = load_basin_series(ds, last_years=5)
        t0 = time.time()
        for k, (bid, qs) in enumerate(basins.items()):
            q = qs.values.astype(np.float32)
            if len(q) < T0 + HORIZON:
                continue
            idx = np.arange(T0, len(q), STRIDE)
            q64 = q.astype(np.float64)
            obs, pers = q64[idx], q64[idx - 1]
            r = dict(dataset=ds, basin_id=bid, n=len(idx), ac1=float(pd.Series(q64).autocorr(1)), nse_pers=nse(obs, pers))
            for c in CTXS:
                preds = []
                for i in range(0, len(idx), 256):
                    b = [q[t - c:t] for t in idx[i:i + 256]]
                    f, _ = tfm.forecast(b, freq=[0] * len(b))
                    preds.extend([x[0] for x in f])
                r[f"nse_ctx{c}"] = nse(obs, np.asarray(preds, np.float64))
            rows.append(r)
            if (k + 1) % 200 == 0:
                print(f"  {ds} {k + 1}/{len(basins)}  {time.time() - t0:.0f}s", flush=True)
        print(f"[OK] {ds} in {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "context_sweep_per_basin.csv", index=False)
    L = ["TimesFM context-length sweep on identical seventh-day targets (t >= 512); persistence on the same targets.",
         f"{'archive':11s} {'n':>5s} | " + " ".join(f"{'med ctx' + str(c):>11s}" for c in CTXS) + f" {'med pers':>9s} | " + " ".join(f"{'>pers ctx' + str(c):>12s}" for c in CTXS)]
    for ds, g in list(df.groupby("dataset", sort=False)) + [("ALL", df)]:
        L.append(f"{ds:11s} {len(g):5d} | " + " ".join(f"{g[f'nse_ctx{c}'].median():11.3f}" for c in CTXS) + f" {g.nse_pers.median():9.3f} | "
                 + " ".join(f"{100 * (g[f'nse_ctx{c}'] > g.nse_pers).mean():11.1f}%" for c in CTXS))
    df["q"] = pd.qcut(df.ac1, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    L.append("\nPooled rho1 quartiles, % TimesFM > persistence by context length:")
    for qq in ["Q1", "Q2", "Q3", "Q4"]:
        g = df[df.q == qq]
        L.append(f"  {qq}: " + " ".join(f"ctx{c} {100 * (g[f'nse_ctx{c}'] > g.nse_pers).mean():5.1f}%" for c in CTXS))
    (RESULTS_DIR / "CONTEXT_SWEEP.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
