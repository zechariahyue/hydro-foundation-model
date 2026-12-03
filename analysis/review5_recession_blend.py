"""Review-5 optional experiment: does averaging TimesFM with a recession reference beat averaging it with persistence?

Every-day targets (timesfm_s1_<DS>_perday.npz), the same 6,569 basins and R1/R2/R3 forecasts as
review4_recession_baseline.py (imported). For each basin: NSE of the 50/50 blends
  B_pers = 0.5 TFM + 0.5 Q_{t-1}      B_R1 = 0.5 TFM + 0.5 R1      B_R3 = 0.5 TFM + 0.5 R3
  B_AR2  = 0.5 TFM + 0.5 AR(2)        B_3  = (TFM + Q_{t-1} + R3) / 3
plus the single forecasters, by pooled rho_1 quartile (Q1 flashiest) and overall: median NSE, paired
median dNSE and share of basins where each blend beats B_pers and beats persistence; basin-bootstrap
95 % CI (B = 2,000) on the pooled paired median difference B_R3 - B_pers.
Outputs: results/REVIEW5_RECESSION_BLEND.txt, results/review5_recession_blend_per_basin.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import review4_recession_baseline as rb  # noqa: E402

RES = rb.RES
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def main():
    rb.selfcheck()
    per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
    per = per.dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"]).set_index(["dataset", "basin_id"])
    rows = []
    for ds in rb.DS:
        z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
        basins = rb.load_basin_series(ds, last_years=5)
        n_ds = 0
        for bid, qs in basins.items():
            if (ds, bid) not in per.index or f"{bid}__sim" not in z.files:
                continue
            q = qs.values.astype(np.float32).astype(np.float64)
            idx = z[f"{bid}__idx"]
            sim = z[f"{bid}__sim"].astype(np.float64)
            obs, pers = q[idx], q[idx - 1]
            ar2 = rb.ar2_all(q, idx)
            r1, r2, r3, k, ok = rb.recession_all(q, idx)
            fc = dict(tfm=sim, pers=pers, ar2=ar2, r1=r1, r3=r3,
                      b_pers=0.5 * sim + 0.5 * pers, b_r1=0.5 * sim + 0.5 * r1, b_r3=0.5 * sim + 0.5 * r3,
                      b_ar2=0.5 * sim + 0.5 * ar2, b_3=(sim + pers + r3) / 3.0)
            r = dict(dataset=ds, basin_id=bid, ac1=per.loc[(ds, bid), "ac1"], q=per.loc[(ds, bid), "q"], n_s1=len(idx))
            for m, f in fc.items():
                r[f"nse_{m}"] = rb.nse(obs, f)
            rows.append(r); n_ds += 1
        say(f"{ds}: {n_ds} basins")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "review5_recession_blend_per_basin.csv", index=False)
    say(f"Total {len(df)} basins, every-day targets; pooled rho_1 quartiles from stride1_per_basin.csv (Q1 = flashiest)\n")
    models = ["tfm", "pers", "ar2", "r1", "r3", "b_pers", "b_r1", "b_r3", "b_ar2", "b_3"]
    say("Median NSE by quartile")
    say(f"{'unit':>6s} {'n':>5s} " + " ".join(f"{m:>7s}" for m in models))
    groups = [(f"Q{k}", df.q == k) for k in sorted(df.q.unique())] + [("All", df.q.notna())]
    for name, m in groups:
        say(f"{name:>6s} {int(m.sum()):5d} " + " ".join(f"{df.loc[m, f'nse_{x}'].median():7.3f}" for x in models))
    say("\nShare of basins (%) where the blend beats B_pers (0.5 TFM + 0.5 Q_{t-1}) | beats persistence | beats TimesFM; median paired dNSE vs B_pers")
    for b in ["b_r1", "b_r3", "b_ar2", "b_3"]:
        say(f"  {b}:")
        for name, m in groups:
            d = df.loc[m]
            say(f"    {name:>4s} {100 * (d[f'nse_{b}'] > d.nse_b_pers).mean():5.1f} | {100 * (d[f'nse_{b}'] > d.nse_pers).mean():5.1f} | "
                f"{100 * (d[f'nse_{b}'] > d.nse_tfm).mean():5.1f} | {(d[f'nse_{b}'] - d.nse_b_pers).median():+.4f}")
    say("\nB_pers itself: beats persistence / beats TimesFM (%)")
    for name, m in groups:
        d = df.loc[m]
        say(f"    {name:>4s} {100 * (d.nse_b_pers > d.nse_pers).mean():5.1f} | {100 * (d.nse_b_pers > d.nse_tfm).mean():5.1f}")
    rng = np.random.default_rng(20261203)
    for b in ["b_r3", "b_r1", "b_3"]:
        diff = (df[f"nse_{b}"] - df.nse_b_pers).values
        boot = [np.median(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(2000)]
        say(f"\nPooled paired median NSE({b}) - NSE(B_pers) = {np.median(diff):+.4f} [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}] (basin bootstrap, B=2000)")
    say("\nPer archive: median NSE b_pers / b_r3 / b_3 and % b_r3 > b_pers")
    for ds, d in df.groupby("dataset"):
        say(f"  {ds:>10s} n={len(d):4d}  {d.nse_b_pers.median():.3f} / {d.nse_b_r3.median():.3f} / {d.nse_b_3.median():.3f}   {100 * (d.nse_b_r3 > d.nse_b_pers).mean():5.1f}")
    (RES / "REVIEW5_RECESSION_BLEND.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[OK] REVIEW5_RECESSION_BLEND.txt, review5_recession_blend_per_basin.csv")


if __name__ == "__main__":
    main()
