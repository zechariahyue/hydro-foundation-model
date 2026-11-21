"""Uncertainty and per-archive breakdown for the screening policies (companion to descriptor_model_and_policy.py).

Bootstraps basins (B=10,000) for the median NSE of each policy and for the paired difference between the
screen (TimesFM if pre-window rho_1 < tau, else persistence) and always-persistence / always-AR(2), pooled and
in the flashiest quartile of pre-window rho_1; and reports the policies per archive (the thresholds are the
leave-one-archive-out values of PROSPECTIVE_SCREENING, so each archive's row is held out).
Outputs: POLICY_CI.txt, policy_by_archive.csv
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
TAU = {"CAMELS-US": 0.799, "CAMELS-BR": 0.833, "CAMELS-CL": 0.831, "CAMELS-AUS": 0.832, "LamaH-CE": 0.835, "CAMELS-IND": 0.829}
B, SEED = 10000, 7
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def norm(df):
    us = df.dataset == "CAMELS-US"; df.loc[us, "bid"] = df.loc[us, "bid"].astype(str).str.zfill(8)
    la = df.dataset == "LamaH-CE"; df.loc[la, "bid"] = df.loc[la, "bid"].astype(str).str.replace("ID_", "", regex=False)
    au = df.dataset == "CAMELS-AUS"; df.loc[au, "bid"] = df.loc[au, "bid"].astype(str).str.lstrip("0")
    return df


pro = norm(pd.read_csv(RES / "prospective_screening.csv", dtype={"bid": str}))
ar = norm(pd.concat([pd.read_csv(RES / f"ar2_zero_shot_{d}_l5s7.csv", dtype={"basin_id": str})[["basin_id", "dataset", "NSE"]] for d in DS])
          .rename(columns={"basin_id": "bid", "NSE": "nse_ar2"}))
e = pro.merge(ar, on=["dataset", "bid"], how="inner").replace([np.inf, -np.inf], np.nan).dropna(subset=["ac1_pre", "nse_timesfm", "nse_persistence", "nse_ar2"])
say(f"Basins: {len(e)}")
use = (e.ac1_pre < e.dataset.map(TAU)).values
P = {"always TimesFM": e.nse_timesfm.values, "always persistence": e.nse_persistence.values, "always AR(2)": e.nse_ar2.values,
     "screen (TFM | pers.)": np.where(use, e.nse_timesfm, e.nse_persistence), "screen (TFM | AR(2))": np.where(use, e.nse_timesfm, e.nse_ar2)}
q1 = (e.ac1_pre <= e.ac1_pre.quantile(0.25)).values
rng = np.random.default_rng(SEED)
n = len(e)
idx = rng.integers(0, n, size=(B, n))
say("\nMedian NSE with 95% basin-bootstrap intervals (pooled | flashiest pre-window quartile)")
for k, v in P.items():
    med = np.median(v[idx], axis=1)
    vq = v[q1]; iq = rng.integers(0, len(vq), size=(B, len(vq))); mq = np.median(vq[iq], axis=1)
    say(f"  {k:22s} {np.median(v):.3f} [{np.percentile(med, 2.5):.3f}, {np.percentile(med, 97.5):.3f}] | {np.median(vq):.3f} [{np.percentile(mq, 2.5):.3f}, {np.percentile(mq, 97.5):.3f}]")
say("\nPaired difference in median NSE (bootstrap over basins): screen minus default, pooled | flashiest pre-window quartile")
for a, b in [("screen (TFM | pers.)", "always persistence"), ("screen (TFM | AR(2))", "always AR(2)"), ("screen (TFM | pers.)", "always TimesFM")]:
    d = np.median(P[a][idx], axis=1) - np.median(P[b][idx], axis=1)
    dq = np.median(P[a][q1][iq], axis=1) - np.median(P[b][q1][iq], axis=1)
    say(f"  {a} - {b}: {np.median(P[a]) - np.median(P[b]):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] | "
        f"{np.median(P[a][q1]) - np.median(P[b][q1]):+.3f} [{np.percentile(dq, 2.5):+.3f}, {np.percentile(dq, 97.5):+.3f}]")
say("\nPer archive (held-out tau): median NSE always-TimesFM / always-persistence / screen; % worse than persistence always-TimesFM / screen; % of basins the screen deploys TimesFM")
rows = []
for d in DS:
    m = (e.dataset == d).values
    r = dict(dataset=d, n=int(m.sum()), med_tfm=np.median(P["always TimesFM"][m]), med_pers=np.median(P["always persistence"][m]),
             med_screen=np.median(P["screen (TFM | pers.)"][m]), worse_tfm=100 * (P["always TimesFM"][m] < P["always persistence"][m]).mean(),
             worse_screen=100 * (P["screen (TFM | pers.)"][m] < P["always persistence"][m]).mean(), deploy=100 * use[m].mean())
    rows.append(r)
    say(f"  {d:11s} n={r['n']:5d}  {r['med_tfm']:.3f} / {r['med_pers']:.3f} / {r['med_screen']:.3f}   {r['worse_tfm']:5.1f} / {r['worse_screen']:5.1f}   deploys {r['deploy']:5.1f}%")
pd.DataFrame(rows).to_csv(RES / "policy_by_archive.csv", index=False)
(RES / "POLICY_CI.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] POLICY_CI.txt")
