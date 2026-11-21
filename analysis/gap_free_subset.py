"""Gap-free sensitivity: do the headline statistics change on basins whose contexts are calendar-complete?

The loader drops missing values before windows are cut, so a 512-value context can span more than
512 calendar days. For the archives with a usable date index this script flags, per basin, whether
EVERY seventh-day target has a gap-free 512-day context (and whether the whole window is gap-free),
then recomputes Spearman(rho_1, NSE_TimesFM) and the rho_1-quartile win rates (seventh-day and
every-day) on the gap-free subset against the full set. CAMELS-BR is included only if
analysis/verify_camels_br.py has recovered its dates (camels_br_dates_per_basin.csv).
Outputs: gap_free_per_basin.csv, GAP_FREE_SUBSET.txt
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
import run_foundation_models as rfm  # noqa: E402

RES = HERE.parent / "results"
CTX, STRIDE = 512, 7
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"])
flags = []
for ds in ["CAMELS-US", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]:
    for bid, s in rfm.load_basin_series(ds, last_years=5).items():
        if len(s) < CTX + 1:
            continue
        days = (s.index[1:] - s.index[:-1]).days.to_numpy()
        gap_before = np.concatenate([[1], days]) != 1
        t = np.arange(CTX, len(s), STRIDE)
        cum = np.cumsum(gap_before)
        flags.append(dict(dataset=ds, basin_id=bid, ctx_gap_free=bool(((cum[t] - cum[t - CTX]) == 0).all()),
                          window_gap_free=bool(~gap_before.any()), n_gaps=int(gap_before.sum())))
br = RES / "camels_br_dates_per_basin.csv"
if br.exists():
    b = pd.read_csv(br, dtype={"basin_id": str})
    if {"ctx_gap_free", "window_gap_free"} <= set(b.columns):
        b["dataset"] = "CAMELS-BR"
        flags.extend(b[["dataset", "basin_id", "ctx_gap_free", "window_gap_free", "n_gaps"]].to_dict("records"))
        say("CAMELS-BR included via recovered dates")
fl = pd.DataFrame(flags)
fl.to_csv(RES / "gap_free_per_basin.csv", index=False)
d = per.merge(fl, on=["dataset", "basin_id"], how="inner")
d["q"] = pd.qcut(d.ac1, 4, labels=["Q1", "Q2", "Q3", "Q4"])   # quartiles of the full audited set


def block(sub, label):
    say(f"\n--- {label}: n={len(sub)} ---")
    say(f"Spearman(rho1, NSE_TFM): seventh-day {stats.spearmanr(sub.ac1, sub.tfm_csv).statistic:+.3f}, every-day {stats.spearmanr(sub.ac1, sub.tfm_s1).statistic:+.3f}")
    for lab, a, b_ in [("TFM>pers 7th", "tfm_csv", "pers_csv"), ("TFM>pers every", "tfm_s1", "pers_s1"),
                       ("TFM>AR2 7th", "tfm_csv", "ar2_csv"), ("TFM>AR2 every", "tfm_s1", "ar2_s1")]:
        say(f"  {lab:16s} " + " ".join(f"{qq} {100 * (sub.loc[sub.q == qq, a] > sub.loc[sub.q == qq, b_]).mean():5.1f}%" for qq in ["Q1", "Q2", "Q3", "Q4"])
            + f"   pooled {100 * (sub[a] > sub[b_]).mean():5.1f}%")


say("Share of basins with every context gap-free / whole window gap-free, by archive:")
for ds, g in d.groupby("dataset", sort=False):
    say(f"  {ds:11s} n={len(g):5d}  ctx gap-free {100 * g.ctx_gap_free.mean():5.1f}%  window gap-free {100 * g.window_gap_free.mean():5.1f}%")
block(d, "all audited basins")
block(d[d.ctx_gap_free], "basins with every context gap-free")
block(d[d.window_gap_free], "basins with a gap-free window")
for ds in ["CAMELS-CL", "CAMELS-IND"]:
    g = d[d.dataset == ds]
    say(f"\n{ds}: TFM>pers every-day  all {100 * (g.tfm_s1 > g.pers_s1).mean():.1f}% (n={len(g)})  ctx gap-free {100 * (g[g.ctx_gap_free].tfm_s1 > g[g.ctx_gap_free].pers_s1).mean():.1f}% (n={int(g.ctx_gap_free.sum())})"
        f"  | seventh-day all {100 * (g.tfm_csv > g.pers_csv).mean():.1f}%  gap-free {100 * (g[g.ctx_gap_free].tfm_csv > g[g.ctx_gap_free].pers_csv).mean():.1f}%"
        f"  | Spearman every-day all {stats.spearmanr(g.ac1, g.tfm_s1).statistic:+.3f} gap-free {stats.spearmanr(g[g.ctx_gap_free].ac1, g[g.ctx_gap_free].tfm_s1).statistic:+.3f}")
(RES / "GAP_FREE_SUBSET.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] GAP_FREE_SUBSET.txt")
