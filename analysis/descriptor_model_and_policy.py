"""Two referee checks on existing result files (CPU, seconds).

(1) MULTIVARIABLE DESCRIPTOR MODEL. The Letter compares univariate |Spearman| of flow
    signatures and static descriptors with TimesFM's NSE. A fairer contest: a cross-validated
    random forest on the nine static descriptors together, against lag-1 autocorrelation alone
    (whole-window and PROSPECTIVE, first-512-day), scored by out-of-fold Spearman with NSE and
    by out-of-fold AUC for the event 'TimesFM beats persistence'. 5-fold random CV and
    leave-one-archive-out, on the 3,607 basins with archive attributes.
(2) SCREENING-RULE POLICIES. Median NSE and share of basins worse than persistence for:
    always TimesFM / always persistence / always AR(2) / rule(TimesFM vs persistence) /
    rule(TimesFM vs AR(2)), with the leave-one-archive-out thresholds of PROSPECTIVE_SCREENING.
Outputs: DESCRIPTOR_MODEL_CV.txt, SCREENING_POLICIES.txt
"""
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

RES = Path("experiments/results")
STAT = ["area", "elev_mean", "slope_mean", "frac_snow", "aridity", "p_mean", "p_seasonality",
        "forest_frac", "regulation"]


def norm(x):
    s = re.sub(r"^ID[_-]?", "", str(x).strip().upper()).lstrip("0")
    return s or "0"


a = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
p = pd.read_csv(RES / "prospective_screening.csv", dtype={"bid": str})
a["key"], p["key"] = a.bid.map(norm), p.bid.map(norm)
df = a.merge(p[["dataset", "key", "ac1_pre"]], on=["dataset", "key"], how="left")
ar = pd.concat(pd.read_csv(f, dtype={"basin_id": str})[["basin_id", "dataset", "NSE"]]
               for f in RES.glob("ar2_zero_shot_*_l5s7.csv"))
ar["key"] = ar.basin_id.map(norm)
df = df.merge(ar.rename(columns={"NSE": "nse_ar2"})[["dataset", "key", "nse_ar2"]], on=["dataset", "key"], how="left")
df["win"] = (df.nse_timesfm > df.nse_persistence).astype(int)
df["y"] = df.nse_timesfm.rank(pct=True)          # rank target: NSE's negative tail is unbounded

# ------------------------------------------------------------------ (1) descriptor model
L = []
say = lambda s="": (print(s), L.append(s))
# GBT handles missing descriptor values natively; require at least five of the nine
d = df[df[STAT].notna().sum(1) >= 5].dropna(subset=["ac1_pre", "nse_timesfm"]).reset_index(drop=True)
say(f"Basins with >=5 of the nine descriptors and a pre-window rho1: {len(d)} "
    f"({d.dataset.value_counts().to_dict()})")


def oof(fit_pred, splits):
    pred = np.full(len(d), np.nan)
    for tr, te in splits:
        pred[te] = fit_pred(tr, te)
    return pred


def rf_reg(cols):
    def f(tr, te):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
        m.fit(d.loc[tr, cols], d.loc[tr, "y"])
        return m.predict(d.loc[te, cols])
    return f


def rf_clf(cols):
    def f(tr, te):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
        m.fit(d.loc[tr, cols], d.loc[tr, "win"])
        return m.predict_proba(d.loc[te, cols])[:, 1]
    return f


kf = list(KFold(5, shuffle=True, random_state=0).split(d))
loao = [(np.where(d.dataset != ds)[0], np.where(d.dataset == ds)[0]) for ds in sorted(d.dataset.unique())]
for name, splits in [("5-fold random CV", kf), ("leave-one-archive-out", loao)]:
    say(f"\n=== {name} ===")
    say(f"{'predictor set':42s} {'OOF Spearman w/ NSE':>20s} {'OOF AUC (TFM>pers)':>20s}")
    rows = [("nine static descriptors (GBT)", rf_reg(STAT), rf_clf(STAT)),
            ("static descriptors + prospective rho1 (GBT)", rf_reg(STAT + ["ac1_pre"]), rf_clf(STAT + ["ac1_pre"])),
            ("static descriptors + whole-window rho1 (GBT)", rf_reg(STAT + ["ac1"]), rf_clf(STAT + ["ac1"]))]
    for lab, fr, fc in rows:
        pr, pc = oof(fr, splits), oof(fc, splits)
        say(f"{lab:42s} {stats.spearmanr(pr, d.nse_timesfm).statistic:+20.3f} {roc_auc_score(d.win, pc):20.3f}")
    for lab, col, sign in [("prospective rho1 alone (no fitting)", "ac1_pre", -1),
                           ("whole-window rho1 alone (no fitting)", "ac1", -1)]:
        say(f"{lab:42s} {stats.spearmanr(d[col], d.nse_timesfm).statistic:+20.3f} "
            f"{roc_auc_score(d.win, sign * d[col]):20.3f}")
(RES / "DESCRIPTOR_MODEL_CV.txt").write_text("\n".join(L), encoding="utf-8")

# ------------------------------------------------------------------ (2) policies
L = []
TAU = {"CAMELS-US": 0.799, "CAMELS-BR": 0.833, "CAMELS-CL": 0.831, "CAMELS-AUS": 0.832,
       "LamaH-CE": 0.835, "CAMELS-IND": 0.829}        # leave-one-archive-out thresholds
e = df.dropna(subset=["ac1_pre", "nse_timesfm", "nse_persistence", "nse_ar2"]).copy()
use_tfm = e.ac1_pre < e.dataset.map(TAU)
pol = {"always TimesFM": e.nse_timesfm, "always persistence": e.nse_persistence, "always AR(2)": e.nse_ar2,
       "rule: TimesFM if rho1_pre < tau, else persistence": np.where(use_tfm, e.nse_timesfm, e.nse_persistence),
       "rule: TimesFM if rho1_pre < tau, else AR(2)": np.where(use_tfm, e.nse_timesfm, e.nse_ar2),
       "oracle: best of TimesFM / persistence": np.maximum(e.nse_timesfm, e.nse_persistence),
       "oracle: best of TimesFM / AR(2)": np.maximum(e.nse_timesfm, e.nse_ar2)}
say(f"Policies on the {len(e)} basins with a pre-window rho1 and an AR(2) score (pooled, held-out tau per archive)")
say(f"{'policy':52s} {'median NSE':>11s} {'% worse than pers':>18s} {'% worse than AR(2)':>19s} {'median PSS':>11s}")
for k, v in pol.items():
    v = np.asarray(v, float)
    pss = 1 - (1 - v) / (1 - e.nse_persistence.values)
    say(f"{k:52s} {np.median(v):11.3f} {100 * np.mean(v < e.nse_persistence.values):18.1f} "
        f"{100 * np.mean(v < e.nse_ar2.values):19.1f} {np.median(pss):+11.3f}")
say("\nBy pre-window rho1 quartile, median NSE: always TimesFM / persistence / AR(2) / rule(TFM,pers)")
e["q"] = pd.qcut(e.ac1_pre, 4, labels=["Q1 flashiest", "Q2", "Q3", "Q4 damped"])
for q, g in e.groupby("q", observed=True):
    r = np.where(g.ac1_pre < g.dataset.map(TAU), g.nse_timesfm, g.nse_persistence)
    say(f"  {q:13s} n={len(g):5d}  {g.nse_timesfm.median():.3f} / {g.nse_persistence.median():.3f} / "
        f"{g.nse_ar2.median():.3f} / {np.median(r):.3f}")
(RES / "SCREENING_POLICIES.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK]")
