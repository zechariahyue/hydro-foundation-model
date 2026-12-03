#!/usr/bin/env python3
"""Review-4 point 3.2: does prospective rho_1 add anything beyond historical baseline performance?

Every predictor is computed on the FIRST 512 observations of each basin's five-year window (the
context of the first scored target; no scored target inside), exactly the sample of
analysis/prospective_screening.py:
  rho1_pre      lag-1 autocorrelation
  nse_pers_pre  persistence NSE on days 2..512
  nse_ar2_pre   AR(2)+intercept fitted by OLS on days 1..256, scored out-of-sample on days 257..512
  cv_incr       sd of daily increments / sd of flow
  rho30_pre     lag-30 autocorrelation
  recess_rate   median of -ln(Q_t/Q_{t-1}) over falling days with Q>0 (per-day recession constant)
  fall_share    share of days with Q_t < Q_{t-1}
Targets (from results/stride1_per_basin.csv): every-day TimesFM > persistence and dNSE_s1 =
tfm_s1 - pers_s1 (primary); seventh-day (tfm_csv, pers_csv) for reference.
Reports per predictor: Spearman with dNSE, AUC for the win (oriented so that the direction
favouring TimesFM scores high), and the leave-one-archive-out single-threshold rule accuracy;
joint models (standardised logistic regression on rho1_pre + nse_pers_pre + nse_ar2_pre; NaN-tolerant
gradient-boosted classifier on all seven) evaluated leave-one-archive-out; partial Spearman of
rho1_pre with dNSE given nse_pers_pre and vice versa.
Also stores, per basin, the sufficient statistics of the TimesFM/persistence and TimesFM/AR(2) blends
(SSE is quadratic in the blend weight) on every-day and seventh-day (offset 0) targets, consumed by
analysis/review4_policies.py so that script needs no series reload.

Inputs : $CAMELS_DATA_DIR (via run_foundation_models.load_basin_series),
         results/timesfm_s1_<DS>_perday.npz, results/stride1_per_basin.csv
Outputs: results/REVIEW4_PROSPECTIVE_PREDICTORS.txt, results/review4_prospective_predictors.csv,
         results/table_prospective_predictors.tex
Usage  : python experiments/analysis/review4_prospective_predictors.py   (CPU, a few minutes)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
from run_foundation_models import load_basin_series  # noqa: E402
from stride1_check_lib import ar2_all  # noqa: E402

RES = HERE.parent / "results"
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
CTX = 512
PRED = ["rho1_pre", "nse_pers_pre", "nse_ar2_pre", "cv_incr", "rho30_pre", "recess_rate", "fall_share"]
LABEL = {"rho1_pre": "rho_1 (lag-1 autocorr.)", "nse_pers_pre": "persistence NSE", "nse_ar2_pre": "AR(2) NSE (out-of-sample)",
         "cv_incr": "sd(increments)/sd(flow)", "rho30_pre": "lag-30 autocorr.", "recess_rate": "recession rate",
         "fall_share": "share of falling days"}
SEED = 20261202
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def nse(o, f):
    sst = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - f) ** 2).sum() / sst if sst > 0 else np.nan


def acf(c, k):
    a, b = c[:-k], c[k:]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def pre_predictors(c):
    """All seven predictors from the 512-observation context c (no scored target inside)."""
    d = np.diff(c)
    h = len(c) // 2                                   # 256
    y, x1, x2 = c[2:h], c[1:h - 1], c[:h - 2]        # fit on days 1..256
    X = np.column_stack([np.ones(len(y)), x1, x2])
    beta = np.linalg.solve(X.T @ X + 1e-6 * np.eye(3), X.T @ y)
    pred = beta[0] + beta[1] * c[h - 1:-1] + beta[2] * c[h - 2:-2]   # targets days 257..512
    fall = c[1:] < c[:-1]
    pos = fall & (c[1:] > 0) & (c[:-1] > 0)
    return dict(rho1_pre=acf(c, 1), nse_pers_pre=nse(c[1:], c[:-1]), nse_ar2_pre=nse(c[h:], pred),
                cv_incr=d.std() / c.std() if c.std() > 0 else np.nan, rho30_pre=acf(c, 30),
                recess_rate=float(np.median(-np.log(c[1:][pos] / c[:-1][pos]))) if pos.any() else np.nan,
                fall_share=float(fall.mean()))


def blend_stats(obs, sim, base, tag):
    """SSE(w) of Qhat = w*sim + (1-w)*base equals A - 2wB + w^2 C; SST for the NSE denominator."""
    e, g = obs - base, sim - base
    return {f"{tag}_A": (e * e).sum(), f"{tag}_B": (e * g).sum(), f"{tag}_C": (g * g).sum(),
            f"{tag}_SST": ((obs - obs.mean()) ** 2).sum(), f"{tag}_n": len(obs)}


def best_tau(x, win):
    """Rule: deploy TimesFM iff x < tau; tau = the grid quantile with the highest accuracy."""
    grid = np.quantile(x, np.linspace(0.02, 0.98, 97))
    acc = [((x < t) == win).mean() for t in grid]
    return float(grid[int(np.argmax(acc))])


def partial_spearman(y, x, z):
    r = np.column_stack([stats.rankdata(v) for v in (y, x, z)]).astype(float)
    Z = np.column_stack([np.ones(len(r)), r[:, 2]])
    res = [v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0] for v in (r[:, 0], r[:, 1])]
    return stats.pearsonr(res[0], res[1])


# ------------------------------------------------------------------ per-basin predictors + blend statistics
per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
per = per.dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"]).set_index(["dataset", "basin_id"])
rows, chk = [], []
for ds in DS:
    z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
    n_ds = 0
    for bid, qs in load_basin_series(ds, last_years=5).items():
        if (ds, bid) not in per.index or f"{bid}__sim" not in z.files:
            continue
        q = qs.values.astype(np.float32).astype(np.float64)   # the stride-1 run's precision
        if len(q) < CTX + 1:
            continue
        idx = z[f"{bid}__idx"]
        sim = z[f"{bid}__sim"].astype(np.float64)
        obs, prs, ar2 = q[idx], q[idx - 1], ar2_all(q, idx)
        chk.append((nse(obs, sim) - per.loc[(ds, bid), "tfm_s1"], nse(obs, prs) - per.loc[(ds, bid), "pers_s1"]))
        r = dict(dataset=ds, basin_id=bid, **pre_predictors(q[:CTX]))
        r.update(blend_stats(obs, sim, prs, "s1p")); r.update(blend_stats(obs, sim, ar2, "s1a"))
        s7 = slice(0, None, 7)                                # offset 0 = the seventh-day benchmark
        r.update(blend_stats(obs[s7], sim[s7], prs[s7], "s7p")); r.update(blend_stats(obs[s7], sim[s7], ar2[s7], "s7a"))
        rows.append(r); n_ds += 1
    say(f"{ds}: {n_ds} basins")
chk = np.abs(np.array(chk))
say(f"Reproduction of stride1_per_basin tfm_s1 / pers_s1 from the npz: max |diff| {chk[:, 0].max():.1e} / {chk[:, 1].max():.1e}")
assert chk.max() < 1e-6
df = pd.DataFrame(rows).merge(per.reset_index()[["dataset", "basin_id", "ac1", "tfm_s1", "pers_s1", "ar2_s1", "tfm_csv", "pers_csv", "ar2_csv"]],
                              on=["dataset", "basin_id"])
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["rho1_pre", "nse_pers_pre", "tfm_s1", "pers_s1", "ar2_s1"]).reset_index(drop=True)
df["dnse_s1"] = df.tfm_s1 - df.pers_s1
df["win_s1"] = (df.tfm_s1 > df.pers_s1).astype(int)
df["dnse_s7"] = df.tfm_csv - df.pers_csv
df["win_s7"] = (df.tfm_csv > df.pers_csv).astype(int)
df.to_csv(RES / "review4_prospective_predictors.csv", index=False)
say(f"\nPopulation: {len(df)} basins with a 512-observation pre-window context, every-day and seventh-day scores "
    f"({df.dataset.value_counts().reindex(DS).to_dict()})")
say(f"Missing predictor values: " + ", ".join(f"{p} {int(df[p].isna().sum())}" for p in PRED))
say(f"Spearman(nse_pers_pre, 2*rho1_pre - 1) = {stats.spearmanr(df.nse_pers_pre, 2 * df.rho1_pre - 1).statistic:+.3f}; "
    f"median |nse_pers_pre - (2 rho1_pre - 1)| = {(df.nse_pers_pre - (2 * df.rho1_pre - 1)).abs().median():.3f}  (n={len(df)})")
say(f"Predictor medians: " + ", ".join(f"{p} {df[p].median():.3f}" for p in PRED))

# ------------------------------------------------------------------ single predictors
tab = []
for blk, dn, wn in [("every day", "dnse_s1", "win_s1"), ("seventh day", "dnse_s7", "win_s7")]:
    say(f"\n=== Single prospective predictors, target block: {blk} (TimesFM vs persistence) ===")
    say(f"{'predictor':28s} {'n':>5s} {'Spearman dNSE':>14s} {'dir.':>5s} {'AUC win':>8s} {'LOAO rule acc. %':>17s} {'best const. %':>14s}")
    for p in PRED:
        d = df.dropna(subset=[p])
        rho = stats.spearmanr(d[p], d[dn]).statistic
        s = -1.0 if rho < 0 else 1.0                        # orient so that larger s*x favours TimesFM
        x = s * d[p].values
        auc = roc_auc_score(d[wn], x)
        hits = 0.0
        for ds in DS:
            te = (d.dataset == ds).values
            tau = best_tau(-x[~te], d[wn].values[~te])      # deploy iff -x < tau  <=>  x > -tau
            hits += ((-x[te] < tau) == d[wn].values[te]).sum()
        acc = 100 * hits / len(d)
        const = 100 * max(d[wn].mean(), 1 - d[wn].mean())
        say(f"{LABEL[p]:28s} {len(d):5d} {rho:+14.3f} {('low' if s < 0 else 'high'):>5s} {auc:8.3f} {acc:17.1f} {const:14.1f}")
        tab.append(dict(block=blk, predictor=p, n=len(d), spearman_dnse=rho, direction=("low" if s < 0 else "high"),
                        auc_win=auc, loao_rule_acc=acc, best_constant_acc=const))
    say("  dir. = which end of the predictor favours TimesFM; LOAO rule = one threshold chosen on the other five archives.")

# ------------------------------------------------------------------ joint models, LOAO
rng = np.random.default_rng(SEED)
say("\n=== Joint models, leave-one-archive-out (predicted P(TimesFM wins) on the held-out archive) ===")
for blk, dn, wn in [("every day", "dnse_s1", "win_s1"), ("seventh day", "dnse_s7", "win_s7")]:
    say(f"-- target block: {blk}")
    say(f"{'model':62s} {'n':>5s} {'AUC':>6s} {'Spearman(P, dNSE)':>18s} {'rule acc. %':>12s}")
    sets = [("logistic: rho1_pre", ["rho1_pre"], "lr"),
            ("logistic: nse_pers_pre", ["nse_pers_pre"], "lr"),
            ("logistic: rho1_pre + nse_pers_pre", ["rho1_pre", "nse_pers_pre"], "lr"),
            ("logistic: rho1_pre + nse_pers_pre + nse_ar2_pre", ["rho1_pre", "nse_pers_pre", "nse_ar2_pre"], "lr"),
            ("logistic: nse_pers_pre + nse_ar2_pre (without rho1_pre)",["nse_pers_pre", "nse_ar2_pre"], "lr"),
            ("GBT (NaN-tolerant): all seven predictors", PRED, "gbt"),
            ("GBT (NaN-tolerant): six predictors without rho1_pre", [p for p in PRED if p != "rho1_pre"], "gbt")]
    for lab, cols, kind in sets:
        d = df.dropna(subset=cols) if kind == "lr" else df
        d = d.reset_index(drop=True)
        X = d[cols].values.astype(float)
        if kind == "lr":                                      # NSE tails are unbounded: floor at -1 before standardising
            X = np.clip(X, -1, None)
        prob = np.full(len(d), np.nan)
        for ds in DS:
            te = (d.dataset == ds).values
            if kind == "lr":
                sc = StandardScaler().fit(X[~te])
                m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X[~te]), d[wn].values[~te])
                prob[te] = m.predict_proba(sc.transform(X[te]))[:, 1]
            else:
                m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
                m.fit(X[~te], d[wn].values[~te])
                prob[te] = m.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(d[wn], prob)
        rho = stats.spearmanr(prob, d[dn]).statistic
        acc = 100 * ((prob > 0.5) == d[wn].values.astype(bool)).mean()
        say(f"{lab:62s} {len(d):5d} {auc:6.3f} {rho:+18.3f} {acc:12.1f}")
        tab.append(dict(block=blk, predictor=lab, n=len(d), spearman_dnse=rho, direction="P(win)", auc_win=auc,
                        loao_rule_acc=acc, best_constant_acc=100 * max(d[wn].mean(), 1 - d[wn].mean())))
    say("  rule acc. = share of basins where P(win) > 0.5 matches the realised winner (held-out archive).")

# ------------------------------------------------------------------ partial correlations
say("\n=== Partial Spearman (rank residuals), every-day dNSE_s1 ===")
d = df.dropna(subset=["rho1_pre", "nse_pers_pre", "nse_ar2_pre"])
for blk, dn in [("every day", "dnse_s1"), ("seventh day", "dnse_s7")]:
    r1 = stats.spearmanr(d.rho1_pre, d[dn]).statistic
    r2 = stats.spearmanr(d.nse_pers_pre, d[dn]).statistic
    p1 = partial_spearman(d[dn].values, d.rho1_pre.values, d.nse_pers_pre.values)
    p2 = partial_spearman(d[dn].values, d.nse_pers_pre.values, d.rho1_pre.values)
    p3 = partial_spearman(d[dn].values, d.rho1_pre.values, d.nse_ar2_pre.values)
    say(f"{blk}: raw rho(rho1_pre, dNSE) = {r1:+.3f}; partial | nse_pers_pre = {p1[0]:+.3f} (p={p1[1]:.1e})   "
        f"raw rho(nse_pers_pre, dNSE) = {r2:+.3f}; partial | rho1_pre = {p2[0]:+.3f} (p={p2[1]:.1e})   "
        f"partial rho(rho1_pre, dNSE | nse_ar2_pre) = {p3[0]:+.3f}   (n={len(d)})")
    tab.append(dict(block=blk, predictor="partial rho1_pre | nse_pers_pre", n=len(d), spearman_dnse=p1[0], direction="", auc_win=np.nan,
                    loao_rule_acc=np.nan, best_constant_acc=np.nan))
    tab.append(dict(block=blk, predictor="partial nse_pers_pre | rho1_pre", n=len(d), spearman_dnse=p2[0], direction="", auc_win=np.nan,
                    loao_rule_acc=np.nan, best_constant_acc=np.nan))
say("Spearman between the predictors (n={}):".format(len(d)))
say(df[PRED].corr(method="spearman").round(2).to_string())

pd.DataFrame(tab).to_csv(RES / "review4_prospective_predictors_summary.csv", index=False)
(RES / "REVIEW4_PROSPECTIVE_PREDICTORS.txt").write_text("\n".join(L), encoding="utf-8")

# ------------------------------------------------------------------ LaTeX table (every-day block)
T = pd.DataFrame(tab)
T = T[(T.block == "every day") & T.auc_win.notna()]
out = [r"\begin{table}[htbp]", r"\centering\footnotesize",
       r"\caption{Prospective predictors of the every-day TimesFM-minus-persistence skill difference, computed on the first 512 observations of each basin's window (no scored target inside). Direction: which end of the predictor favours TimesFM. AUC: for the event TimesFM $>$ persistence. Rule: one threshold (or $P>0.5$ for the joint models) chosen on the other five archives; best constant = the larger of always-TimesFM and always-persistence.}",
       r"\label{tab:prospective_predictors}",
       r"\begin{tabular}{@{}lrrcrrr@{}}", r"\toprule",
       r"Predictor (first 512 d) & $n$ & Spearman $\Delta$NSE & Dir. & AUC & Rule acc.\ (\%) & Const.\ (\%) \\", r"\midrule"]
for _, r in T.iterrows():
    name = LABEL.get(r.predictor, r.predictor).replace("_", r"\_").replace(">", r"$>$")
    if r.direction == "P(win)":
        name = name.replace("rho1\\_pre", r"$\rho_1$").replace("nse\\_pers\\_pre", r"NSE$_{\rm pers}$").replace("nse\\_ar2\\_pre", r"NSE$_{\rm AR(2)}$")
    if r.predictor == "rho1_pre":
        name = r"$\rho_1$ (lag-1 autocorr.)"
    out.append(f"{name} & {int(r.n):,} & {r.spearman_dnse:+.3f} & {r.direction} & {r.auc_win:.3f} & {r.loao_rule_acc:.1f} & {r.best_constant_acc:.1f} \\\\")
    if r.predictor == "fall_share":
        out.append(r"\midrule")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(RES / "table_prospective_predictors.tex").write_text("\n".join(out), encoding="utf-8")
print("[OK] REVIEW4_PROSPECTIVE_PREDICTORS.txt, review4_prospective_predictors.csv, table_prospective_predictors.tex")
