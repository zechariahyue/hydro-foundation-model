#!/usr/bin/env python3
"""
Review-4 robustness: populations, archive weighting, thresholded wins, complete-case AR(2).

Answers external review #4 (2026-12-02) points 3.7 (CAMELS-BR dominates the pooled sample), 4.1
(wins should not be the sole endpoint) and 4.4 (a missing AR(2) score must not count as a loss).

Populations (seventh-day benchmark CSVs; every-day TimesFM from stride1_per_basin.csv):
  P1  all 6,569 benchmark basins
  P2  all archives except CAMELS-BR
  P3  the quality-curated CAMELS-BR catchments (03_CAMELS_BR_streamflow_selected_catchments.zip, as in
      br_quality_subset_check.py) plus the five other archives
  P4  "contemporary and calendar-complete": context AND window gap-free (gap_free_per_basin.csv) and, for
      CAMELS-BR, a window ending in 1993 or later (camels_br_dates_per_basin.csv)
For each population: n per archive; median seventh-day NSE of TimesFM / Chronos / persistence / AR(2);
win rates by pooled rho_1 quartile with the quartile edges recomputed within the population (and once with
the all-basin edges); median PSS by quartile; every-day TimesFM win rates; Spearman(rho_1, NSE_TimesFM);
the prospective screen (TimesFM iff pre-window rho_1 < tau, tau refitted leave-one-archive-out inside the
population, and once with the all-basin thresholds) against always-persistence; archive-weighted
estimates (within-archive quartiles averaged over archives with equal weight; unweighted mean of the
per-archive medians) beside the basin-weighted ones.
Thresholded wins (P1, pooled quartiles): shares of basins with dNSE > +0.01 / +0.02, PSS > +0.05 and the
mirror deteriorations, TimesFM vs persistence and vs AR(2), seventh-day and every day.
Complete-case AR(2): every TimesFM > AR(2) rate with the AR(2)-less basin dropped vs counted as a loss.

Conventions: win = strict NSE_model > NSE_reference on identical targets, ties/NaN excluded, n reported.
PSS = 1 - MSE_model/MSE_pers = 1 - (1 - NSE_model)/(1 - NSE_pers) on identical targets (checked against
the RMSE columns). No resampling, so no seed is needed; the run is deterministic.

Inputs : results/{timesfm,chronos,persistence,ar2}_zero_shot_<DS>_l5s7.csv, stride1_per_basin.csv,
         gap_free_per_basin.csv, camels_br_dates_per_basin.csv, prospective_screening.csv,
         $CAMELS_RAW_DIR/CAMELS-BR/03_CAMELS_BR_streamflow_selected_catchments.zip (id list only)
Outputs: results/REVIEW4_POPULATIONS.txt, review4_populations.csv, review4_thresholds.csv,
         table_populations.tex, table_thresholds.tex
Usage  : python experiments/analysis/review4_populations.py
"""
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parents[1] / "results"
BR_ZIP = Path(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS-BR/03_CAMELS_BR_streamflow_selected_catchments.zip"))
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
QL = ["Q1", "Q2", "Q3", "Q4"]
TAU_ALL = {"CAMELS-US": 0.799, "CAMELS-BR": 0.833, "CAMELS-CL": 0.831, "CAMELS-AUS": 0.832,
           "LamaH-CE": 0.835, "CAMELS-IND": 0.829}   # PROSPECTIVE_SCREENING leave-one-archive-out thresholds
L, ROWS = [], []


def say(s=""):
    print(s, flush=True); L.append(s)


def rec(pop, stat, group, value, n):
    ROWS.append(dict(population=pop, statistic=stat, group=group, value=value, n=int(n)))


def win(a, b):
    """% basins with a > b among basins where both are finite; returns (rate, n)."""
    m = np.isfinite(a) & np.isfinite(b)
    return (100 * np.mean(a[m] > b[m]) if m.any() else np.nan), int(m.sum())


def pss(m, p):
    return 1 - (1 - m) / (1 - p)


def fmt4(vals):
    return " / ".join(f"{v:5.1f}" for v in vals)


# copied from prospective_screening.py (importing it would import the torch-based loader)
def rule_accuracy(rho, w, tau):
    return float(((rho < tau) == w).mean())


def best_tau(rho, w):
    grid = np.quantile(rho, np.linspace(0.02, 0.98, 97))
    return float(grid[int(np.argmax([rule_accuracy(rho, w, t) for t in grid]))])


# ------------------------------------------------------------------ base frame (6,569 benchmark basins)
def load(model):
    d = pd.concat([pd.read_csv(RES / f"{model}_zero_shot_{ds}_l5s7.csv", dtype={"basin_id": str})
                   [["dataset", "basin_id", "NSE", "RMSE"]] for ds in DS])
    return d.replace([np.inf, -np.inf], np.nan).rename(columns={"NSE": f"nse_{model}", "RMSE": f"rmse_{model}"})


b = load("timesfm").merge(load("chronos"), on=["dataset", "basin_id"]).merge(load("persistence"), on=["dataset", "basin_id"]) \
    .merge(load("ar2"), on=["dataset", "basin_id"], how="left")
s1 = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})[
    ["dataset", "basin_id", "ac1", "tfm_s1", "pers_s1", "ar2_s1", "tfm_csv", "pers_csv"]]
d = s1.merge(b, on=["dataset", "basin_id"], how="inner").dropna(subset=["ac1", "nse_timesfm", "nse_persistence"]).reset_index(drop=True)
assert len(d) == 6569, len(d)
assert np.allclose(d.tfm_csv, d.nse_timesfm) and np.allclose(d.pers_csv, d.nse_persistence)
# PSS identity check against the RMSE columns (identical targets => same observed variance)
chk = np.isfinite(d.rmse_persistence) & (d.rmse_persistence > 0) & (d.nse_persistence < 0.999)
assert np.allclose(pss(d.nse_timesfm[chk], d.nse_persistence[chk]),
                   1 - d.rmse_timesfm[chk] ** 2 / d.rmse_persistence[chk] ** 2, atol=1e-6)
d["pss_tfm"] = pss(d.nse_timesfm, d.nse_persistence)
d["pss_chr"] = pss(d.nse_chronos, d.nse_persistence)
d["pss_tfm_ar2"] = 1 - (1 - d.nse_timesfm) / (1 - d.nse_ar2)
d["pss_tfm_s1"] = pss(d.tfm_s1, d.pers_s1)
d["pss_tfm_ar2_s1"] = 1 - (1 - d.tfm_s1) / (1 - d.ar2_s1)
# normalised id for the prospective file
d["bid"] = d.basin_id
d.loc[d.dataset == "LamaH-CE", "bid"] = d.basin_id.str.replace("ID_", "", regex=False)
d.loc[d.dataset == "CAMELS-AUS", "bid"] = d.basin_id.str.lstrip("0")
pro = pd.read_csv(RES / "prospective_screening.csv", dtype={"bid": str})[["dataset", "bid", "ac1_pre"]]
d = d.merge(pro, on=["dataset", "bid"], how="left")
assert len(d) == 6569

# population flags
gf = pd.read_csv(RES / "gap_free_per_basin.csv", dtype={"basin_id": str})
gf["gap_free"] = gf.ctx_gap_free.astype(str).eq("True") & gf.window_gap_free.astype(str).eq("True")
d = d.merge(gf[["dataset", "basin_id", "gap_free"]], on=["dataset", "basin_id"], how="left")
brd = pd.read_csv(RES / "camels_br_dates_per_basin.csv", dtype={"basin_id": str})
brd["end_year"] = pd.to_datetime(brd.win_end).dt.year
d = d.merge(brd[["basin_id", "end_year"]].assign(dataset="CAMELS-BR"), on=["dataset", "basin_id"], how="left")
if not BR_ZIP.exists():
    raise SystemExit(f"CAMELS-BR quality-selected zip not found: {BR_ZIP}")
qids = {Path(n).name.split("_")[0] for n in zipfile.ZipFile(BR_ZIP).namelist() if n.endswith("_streamflow.txt")}
isbr = d.dataset == "CAMELS-BR"
POPS = {
    "P1 all basins": np.ones(len(d), bool),
    "P2 excluding CAMELS-BR": (~isbr).values,
    "P3 quality-curated CAMELS-BR + others": (~isbr | d.basin_id.isin(qids)).values,
    "P4 contemporary and gap-free": (d.gap_free.fillna(False) & (~isbr | (d.end_year >= 1993))).values,
}
EDGES_ALL = np.quantile(d.ac1, [0, .25, .5, .75, 1])

say("REVIEW4_POPULATIONS -- populations, archive weighting, thresholded wins, complete-case AR(2)")
say(f"Base: {len(d)} benchmark basins (finite seventh-day TimesFM and persistence NSE, every-day scores present); "
    f"AR(2) finite for {int(d.nse_ar2.notna().sum())} (seventh-day) / {int(d.ar2_s1.notna().sum())} (every-day); "
    f"pre-window rho_1 for {int(d.ac1_pre.notna().sum())}")
say(f"Quality-selected CAMELS-BR ids in zip: {len(qids)}; of these evaluated: {int((isbr & d.basin_id.isin(qids)).sum())}")
say(f"CAMELS-BR with window end >= 1993: {int((isbr & (d.end_year >= 1993)).sum())}; gap-free (context and window): "
    f"{int((isbr & d.gap_free.fillna(False)).sum())}; both: {int((isbr & d.gap_free.fillna(False) & (d.end_year >= 1993)).sum())}")
say("Win = strict NSE_model > NSE_reference, ties/NaN excluded (n given). Quartiles of whole-window rho_1, Q1 = flashiest.")
say(f"All-basin rho_1 quartile edges: {', '.join(f'{e:.3f}' for e in EDGES_ALL)}")

SUMMARY = {}


def screen(sub, pop, tau_fixed=None):
    """Prospective screen on the basins of `sub` with ac1_pre and AR(2); tau refitted LOAO unless tau_fixed."""
    e = sub.dropna(subset=["ac1_pre", "nse_ar2"]).copy()
    w = (e.nse_timesfm > e.nse_persistence).values
    taus = {}
    for ds in sorted(e.dataset.unique()):
        te = (e.dataset == ds).values
        taus[ds] = tau_fixed[ds] if tau_fixed else best_tau(e.ac1_pre.values[~te], w[~te])
    use = (e.ac1_pre < e.dataset.map(taus)).values
    sc = np.where(use, e.nse_timesfm, e.nse_persistence)
    q1 = (e.ac1_pre <= e.ac1_pre.quantile(0.25)).values
    r = dict(n=len(e), med_screen=np.median(sc), med_pers=e.nse_persistence.median(), med_tfm=e.nse_timesfm.median(),
             worse_screen=100 * np.mean(sc < e.nse_persistence.values), worse_tfm=100 * np.mean(~w),
             q1_n=int(q1.sum()), q1_screen=np.median(sc[q1]), q1_pers=e.nse_persistence[q1].median(), q1_tfm=e.nse_timesfm[q1].median(),
             deploy=100 * use.mean(), taus=taus)
    return r


for pop, mask in POPS.items():
    sub = d[mask].copy()
    S = {}
    say(f"\n{'=' * 100}\n{pop}: n = {len(sub)}")
    say("  n per archive: " + ", ".join(f"{ds} {int((sub.dataset == ds).sum())}" for ds in DS if (sub.dataset == ds).any()))
    for ds in DS:
        rec(pop, "n", ds, int((sub.dataset == ds).sum()), (sub.dataset == ds).sum())
    rec(pop, "n", "pooled", len(sub), len(sub))
    # medians
    say("  median seventh-day NSE (n): " + "  ".join(
        f"{lab} {sub[c].median():.3f} ({int(sub[c].notna().sum())})"
        for lab, c in [("TimesFM", "nse_timesfm"), ("Chronos", "nse_chronos"), ("persistence", "nse_persistence"), ("AR(2)", "nse_ar2")]))
    for lab, c in [("TimesFM", "nse_timesfm"), ("Chronos", "nse_chronos"), ("persistence", "nse_persistence"), ("AR(2)", "nse_ar2"),
                   ("TimesFM every-day", "tfm_s1"), ("persistence every-day", "pers_s1"), ("AR(2) every-day", "ar2_s1")]:
        rec(pop, "median NSE " + lab, "pooled", sub[c].median(), sub[c].notna().sum()); S[f"med_{c}"] = sub[c].median()
    say(f"  median every-day NSE: TimesFM {sub.tfm_s1.median():.3f}  persistence {sub.pers_s1.median():.3f}  AR(2) {sub.ar2_s1.median():.3f}")
    # Spearman
    r7 = stats.spearmanr(sub.ac1, sub.nse_timesfm); r1 = stats.spearmanr(sub.ac1, sub.tfm_s1)
    say(f"  Spearman(rho_1, NSE_TimesFM): seventh-day {r7.statistic:+.3f}, every-day {r1.statistic:+.3f} (n={len(sub)})")
    rec(pop, "Spearman rho1 vs NSE_TimesFM seventh-day", "pooled", r7.statistic, len(sub))
    rec(pop, "Spearman rho1 vs NSE_TimesFM every-day", "pooled", r1.statistic, len(sub))
    S["sp7"], S["sp1"] = r7.statistic, r1.statistic
    # quartiles recomputed within the population
    sub["q"] = pd.qcut(sub.ac1, 4, labels=QL)
    sub["q_all"] = pd.cut(sub.ac1, EDGES_ALL, labels=QL, include_lowest=True)
    edges = np.quantile(sub.ac1, [.25, .5, .75])
    say(f"  rho_1 quartile edges within population: {', '.join(f'{e:.3f}' for e in edges)}")
    say(f"  {'quartile (within pop.)':28s} {'n':>5s}  {'TFM>pers 7th':>12s} {'Chr>pers 7th':>12s} {'TFM>AR2 7th':>12s} {'TFM>pers day':>12s} {'TFM>AR2 day':>12s}  {'PSS TFM':>8s} {'PSS Chr':>8s}  {'NSE pers':>8s}")
    for key, (a, bb, lab) in {"tfm_pers_7": ("nse_timesfm", "nse_persistence", "TFM>pers 7th"), "chr_pers_7": ("nse_chronos", "nse_persistence", "Chr>pers 7th"),
                              "tfm_ar2_7": ("nse_timesfm", "nse_ar2", "TFM>AR2 7th"), "tfm_pers_1": ("tfm_s1", "pers_s1", "TFM>pers every-day"),
                              "tfm_ar2_1": ("tfm_s1", "ar2_s1", "TFM>AR2 every-day")}.items():
        S[key] = []
        for q in QL:
            g = sub[sub.q == q]; w_, n_ = win(g[a].values, g[bb].values); S[key].append(w_)
            rec(pop, f"win {lab} (pop. quartiles)", q, w_, n_)
        w_, n_ = win(sub[a].values, sub[bb].values); rec(pop, f"win {lab} (pop. quartiles)", "pooled", w_, n_); S[key + "_pooled"] = w_
    S["pss_tfm"], S["pss_chr"] = [], []
    for q in QL:
        g = sub[sub.q == q]
        S["pss_tfm"].append(g.pss_tfm.median()); S["pss_chr"].append(g.pss_chr.median())
        rec(pop, "median PSS TimesFM (pop. quartiles)", q, g.pss_tfm.median(), g.pss_tfm.notna().sum())
        rec(pop, "median PSS Chronos (pop. quartiles)", q, g.pss_chr.median(), g.pss_chr.notna().sum())
        rec(pop, "median NSE persistence (pop. quartiles)", q, g.nse_persistence.median(), len(g))
        say(f"  {q:28s} {len(g):5d}  {S['tfm_pers_7'][QL.index(q)]:11.1f}% {S['chr_pers_7'][QL.index(q)]:11.1f}% "
            f"{S['tfm_ar2_7'][QL.index(q)]:11.1f}% {S['tfm_pers_1'][QL.index(q)]:11.1f}% {S['tfm_ar2_1'][QL.index(q)]:11.1f}%  "
            f"{g.pss_tfm.median():+8.3f} {g.pss_chr.median():+8.3f}  {g.nse_persistence.median():8.3f}")
    say(f"  {'pooled':28s} {len(sub):5d}  {S['tfm_pers_7_pooled']:11.1f}% {S['chr_pers_7_pooled']:11.1f}% {S['tfm_ar2_7_pooled']:11.1f}% "
        f"{S['tfm_pers_1_pooled']:11.1f}% {S['tfm_ar2_1_pooled']:11.1f}%")
    # all-basin edges, one line
    wa = [win(sub[sub.q_all == q].nse_timesfm.values, sub[sub.q_all == q].nse_persistence.values) for q in QL]
    wa1 = [win(sub[sub.q_all == q].tfm_s1.values, sub[sub.q_all == q].pers_s1.values) for q in QL]
    say(f"  with ALL-BASIN quartile edges: TFM>pers 7th {fmt4([w for w, _ in wa])} %  (n {', '.join(str(n) for _, n in wa)}); "
        f"every-day {fmt4([w for w, _ in wa1])} %")
    for q, (w_, n_) in zip(QL, wa):
        rec(pop, "win TFM>pers 7th (all-basin quartile edges)", q, w_, n_)
    for q, (w_, n_) in zip(QL, wa1):
        rec(pop, "win TFM>pers every-day (all-basin quartile edges)", q, w_, n_)
    S["tfm_pers_7_alledges"] = [w for w, _ in wa]
    # ---- archive-weighted estimates
    say("  archive-weighted: quartiles defined WITHIN each archive, equal-weight mean over archives [min, max]")
    AW = {}
    for key, (a, bb, lab) in {"tfm_pers_7": ("nse_timesfm", "nse_persistence", "TFM>pers 7th"), "chr_pers_7": ("nse_chronos", "nse_persistence", "Chr>pers 7th"),
                              "tfm_pers_1": ("tfm_s1", "pers_s1", "TFM>pers every-day")}.items():
        per = {}
        for ds, g in sub.groupby("dataset"):
            g = g.copy(); g["qa"] = pd.qcut(g.ac1, 4, labels=QL)
            per[ds] = [win(g[g.qa == q][a].values, g[g.qa == q][bb].values)[0] for q in QL]
        M = pd.DataFrame(per, index=QL)   # rows quartile, cols archive
        AW[key] = M.mean(axis=1).tolist()
        say(f"    {lab:20s} mean {fmt4(AW[key])} %   min {fmt4(M.min(axis=1))}   max {fmt4(M.max(axis=1))}   (archives: {M.shape[1]})")
        for q in QL:
            rec(pop, f"archive-weighted win {lab} (within-archive quartiles, mean over archives)", q, M.loc[q].mean(), M.shape[1])
            rec(pop, f"archive-weighted win {lab} (within-archive quartiles, min over archives)", q, M.loc[q].min(), M.shape[1])
            rec(pop, f"archive-weighted win {lab} (within-archive quartiles, max over archives)", q, M.loc[q].max(), M.shape[1])
        for ds in M.columns:
            for q in QL:
                rec(pop, f"win {lab} (within-archive quartiles)", f"{ds} {q}", M.loc[q, ds], (sub.dataset == ds).sum() // 4)
    S["aw"] = AW
    medians = sub.groupby("dataset")[["nse_timesfm", "nse_chronos", "nse_persistence", "nse_ar2", "tfm_s1", "pers_s1"]].median()
    am = medians.mean()
    say("  unweighted mean of per-archive medians vs basin-weighted pooled median (seventh-day TFM / Chronos / pers / AR(2); every-day TFM / pers):")
    say(f"    archive-weighted {am.nse_timesfm:.3f} / {am.nse_chronos:.3f} / {am.nse_persistence:.3f} / {am.nse_ar2:.3f}; {am.tfm_s1:.3f} / {am.pers_s1:.3f}")
    say(f"    basin-weighted   {sub.nse_timesfm.median():.3f} / {sub.nse_chronos.median():.3f} / {sub.nse_persistence.median():.3f} / {sub.nse_ar2.median():.3f}; "
        f"{sub.tfm_s1.median():.3f} / {sub.pers_s1.median():.3f}")
    for c in medians.columns:
        rec(pop, f"archive-weighted mean of per-archive medians {c}", "pooled", am[c], medians.shape[0])
        for ds in medians.index:
            rec(pop, f"median {c}", ds, medians.loc[ds, c], (sub.dataset == ds).sum())
    S["am"] = am
    # per-archive win rates (basin-weighted within archive)
    say("  per archive: TFM>pers 7th / Chr>pers 7th / TFM>AR2 7th / TFM>pers every-day (n)")
    for ds, g in sub.groupby("dataset"):
        vals = [win(g.nse_timesfm.values, g.nse_persistence.values), win(g.nse_chronos.values, g.nse_persistence.values),
                win(g.nse_timesfm.values, g.nse_ar2.values), win(g.tfm_s1.values, g.pers_s1.values)]
        say(f"    {ds:11s} " + "  ".join(f"{w_:5.1f}% ({n_})" for w_, n_ in vals))
        for lab, (w_, n_) in zip(["TFM>pers 7th", "Chr>pers 7th", "TFM>AR2 7th", "TFM>pers every-day"], vals):
            rec(pop, f"win {lab}", ds, w_, n_)
    # ---- prospective screen
    sc = screen(sub, pop)
    sf = screen(sub, pop, tau_fixed=TAU_ALL)
    say(f"  prospective screen (TimesFM iff pre-window rho_1 < tau; tau refitted leave-one-archive-out within the population; n={sc['n']}):")
    say("    tau: " + ", ".join(f"{k} {v:.3f}" for k, v in sc["taus"].items()))
    say(f"    median NSE screen {sc['med_screen']:.3f} | always persistence {sc['med_pers']:.3f} | always TimesFM {sc['med_tfm']:.3f}; "
        f"worse than persistence: screen {sc['worse_screen']:.1f}% vs always-TimesFM {sc['worse_tfm']:.1f}%; deploys TimesFM in {sc['deploy']:.1f}%")
    say(f"    flashiest quartile of pre-window rho_1 (n={sc['q1_n']}): screen {sc['q1_screen']:.3f} | persistence {sc['q1_pers']:.3f} | TimesFM {sc['q1_tfm']:.3f}")
    say(f"    with the ALL-BASIN thresholds: median screen {sf['med_screen']:.3f}, worse than persistence {sf['worse_screen']:.1f}%, Q1 screen {sf['q1_screen']:.3f}")
    for k in ["med_screen", "med_pers", "med_tfm", "worse_screen", "worse_tfm", "deploy"]:
        rec(pop, f"screen {k} (LOAO tau within population)", "pooled", sc[k], sc["n"])
        rec(pop, f"screen {k} (all-basin tau)", "pooled", sf[k], sf["n"])
    for k in ["q1_screen", "q1_pers", "q1_tfm"]:
        rec(pop, f"screen {k} (LOAO tau within population)", "Q1 pre-window", sc[k], sc["q1_n"])
    S["sc"] = sc
    SUMMARY[pop] = S

# ------------------------------------------------------------------ thresholded wins (P1, pooled quartiles)
say(f"\n{'=' * 100}\nThresholded wins, P1 (all basins), pooled rho_1 quartiles; dNSE = NSE_TimesFM - NSE_ref, PSS = 1 - MSE_TFM/MSE_ref")
d["q"] = pd.qcut(d.ac1, 4, labels=QL)
TR = []
for ref, stride, a, bb, pcol in [("persistence", "seventh-day", "nse_timesfm", "nse_persistence", "pss_tfm"),
                                 ("persistence", "every-day", "tfm_s1", "pers_s1", "pss_tfm_s1"),
                                 ("AR(2)", "seventh-day", "nse_timesfm", "nse_ar2", "pss_tfm_ar2"),
                                 ("AR(2)", "every-day", "tfm_s1", "ar2_s1", "pss_tfm_ar2_s1")]:
    say(f"\n  TimesFM vs {ref}, {stride}")
    say(f"  {'quartile':8s} {'n':>5s} {'>+0.01':>7s} {'>+0.02':>7s} {'PSS>.05':>8s} {'<-0.01':>7s} {'<-0.02':>7s} {'PSS<-.05':>9s} {'med dNSE':>9s} {'med PSS':>8s} {'win':>6s}")
    for q in QL + ["pooled"]:
        g = d if q == "pooled" else d[d.q == q]
        m = np.isfinite(g[a]) & np.isfinite(g[bb]); g = g[m]
        dn = (g[a] - g[bb]).values; ps = g[pcol].values
        r = dict(reference=ref, stride=stride, quartile=q, n=len(g),
                 gain_001=100 * np.mean(dn > 0.01), gain_002=100 * np.mean(dn > 0.02), gain_pss05=100 * np.mean(ps > 0.05),
                 loss_001=100 * np.mean(dn < -0.01), loss_002=100 * np.mean(dn < -0.02), loss_pss05=100 * np.mean(ps < -0.05),
                 median_dnse=np.median(dn), median_pss=np.median(ps), win=100 * np.mean(dn > 0))
        TR.append(r)
        say(f"  {q:8s} {r['n']:5d} {r['gain_001']:6.1f}% {r['gain_002']:6.1f}% {r['gain_pss05']:7.1f}% {r['loss_001']:6.1f}% {r['loss_002']:6.1f}% "
            f"{r['loss_pss05']:8.1f}% {r['median_dnse']:+9.3f} {r['median_pss']:+8.3f} {r['win']:5.1f}%")
TR = pd.DataFrame(TR)
TR.to_csv(RES / "review4_thresholds.csv", index=False)

# ------------------------------------------------------------------ complete-case AR(2)
say(f"\n{'=' * 100}\nComplete-case AR(2) (reviewer 4.4)")
say(f"  n with a finite AR(2) score among the {len(d)} benchmark basins: seventh-day {int(d.nse_ar2.notna().sum())}, every-day {int(d.ar2_s1.notna().sum())}")
# The paper's AR(2) analyses (ar_baseline_analysis.py, AR_BASELINE_REPORT.txt) join basin_attributes.csv to the AR
# CSVs and report n = 6,568: CAMELS-AUS 003303A is stored as "3303A" in basin_attributes.csv and as "003303A" in the
# result CSVs, so it drops out of that inner join. Its AR(2) score exists. Three accountings are compared:
#   (A) all basins with a score (true complete case, n = 6,569)
#   (B) the paper's join population (003303A dropped, n = 6,568)
#   (C) 003303A counted as a TimesFM loss (n = 6,569)
drop = (d.dataset == "CAMELS-AUS") & (d.basin_id == "003303A")
r = d[drop].iloc[0]
say(f"  basin missing from the paper's AR(2) join: {r.dataset} {r.basin_id} (rho_1 {r.ac1:.3f}, quartile {r.q}; seventh-day NSE TimesFM {r.nse_timesfm:.3f}, "
    f"AR(2) {r.nse_ar2:.3f}, persistence {r.nse_persistence:.3f}; every-day TimesFM {r.tfm_s1:.3f}, AR(2) {r.ar2_s1:.3f}) -- "
    f"TimesFM {'beats' if r.nse_timesfm > r.nse_ar2 else 'loses to'} AR(2) at the seventh-day stride, {'beats' if r.tfm_s1 > r.ar2_s1 else 'loses to'} it every day")
maxd = 0.0
for stride, a, bb in [("seventh-day", "nse_timesfm", "nse_ar2"), ("every-day", "tfm_s1", "ar2_s1")]:
    say(f"\n  {stride} TimesFM > AR(2):  group  (A) all n=6,569  (B) join n=6,568  (C) counted as loss  |  max |change| vs (A), points")
    groups = [("pooled", np.ones(len(d), bool))] + [(q, (d.q == q).values) for q in QL] + [(ds, (d.dataset == ds).values) for ds in DS]
    for lab, m in groups:
        g = d[m]
        A, nA = win(g[a].values, g[bb].values)
        gB = g[~drop[m].values]; B, nB = win(gB[a].values, gB[bb].values)
        C = 100 * np.mean((g[a].values > g[bb].values) & ~drop[m].values)
        ch = max(abs(B - A), abs(C - A)); maxd = max(maxd, ch)
        say(f"  {lab:12s} {A:6.1f}% ({nA:5d})  {B:6.1f}% ({nB:5d})  {C:6.1f}% ({len(g):5d})  |  {ch:.2f}")
        rec("P1 all basins", f"TFM>AR2 {stride} complete-case all", lab, A, nA)
        rec("P1 all basins", f"TFM>AR2 {stride} paper join (003303A dropped)", lab, B, nB)
        rec("P1 all basins", f"TFM>AR2 {stride} 003303A counted as loss", lab, C, len(g))
say(f"\n  maximal change in any TimesFM > AR(2) rate across the three accountings: {maxd:.2f} points")

pd.DataFrame(ROWS).to_csv(RES / "review4_populations.csv", index=False)
(RES / "REVIEW4_POPULATIONS.txt").write_text("\n".join(L) + "\n", encoding="utf-8")

# ------------------------------------------------------------------ LaTeX tables
HEAD = {"P1 all basins": "All basins", "P2 excluding CAMELS-BR": "Excl. BR", "P3 quality-curated CAMELS-BR + others": "Curated BR",
        "P4 contemporary and gap-free": "Contemp., gap-free"}


# Layout target: 468 pt text width (elsarticle preprint / article, 1-inch margins). Quartile entries are packed
# "Q1/Q2/Q3/Q4" without spaces; the unit (% or NSE) is stated in the block header, not repeated per cell.
def q4(vals):
    return "/".join(f"{v:.1f}" for v in vals)


def q4s(vals):
    return "/".join(f"{v:+.2f}" for v in vals)


pops = list(POPS)
HEAD = {"P1 all basins": "All", "P2 excluding CAMELS-BR": "Excl. BR", "P3 quality-curated CAMELS-BR + others": "Curated BR",
        "P4 contemporary and gap-free": "Contemp., gap-free"}
Q4H = " & ".join(QL)
T = ["\\footnotesize\\setlength{\\tabcolsep}{3.5pt}", "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
     "Population & $n$ & \\multicolumn{8}{l}{Q1 = flashiest $\\rho_1$ quartile; blocks: left / right four columns as stated} \\\\"]


def block(title, sub_l, sub_r, cells):
    """One block: title row, column-label row, four population rows. cells(p) -> list of 8 strings."""
    T.append(f"\\addlinespace\\multicolumn{{10}}{{l}}{{\\emph{{{title}}}}} \\\\")
    T.append(" & & " + sub_l + " & " + sub_r + " \\\\")
    for p in pops:
        T.append(f"{HEAD[p]} & {int(POPS[p].sum()):,} & " + " & ".join(cells(p)) + " \\\\")


M4 = ["nse_timesfm", "nse_chronos", "nse_persistence", "nse_ar2"]
block("Median NSE, seventh-day (left basin-weighted, right archive-weighted = mean of the archive medians)",
      "TFM & Chronos & Pers. & AR(2)", "TFM & Chronos & Pers. & AR(2)",
      lambda p: [f"{SUMMARY[p]['med_' + c]:.3f}" for c in M4] + [f"{SUMMARY[p]['am'][c]:.3f}" for c in M4])
# basin-weighted = pooled quartiles recomputed within the population; archive-weighted = within-archive quartiles,
# equal-weight mean over archives (state this in the caption)
for title, k in [("TimesFM $>$ persistence, seventh-day: win rate (\\%) (left basin-, right archive-weighted)", "tfm_pers_7"),
                 ("TimesFM $>$ persistence, every day: win rate (\\%) (left basin-, right archive-weighted)", "tfm_pers_1"),
                 ("Chronos $>$ persistence, seventh-day: win rate (\\%) (left basin-, right archive-weighted)", "chr_pers_7")]:
    block(title, Q4H, Q4H, lambda p, k=k: [f"{v:.1f}" for v in SUMMARY[p][k]] + [f"{v:.1f}" for v in SUMMARY[p]["aw"][k]])
T.append("\\addlinespace\\multicolumn{10}{l}{\\emph{TimesFM $>$ AR(2): win rate (\\%), pooled quartiles (left seventh-day, right every day)}} \\\\")
T.append(" & & " + Q4H + " & " + Q4H + " \\\\")
for p in pops:
    T.append(f"{HEAD[p]} & {int(POPS[p].sum()):,} & " + " & ".join(f"{v:.1f}" for v in SUMMARY[p]["tfm_ar2_7"] + SUMMARY[p]["tfm_ar2_1"]) + " \\\\")
T.append("\\addlinespace\\multicolumn{10}{l}{\\emph{Median PSS by quartile, seventh-day (left TimesFM, right Chronos)}} \\\\")
T.append(" & & " + Q4H + " & " + Q4H + " \\\\")
for p in pops:
    T.append(f"{HEAD[p]} & {int(POPS[p].sum()):,} & " + " & ".join(f"${v + 0.0:+.3f}$".replace("$-0.000$", "$+0.000$") for v in SUMMARY[p]["pss_tfm"] + SUMMARY[p]["pss_chr"]) + " \\\\")
# screen = TimesFM iff pre-window rho_1 < tau, tau leave-one-archive-out within the population (caption); n = basins with
# a pre-window rho_1. Columns: Spearman 7th / daily; median NSE screen / persistence; % worse than persistence for the
# screen / always-TimesFM; median NSE in the flashiest pre-window quartile, screen / persistence.
T.append("\\addlinespace\\multicolumn{10}{l}{\\emph{Spearman($\\rho_1$, NSE$_\\text{TFM}$); screen vs persistence: median NSE, \\% worse, Q1 median}} \\\\")
T.append(" & & $\\rho_S$ 7th & $\\rho_S$ daily & scr. & pers. & scr. & TFM & scr. & pers. \\\\")
for p in pops:
    s = SUMMARY[p]["sc"]
    T.append(f"{HEAD[p]} & {s['n']:,} & {SUMMARY[p]['sp7']:+.3f} & {SUMMARY[p]['sp1']:+.3f} & {s['med_screen']:.3f} & {s['med_pers']:.3f} & "
             f"{s['worse_screen']:.1f} & {s['worse_tfm']:.1f} & {s['q1_screen']:.3f} & {s['q1_pers']:.3f} \\\\")
T += ["\\bottomrule", "\\end{tabular}"]
(RES / "table_populations.tex").write_text("\n".join(T) + "\n", encoding="utf-8")

T = ["\\footnotesize\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{lrrrrrrrrr}", "\\toprule",
     " & & \\multicolumn{3}{c}{Gain, \\% of basins} & \\multicolumn{3}{c}{Loss, \\% of basins} & \\multicolumn{2}{c}{Median} \\\\",
     "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}",
     "Quartile, stride & $n$ & $\\Delta$NSE$>$.01 & $>$.02 & PSS$>$.05 & $\\Delta$NSE$<-$.01 & $<-$.02 & PSS$<-$.05 & $\\Delta$NSE & PSS \\\\", "\\midrule"]
for ref in ["persistence", "AR(2)"]:
    T.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{TimesFM vs {ref}}}}} \\\\")
    for q in QL + ["pooled"]:
        for stride, slab in [("seventh-day", "7th"), ("every-day", "daily")]:
            r = TR[(TR.reference == ref) & (TR.quartile == q) & (TR.stride == stride)].iloc[0]
            T.append(f"{q}, {slab} & {r.n:,} & {r.gain_001:.1f} & {r.gain_002:.1f} & {r.gain_pss05:.1f} & "
                     f"{r.loss_001:.1f} & {r.loss_002:.1f} & {r.loss_pss05:.1f} & ${r.median_dnse:+.3f}$ & ${r.median_pss:+.3f}$ \\\\")
    if ref == "persistence":
        T.append("\\addlinespace")
T += ["\\bottomrule", "\\end{tabular}"]
(RES / "table_thresholds.tex").write_text("\n".join(T) + "\n", encoding="utf-8")
print("[OK] REVIEW4_POPULATIONS.txt, review4_populations.csv, review4_thresholds.csv, table_populations.tex, table_thresholds.tex")
