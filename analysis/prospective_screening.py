#!/usr/bin/env python3
"""
Is the memory screening rule PROSPECTIVE?

The controls analysis computes rho_1 on the whole five-year evaluation window, i.e.
concurrently with the scored forecasts. The Letter's practical claim is that a basin can be
screened in advance from a short record, so here rho_1 is recomputed from the FIRST 512 days
of the window only. Those days are context for the first forecast and contain no scored
target (the first target is day 513), so the predictor and the outcome are disjoint in time.

Reports, pooled and leave-one-archive-out:
  * rank agreement between pre-window rho_1 and whole-window rho_1
  * Spearman(pre-window rho_1, TimesFM NSE) and quartile win rates over persistence
  * a one-threshold rule "use TimesFM iff rho_1 < tau", tau chosen on the OTHER five archives
Writes experiments/results/PROSPECTIVE_SCREENING.txt and prospective_screening.csv.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import run_foundation_models as rfm  # loader incl. the CAMELS-BR positional fallback

RES = Path(__file__).resolve().parents[1] / "results"
DATASETS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
CTX = 512
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def norm_ids(d):
    us = d.dataset == "CAMELS-US"
    d.loc[us, "bid"] = d.loc[us, "bid"].astype(str).str.zfill(8)
    la = d.dataset == "LamaH-CE"
    d.loc[la, "bid"] = d.loc[la, "bid"].astype(str).str.replace("ID_", "", regex=False)
    return d


def rule_accuracy(rho, win, tau):
    """Rule: deploy TimesFM iff rho < tau. Correct when that matches who actually won."""
    return float(((rho < tau) == win).mean())


def best_tau(rho, win):
    grid = np.quantile(rho, np.linspace(0.02, 0.98, 97))
    return float(grid[int(np.argmax([rule_accuracy(rho, win, t) for t in grid]))])


if __name__ == "__main__":
    rows = []
    for ds in DATASETS:
        for bid, s in rfm.load_basin_series(ds, last_years=5).items():
            q = s.values.astype(float)
            if len(q) < CTX + 1:
                continue
            rows.append({"dataset": ds, "bid": str(bid),
                         "ac1_pre": pd.Series(q[:CTX]).autocorr(1)})
    pre = norm_ids(pd.DataFrame(rows))
    attr = norm_ids(pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str}))
    df = attr.merge(pre, on=["dataset", "bid"], how="inner").replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["ac1_pre", "ac1", "nse_timesfm", "nse_persistence"])
    df["win"] = df.nse_timesfm > df.nse_persistence
    df["win_chr"] = df.nse_chronos > df.nse_persistence
    say(f"Basins with a pre-window rho_1: {len(df)} of {len(attr)}")

    r = stats.spearmanr(df.ac1_pre, df.ac1)
    say(f"Spearman(pre-window rho_1, whole-window rho_1) = {r[0]:+.3f}")
    r = stats.spearmanr(df.ac1_pre, df.nse_timesfm)
    say(f"Spearman(pre-window rho_1, TimesFM NSE on later targets) = {r[0]:+.3f}  "
        f"(whole-window: {stats.spearmanr(df.ac1, df.nse_timesfm)[0]:+.3f})")

    say("\nQuartiles of PRE-WINDOW rho_1: % basins beating persistence on the later targets")
    df["q"] = pd.qcut(df.ac1_pre, 4, labels=["Q1 flashiest", "Q2", "Q3", "Q4 damped"])
    for q, g in df.groupby("q", observed=True):
        say(f"  {str(q):13s} n={len(g):5d} rho1_pre={g.ac1_pre.median():.2f}  "
            f"TimesFM {100*g.win.mean():5.1f}%   Chronos {100*g.win_chr.mean():5.1f}%")

    auc = stats.mannwhitneyu(-df.ac1_pre[df.win], -df.ac1_pre[~df.win]).statistic / (
        df.win.sum() * (~df.win).sum())
    say(f"\nAUC of (low pre-window rho_1) for 'TimesFM beats persistence' = {auc:.3f}")

    tau_all = best_tau(df.ac1_pre.values, df.win.values)
    say(f"Pooled best threshold tau = {tau_all:.3f}: accuracy {100*rule_accuracy(df.ac1_pre.values, df.win.values, tau_all):.1f}% "
        f"(always-TimesFM {100*df.win.mean():.1f}%, always-persistence {100*(~df.win).mean():.1f}%)")

    say("\nLeave-one-archive-out (tau chosen on the other five archives):")
    hits, n = 0.0, 0
    chosen = np.empty(len(df))
    for ds in DATASETS:
        te = (df.dataset == ds).values
        tau = best_tau(df.ac1_pre.values[~te], df.win.values[~te])
        acc = rule_accuracy(df.ac1_pre.values[te], df.win.values[te], tau)
        base = max(df.win.values[te].mean(), 1 - df.win.values[te].mean())
        use = df.ac1_pre.values[te] < tau
        chosen[te] = np.where(use, df.nse_timesfm.values[te], df.nse_persistence.values[te])
        say(f"  {ds:11s} n={te.sum():5d} tau={tau:.3f} accuracy={100*acc:5.1f}%  "
            f"(best constant choice {100*base:5.1f}%)  TimesFM used in {100*use.mean():5.1f}%")
        hits += acc * te.sum(); n += te.sum()
    say(f"  pooled out-of-archive accuracy = {100*hits/n:.1f}%")
    say(f"  median NSE: rule {np.median(chosen):.3f} | always TimesFM {df.nse_timesfm.median():.3f} "
        f"| always persistence {df.nse_persistence.median():.3f}")
    worse = (chosen < df.nse_persistence.values).mean()
    say(f"  basins where the rule's choice is worse than persistence: {100*worse:.1f}% "
        f"(always TimesFM: {100*(~df.win).mean():.1f}%)")

    df[["dataset", "bid", "ac1", "ac1_pre", "nse_timesfm", "nse_chronos", "nse_persistence"]].to_csv(
        RES / "prospective_screening.csv", index=False)
    (RES / "PROSPECTIVE_SCREENING.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] wrote {RES / 'PROSPECTIVE_SCREENING.txt'}")
