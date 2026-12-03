#!/usr/bin/env python3
"""Review-4 point 3.5: selection policies with regret, historical-best selection, and a continuous blend.

Population and thresholds follow analysis/descriptor_model_and_policy.py / policy_ci.py (basins with a
512-observation pre-window context and TimesFM / persistence / AR(2) scores), but the PRIMARY block is
the every-day scoring (stride1_per_basin tfm_s1 / pers_s1 / ar2_s1); the seventh-day benchmark is the
second block. Thresholds are re-chosen leave-one-archive-out on each block's own outcomes.

Discrete policies: always-TimesFM; always-persistence; always-AR(2); rho_1 screen (TimesFM iff
rho1_pre < tau, else persistence); rho_1 screen with AR(2) fallback; historical best (persistence or
AR(2), whichever scored higher on the first 512 days; persistence when the AR(2) pre-score is undefined);
historical screen (TimesFM iff the pre-window persistence NSE < tau_h, else persistence); oracle (best of
the three per basin).
Continuous blends: Qhat_t = w Qhat_TFM,t + (1-w) Q_{t-1} with
  (a) w = clip((tau_hi - rho1_pre)/(tau_hi - tau_lo), 0, 1), (tau_lo, tau_hi) on a 0.60..1.00 grid (step 0.025)
      chosen leave-one-archive-out by pooled median NSE (the brief's 0.60..0.95 grid extended because tau_hi
      sits at the upper edge);
  (b) a fixed weight chosen leave-one-archive-out on a 0.05..0.95 grid; (c) the fixed w = 0.5 and the
      w = 1 / w = 0 limits as checks; and (a)-(c) with the context-fitted AR(2) in place of persistence.
Per-basin NSE of a blend is exact from the stored sufficient statistics (SSE is quadratic in w).
Statistics per policy: pooled median NSE, % of basins worse than persistence, median NSE in the flashiest
quartile of PROSPECTIVE memory, regret = oracle NSE - selected NSE (mean with every NSE floored at -1,
raw mean, median, % > 0.02), 95 % basin-bootstrap CIs (B = 2000) for the median NSE, the Q1 median and
the floored mean regret; paired bootstrap differences blend minus best discrete policy; per-archive
breakdown; the in-sample optimal fixed weight per prospective quartile and per archive.

Inputs : results/review4_prospective_predictors.csv (from analysis/review4_prospective_predictors.py)
Outputs: results/REVIEW4_POLICIES.txt, results/review4_policies.csv, results/table_policies_regret.tex
Usage  : python experiments/analysis/review4_policies.py   (CPU, ~1 min)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
B, SEED = 2000, 20261202
GRID = np.round(np.arange(0.60, 1.001, 0.025), 3)
PAIRS = [(lo, hi) for lo in GRID for hi in GRID if lo < hi]
WGRID = np.round(np.arange(0.05, 0.951, 0.05), 2)
FLOOR = -1.0
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def best_tau(x, win):
    grid = np.quantile(x, np.linspace(0.02, 0.98, 97))
    return float(grid[int(np.argmax([((x < t) == win).mean() for t in grid]))])


def blend_nse(S, w):
    """S = (A, B, C, SST) arrays; NSE of w*sim + (1-w)*base per basin."""
    A, Bc, C, SST = S
    return 1 - (A - 2 * w * Bc + w * w * C) / SST


def weights(rho, lo, hi):
    return np.clip((hi - rho) / (hi - lo), 0, 1)


def loao_blend(S, rho, arch):
    """(tau_lo, tau_hi) per held-out archive, chosen on the other five by pooled median NSE."""
    out, w_all, chosen = np.empty(len(rho)), np.empty(len(rho)), {}
    for ds in DS:
        te = arch == ds
        best = max(PAIRS, key=lambda p: np.median(blend_nse([s[~te] for s in S], weights(rho[~te], *p))))
        chosen[ds] = best
        w_all[te] = weights(rho[te], *best)
        out[te] = blend_nse([s[te] for s in S], w_all[te])
    return out, w_all, chosen


def loao_fixed(S, arch):
    out, chosen = np.empty(len(arch)), {}
    for ds in DS:
        te = arch == ds
        best = max(WGRID, key=lambda w: np.median(blend_nse([s[~te] for s in S], w)))
        chosen[ds] = best
        out[te] = blend_nse([s[te] for s in S], best)
    return out, chosen


df = pd.read_csv(RES / "review4_prospective_predictors.csv", dtype={"basin_id": str})
need = ["rho1_pre", "nse_pers_pre", "tfm_s1", "pers_s1", "ar2_s1", "tfm_csv", "pers_csv", "ar2_csv"]
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=need).reset_index(drop=True)
n = len(df)
arch = df.dataset.values
rho = df.rho1_pre.values
q1 = rho <= np.quantile(rho, 0.25)
quart = pd.qcut(df.rho1_pre, 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str).values
hist_pers = ~(df.nse_ar2_pre.values > df.nse_pers_pre.values)        # NaN AR(2) pre-score -> persistence
say(f"Population: {n} basins ({df.dataset.value_counts().reindex(DS).to_dict()}); flashiest prospective quartile n={int(q1.sum())} "
    f"(rho1_pre <= {np.quantile(rho, 0.25):.3f}); AR(2) pre-window score undefined in {int(df.nse_ar2_pre.isna().sum())} basins (historical best -> persistence there)")
rng = np.random.default_rng(SEED)
idx = rng.integers(0, n, size=(B, n))
iq = rng.integers(0, int(q1.sum()), size=(B, int(q1.sum())))
rows = []

for blk, ct, cp, ca, tp, ta in [("every day", "tfm_s1", "pers_s1", "ar2_s1", "s1p", "s1a"),
                                ("seventh day", "tfm_csv", "pers_csv", "ar2_csv", "s7p", "s7a")]:
    tfm, prs, ar2 = df[ct].values, df[cp].values, df[ca].values
    win = tfm > prs
    orc = np.maximum.reduce([tfm, prs, ar2])
    orcf = np.maximum(orc, FLOOR)
    say(f"\n{'=' * 100}\n=== Target block: {blk} (n={n}) ===")
    tau, tau_h = {}, {}
    for ds in DS:
        te = arch == ds
        tau[ds] = best_tau(rho[~te], win[~te])
        tau_h[ds] = best_tau(df.nse_pers_pre.values[~te], win[~te])
    say("LOAO thresholds, rho_1 screen (TimesFM iff rho1_pre < tau):           " + "  ".join(f"{d} {tau[d]:.3f}" for d in DS))
    say("LOAO thresholds, historical screen (TimesFM iff NSE_pers_pre < tau_h): " + "  ".join(f"{d} {tau_h[d]:.3f}" for d in DS))
    use = rho < df.dataset.map(tau).values
    use_h = df.nse_pers_pre.values < df.dataset.map(tau_h).values
    Sp = [df[f"{tp}_{k}"].values for k in ["A", "B", "C", "SST"]]
    Sa = [df[f"{ta}_{k}"].values for k in ["A", "B", "C", "SST"]]
    assert np.allclose(blend_nse(Sp, 1.0), tfm, atol=1e-6) and np.allclose(blend_nse(Sp, 0.0), prs, atol=1e-6)
    dev = np.abs(blend_nse(Sa, 0.0) - ar2)
    say(f"AR(2) recomputed on the identical targets vs the stored column: median |diff| {np.median(dev):.1e}, max {dev.max():.3f} "
        f"({int((dev > 1e-3).sum())} basins > 1e-3, near-singular contexts); the recomputed value is used so that the blend is internally consistent")
    ar2 = blend_nse(Sa, 0.0)
    orc = np.maximum.reduce([tfm, prs, ar2]); orcf = np.maximum(orc, FLOOR)
    bl_p, w_p, pair_p = loao_blend(Sp, rho, arch)
    bl_a, w_a, pair_a = loao_blend(Sa, rho, arch)
    fx_p, wfix_p = loao_fixed(Sp, arch)
    fx_a, wfix_a = loao_fixed(Sa, arch)
    pooled_p = max(PAIRS, key=lambda p: np.median(blend_nse(Sp, weights(rho, *p))))
    say(f"Blend w(rho1) TFM / pers., LOAO (tau_lo, tau_hi): " + "  ".join(f"{d} ({pair_p[d][0]:.3f},{pair_p[d][1]:.3f})" for d in DS)
        + f"; pooled in-sample best ({pooled_p[0]:.3f},{pooled_p[1]:.3f})")
    say(f"Blend w(rho1) TFM / AR(2), LOAO (tau_lo, tau_hi): " + "  ".join(f"{d} ({pair_a[d][0]:.3f},{pair_a[d][1]:.3f})" for d in DS))
    say(f"Blend w(rho1) TFM / pers. weights: w=1 in {100 * (w_p >= 1).mean():.1f}% of basins, w=0 in {100 * (w_p <= 0).mean():.1f}%, "
        f"0<w<1 in {100 * ((w_p > 0) & (w_p < 1)).mean():.1f}%, median w {np.median(w_p):.2f}")
    say(f"Fixed-weight blend, LOAO w: TFM / pers. " + " ".join(f"{d} {wfix_p[d]:.2f}" for d in DS) + " | TFM / AR(2) " + " ".join(f"{d} {wfix_a[d]:.2f}" for d in DS))
    P = {"always TimesFM": (tfm, np.ones(n, bool)),
         "always persistence": (prs, np.zeros(n, bool)),
         "always AR(2)": (ar2, np.zeros(n, bool)),
         "rho1 screen (TFM | pers.)": (np.where(use, tfm, prs), use),
         "rho1 screen (TFM | AR(2))": (np.where(use, tfm, ar2), use),
         "historical best (pers. vs AR(2), first 512 d)": (np.where(hist_pers, prs, ar2), np.zeros(n, bool)),
         "historical screen (TFM iff NSE_pers_pre < tau_h | pers.)": (np.where(use_h, tfm, prs), use_h),
         "blend w(rho1) TFM / pers., LOAO (tau_lo,tau_hi)": (bl_p, w_p > 0),
         "blend w(rho1) TFM / AR(2), LOAO (tau_lo,tau_hi)": (bl_a, w_a > 0),
         "blend fixed w (LOAO) TFM / pers.": (fx_p, np.ones(n, bool)),
         "blend fixed w (LOAO) TFM / AR(2)": (fx_a, np.ones(n, bool)),
         "blend fixed w = 0.5 TFM / pers.": (blend_nse(Sp, 0.5), np.ones(n, bool)),
         "blend fixed w = 0.5 TFM / AR(2)": (blend_nse(Sa, 0.5), np.ones(n, bool)),
         "oracle: best of TFM / pers. / AR(2)": (orc, tfm >= np.maximum(prs, ar2))}
    say(f"\n{'policy':58s} {'n':>5s} {'med NSE':>8s} {'95% CI':>15s} {'%<pers':>7s} {'Q1 med':>7s} {'95% CI':>15s} "
        f"{'mean regret*':>12s} {'95% CI':>17s} {'raw mean':>9s} {'med regret':>10s} {'%reg>.02':>8s} {'%TFM':>6s}")
    for k, (v, dep) in P.items():
        reg = orc - v
        regf = orcf - np.maximum(v, FLOOR)
        med = np.median(v[idx], 1); mq = np.median(v[q1][iq], 1); mr = regf[idx].mean(1)
        r = dict(block=blk, policy=k, unit="pooled", n=n, median_nse=np.median(v), median_nse_lo=np.percentile(med, 2.5), median_nse_hi=np.percentile(med, 97.5),
                 worse_pers_pct=100 * (v < prs).mean(), q1_median_nse=np.median(v[q1]), q1_lo=np.percentile(mq, 2.5), q1_hi=np.percentile(mq, 97.5),
                 mean_regret_floor=regf.mean(), mean_regret_floor_lo=np.percentile(mr, 2.5), mean_regret_floor_hi=np.percentile(mr, 97.5),
                 mean_regret_raw=reg.mean(), median_regret=np.median(reg), regret_gt_002_pct=100 * (reg > 0.02).mean(), deploy_tfm_pct=100 * dep.mean())
        rows.append(r)
        say(f"{k:58s} {n:5d} {r['median_nse']:8.3f} [{r['median_nse_lo']:.3f},{r['median_nse_hi']:.3f}] {r['worse_pers_pct']:7.1f} {r['q1_median_nse']:7.3f} "
            f"[{r['q1_lo']:.3f},{r['q1_hi']:.3f}] {r['mean_regret_floor']:12.4f} [{r['mean_regret_floor_lo']:+.4f},{r['mean_regret_floor_hi']:+.4f}] {r['mean_regret_raw']:9.3f} "
            f"{r['median_regret']:10.4f} {r['regret_gt_002_pct']:8.1f} {r['deploy_tfm_pct']:6.1f}")
        for ds in DS:
            m = arch == ds
            rows.append(dict(block=blk, policy=k, unit=ds, n=int(m.sum()), median_nse=np.median(v[m]), worse_pers_pct=100 * (v[m] < prs[m]).mean(),
                             q1_median_nse=np.median(v[m & q1]) if (m & q1).any() else np.nan, mean_regret_floor=regf[m].mean(), mean_regret_raw=reg[m].mean(),
                             median_regret=np.median(reg[m]), regret_gt_002_pct=100 * (reg[m] > 0.02).mean(), deploy_tfm_pct=100 * dep[m].mean()))
    say("  Q1 = flashiest quartile of PROSPECTIVE rho_1 (pooled). Regret = NSE of the per-basin best of TimesFM / persistence / AR(2) minus the policy's NSE; "
        "mean regret* = with every NSE floored at -1 (the raw mean is driven by a handful of basins with NSE in the hundreds below zero and is shown without a CI); "
        "%TFM = share of basins where TimesFM carries any weight.")

    disc = [k for k in P if not k.startswith("blend") and not k.startswith("oracle")]
    best = max(disc, key=lambda k: np.median(P[k][0]))
    say(f"\nBest discrete policy by pooled median NSE: '{best}'. Paired basin-bootstrap differences (blend minus best discrete; regret floored at -1):")
    for bk in ["blend w(rho1) TFM / pers., LOAO (tau_lo,tau_hi)", "blend w(rho1) TFM / AR(2), LOAO (tau_lo,tau_hi)",
               "blend fixed w (LOAO) TFM / pers.", "blend fixed w = 0.5 TFM / pers."]:
        a, b = P[bk][0], P[best][0]
        ra, rb = orcf - np.maximum(a, FLOOR), orcf - np.maximum(b, FLOOR)
        d_med = np.median(a[idx], 1) - np.median(b[idx], 1)
        d_q1 = np.median(a[q1][iq], 1) - np.median(b[q1][iq], 1)
        d_w = 100 * ((a[idx] < prs[idx]).mean(1) - (b[idx] < prs[idx]).mean(1))
        d_r = ra[idx].mean(1) - rb[idx].mean(1)
        say(f"  {bk}:")
        say(f"    median NSE {np.median(a) - np.median(b):+.4f} [{np.percentile(d_med, 2.5):+.4f},{np.percentile(d_med, 97.5):+.4f}]; "
            f"Q1 median {np.median(a[q1]) - np.median(b[q1]):+.4f} [{np.percentile(d_q1, 2.5):+.4f},{np.percentile(d_q1, 97.5):+.4f}]; "
            f"% worse than pers. {100 * ((a < prs).mean() - (b < prs).mean()):+.1f} pts [{np.percentile(d_w, 2.5):+.1f},{np.percentile(d_w, 97.5):+.1f}]; "
            f"mean regret* {ra.mean() - rb.mean():+.4f} [{np.percentile(d_r, 2.5):+.4f},{np.percentile(d_r, 97.5):+.4f}]")
    say("  Other paired differences (median NSE; Q1 median; mean regret*):")
    for a_k, b_k in [("rho1 screen (TFM | pers.)", "always persistence"), ("rho1 screen (TFM | pers.)", "always TimesFM"),
                     ("historical screen (TFM iff NSE_pers_pre < tau_h | pers.)", "always persistence"),
                     ("rho1 screen (TFM | pers.)", "historical screen (TFM iff NSE_pers_pre < tau_h | pers.)"),
                     ("historical best (pers. vs AR(2), first 512 d)", "always AR(2)"), ("historical best (pers. vs AR(2), first 512 d)", "always persistence"),
                     ("blend fixed w = 0.5 TFM / pers.", "blend w(rho1) TFM / pers., LOAO (tau_lo,tau_hi)"),
                     ("blend fixed w = 0.5 TFM / pers.", "oracle: best of TFM / pers. / AR(2)")]:
        a, b = P[a_k][0], P[b_k][0]
        ra, rb = orcf - np.maximum(a, FLOOR), orcf - np.maximum(b, FLOOR)
        d_med = np.median(a[idx], 1) - np.median(b[idx], 1); d_q1 = np.median(a[q1][iq], 1) - np.median(b[q1][iq], 1); d_r = ra[idx].mean(1) - rb[idx].mean(1)
        say(f"    {a_k} minus {b_k}: {np.median(a) - np.median(b):+.4f} [{np.percentile(d_med, 2.5):+.4f},{np.percentile(d_med, 97.5):+.4f}]; "
            f"{np.median(a[q1]) - np.median(b[q1]):+.4f} [{np.percentile(d_q1, 2.5):+.4f},{np.percentile(d_q1, 97.5):+.4f}]; "
            f"{ra.mean() - rb.mean():+.4f} [{np.percentile(d_r, 2.5):+.4f},{np.percentile(d_r, 97.5):+.4f}]")
    say(f"  Share of basins where the rho_1 screen and the historical screen make the same choice: {100 * (use == use_h).mean():.1f}%; "
        f"historical best picks persistence in {100 * hist_pers.mean():.1f}%")

    say(f"\nIn-sample optimal FIXED weight w* of the TFM / pers. blend (pooled median NSE), with the median NSE at w*, at w=0.5, at w=1 (TimesFM) and w=0 (persistence):")
    say(f"{'group':14s} {'n':>5s} {'w*':>5s} {'med@w*':>7s} {'med@0.5':>8s} {'TimesFM':>8s} {'pers.':>7s} {'% basins with blend(0.5) < pers.':>32s}")
    groups = [(f"quartile {qq}", quart == qq) for qq in ["Q1", "Q2", "Q3", "Q4"]] + [(d, arch == d) for d in DS] + [("pooled", np.ones(n, bool))]
    for g, m in groups:
        Sm = [s[m] for s in Sp]
        ws = max(np.round(np.arange(0.0, 1.001, 0.05), 2), key=lambda w: np.median(blend_nse(Sm, w)))
        b5 = blend_nse(Sm, 0.5)
        say(f"{g:14s} {int(m.sum()):5d} {ws:5.2f} {np.median(blend_nse(Sm, ws)):7.3f} {np.median(b5):8.3f} {np.median(tfm[m]):8.3f} {np.median(prs[m]):7.3f} {100 * (b5 < prs[m]).mean():32.1f}")
        rows.append(dict(block=blk, policy="in-sample optimal fixed w (TFM / pers.)", unit=g, n=int(m.sum()), median_nse=np.median(blend_nse(Sm, ws)),
                         worse_pers_pct=100 * (b5 < prs[m]).mean(), deploy_tfm_pct=100 * ws))

    say(f"\nPer archive ({blk}): median NSE / % worse than pers. / mean regret* / median regret")
    show = ["always TimesFM", "always persistence", "always AR(2)", "rho1 screen (TFM | pers.)", "historical screen (TFM iff NSE_pers_pre < tau_h | pers.)",
            "historical best (pers. vs AR(2), first 512 d)", "blend w(rho1) TFM / pers., LOAO (tau_lo,tau_hi)", "blend fixed w (LOAO) TFM / pers.",
            "blend fixed w = 0.5 TFM / pers.", "oracle: best of TFM / pers. / AR(2)"]
    say(f"{'policy':58s} " + " ".join(f"{d:>26s}" for d in DS))
    for k in show:
        v = P[k][0]; reg = orc - v; regf = orcf - np.maximum(v, FLOOR)
        cells = [f"{np.median(v[m]):.3f}/{100 * (v[m] < prs[m]).mean():4.1f}/{regf[m].mean():.3f}/{np.median(reg[m]):.3f}" for m in (arch == d for d in DS)]
        say(f"{k:58s} " + " ".join(f"{c:>26s}" for c in cells))

pd.DataFrame(rows).to_csv(RES / "review4_policies.csv", index=False)
(RES / "REVIEW4_POLICIES.txt").write_text("\n".join(L), encoding="utf-8")

# ------------------------------------------------------------------ LaTeX table: every-day block, pooled
T = pd.DataFrame(rows)
short = {"always TimesFM": "Always TimesFM", "always persistence": "Always persistence", "always AR(2)": "Always AR(2)",
         "rho1 screen (TFM | pers.)": r"$\rho_1$ screen $\to$ persistence", "rho1 screen (TFM | AR(2))": r"$\rho_1$ screen $\to$ AR(2)",
         "historical best (pers. vs AR(2), first 512 d)": "Historical best (pers.\\ vs AR(2))",
         "historical screen (TFM iff NSE_pers_pre < tau_h | pers.)": r"Historical screen (NSE$_{\rm pers}<\tau_h$)",
         "blend w(rho1) TFM / pers., LOAO (tau_lo,tau_hi)": r"Blend $w(\rho_1)$, TFM / pers.",
         "blend w(rho1) TFM / AR(2), LOAO (tau_lo,tau_hi)": r"Blend $w(\rho_1)$, TFM / AR(2)",
         "blend fixed w (LOAO) TFM / pers.": "Blend, fixed $w$ (LOAO), TFM / pers.", "blend fixed w (LOAO) TFM / AR(2)": "Blend, fixed $w$ (LOAO), TFM / AR(2)",
         "blend fixed w = 0.5 TFM / pers.": "Blend, $w=0.5$, TFM / pers.", "blend fixed w = 0.5 TFM / AR(2)": "Blend, $w=0.5$, TFM / AR(2)",
         "oracle: best of TFM / pers. / AR(2)": "Oracle (best of three)"}
T = T[(T.block == "every day") & (T.unit == "pooled") & T.policy.isin(short)]
ci = lambda lo, hi: f"[{lo:.3f}, {hi:.3f}]".replace("0.", ".")
out = [r"\begin{table}[htbp]", r"\centering\footnotesize\setlength{\tabcolsep}{2.5pt}",
       r"\caption{Selection policies scored on every day of the window (n = %s basins). Thresholds and blend parameters chosen leave-one-archive-out from first-512-observation statistics. Q1 = flashiest quartile of prospective $\rho_1$. Regret = NSE of the per-basin best of TimesFM (TFM), persistence (pers.) and AR(2) minus the policy's NSE, every NSE floored at $-1$; the last column is the share of basins with regret above 0.02 (unfloored). Brackets: 95\%% basin-bootstrap CIs (B = 2000).}" % f"{n:,}",
       r"\label{tab:policies_regret}",
       r"\begin{tabular}{@{}lrlrrrlr@{}}", r"\toprule",
       r"Policy & \multicolumn{2}{c}{Median NSE [95\% CI]} & $<$pers.\ (\%) & Q1 med. & \multicolumn{2}{c}{Mean regret [95\% CI]} & Regret$>$.02 (\%) \\", r"\midrule"]
for _, r in T.iterrows():
    out.append(f"{short[r.policy]} & {r.median_nse:.3f} & {ci(r.median_nse_lo, r.median_nse_hi)} & {r.worse_pers_pct:.1f} & {r.q1_median_nse:.3f} & "
               f"{r.mean_regret_floor:.3f} & {ci(r.mean_regret_floor_lo, r.mean_regret_floor_hi)} & {r.regret_gt_002_pct:.1f} \\\\")
    if r.policy in ("always AR(2)", "historical screen (TFM iff NSE_pers_pre < tau_h | pers.)", "blend fixed w = 0.5 TFM / AR(2)"):
        out.append(r"\midrule")
out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(RES / "table_policies_regret.tex").write_text("\n".join(out), encoding="utf-8")
print("[OK] REVIEW4_POLICIES.txt, review4_policies.csv, table_policies_regret.tex")
