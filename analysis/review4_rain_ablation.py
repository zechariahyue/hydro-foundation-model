#!/usr/bin/env python3
"""Review-4 rainfall-correction ablation (brief D): history-only vs forecast-day-only rainfall,
block-shuffled nulls, rain-day frequency.

Purpose. Answers review-4 points 5.2 (four matched residual corrections), 5.3 (does the value of
forecast-day rain follow memory?), 5.4 (rain-day frequency next to the rain-day error share) and
the "variance vs MSE" question, on the 1,230 CAMELS-US / CAMELS-AUS basins with daily
precipitation and the stored every-day TimesFM forecasts of rainfall_ceiling_v3.py.

Residual r_t = (obs_t - TimesFM_t) / mean flow (as rainfall_ceiling_test_v2.py). Four LINEAR
corrections of r_t, fitted on the first half of each basin's scored days and scored on the
second half, all with the same intercept + context covariates:
  M0  context only: sin/cos of day-of-year (1 and 2 cycles), Q_{t-1}/mu, (Q_{t-1}-Q_{t-2})/mu
  M1  M0 + historical rain only: P_{t-1}, P_{t-2}, P_{t-3}, sum P_{t-7..t-1}, sum P_{t-30..t-8}
  M2  M0 + observed forecast-day rain P_t only
  M3  M0 + both
Reported per basin: held-out reduction of the MEAN SQUARED residual, 1 - MSE(r - fit)/MSE(r), and
the held-out VARIANCE reduction, 1 - Var(r - fit)/Var(r) (the two differ by the squared mean,
i.e. the bias). Nulls for P_t in M2/M3: (a) unrestricted shuffle of P_t across the scored days,
(b) within-month block shuffle (whole calendar months of P_t exchanged among the same calendar
month of other years; preserves seasonality and within-month autocorrelation). Rain-day
frequency: share of scored days with P>1 mm / P<=0.1 mm / between, the share of each
forecaster's squared error on rain days, the concentration factor (error share / day share) and
the conditional MSE per rain day and per dry day for TimesFM, persistence and the context-fitted
AR(2). Lags are POSITIONAL in the gap-dropped series, as in v2 (US 0.5 % and AUS 11 % of
contexts contain a dropped day).

Inputs:  $CAMELS_DATA_DIR/<DS>/*.parquet (QObs(mm/d), prcp), results/timesfm_rainref_<DS>_perday.npz
Outputs: results/REVIEW4_RAIN_ABLATION.txt, results/review4_rain_ablation_per_basin.csv,
         results/table_rain_ablation.tex
Usage:   python experiments/analysis/review4_rain_ablation.py [--selfcheck]
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "models"))
import rainfall_ceiling_test_v2 as v2  # noqa: E402
from stride1_check_lib import ar2_all  # noqa: E402

RES, DATA, QCOL, CTX, LAST_YEARS = v2.RES, v2.DATA, v2.QCOL, v2.CTX, v2.LAST_YEARS
DS = ["CAMELS-US", "CAMELS-AUS"]
MODELS = ["M0", "M1", "M2", "M3"]
NULLS = ["M2_shuf", "M3_shuf", "M2_blk", "M3_blk"]
SEED = 0
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def load_with_precip_dates(ds):
    """v2.load_with_precip, but keeps the calendar dates of the retained rows."""
    out = {}
    for pf in sorted((DATA / ds).glob("*.parquet")):
        try:
            df = pd.read_parquet(pf)
        except Exception:
            continue
        if QCOL not in df.columns or "prcp" not in df.columns or not isinstance(df.index, pd.DatetimeIndex):
            continue
        n_keep = int(LAST_YEARS * 365.25)
        degenerate = df.index.normalize().nunique() < 0.5 * len(df)
        df = df.iloc[-n_keep:] if degenerate else df[df.index > df.index.max() - pd.Timedelta(days=n_keep)]
        q = pd.to_numeric(df[QCOL], errors="coerce")
        p = pd.to_numeric(df["prcp"], errors="coerce")
        m = q.notna() & p.notna() & (q >= 0)
        if m.sum() >= CTX + 200:
            out[pf.stem] = (q[m].to_numpy(np.float64), p[m].to_numpy(np.float64), df.index[m.to_numpy()])
    return out


def lagsum(p, idx, a, b):
    """sum of p[t-b .. t-a] for each t in idx (positional)."""
    c = np.concatenate([[0.0], np.cumsum(p)])
    return c[idx - a + 1] - c[idx - b]


def design(p, q, dates, idx, mu):
    doy = dates[idx].dayofyear.to_numpy() / 365.25 * 2 * np.pi
    ctx = np.column_stack([np.sin(doy), np.cos(doy), np.sin(2 * doy), np.cos(2 * doy),
                           q[idx - 1] / mu, (q[idx - 1] - q[idx - 2]) / mu])
    hist = np.column_stack([p[idx - 1], p[idx - 2], p[idx - 3], lagsum(p, idx, 1, 7), lagsum(p, idx, 8, 30)])
    return ctx, hist, p[idx]


def fit_score(r, X):
    """OLS with intercept on the first half; held-out MSE and variance reduction on the second half."""
    h = len(r) // 2
    A = np.column_stack([np.ones(h), X[:h]])
    beta, *_ = np.linalg.lstsq(A, r[:h], rcond=None)
    e = r[h:] - np.column_stack([np.ones(len(r) - h), X[h:]]) @ beta
    y = r[h:]
    return 1 - np.mean(e ** 2) / np.mean(y ** 2), 1 - np.var(e) / np.var(y)


def block_shuffle(P0, dates_idx, rng):
    """Exchange whole calendar months of P0 among the same calendar month of other years
    (random non-zero cyclic shift of the year blocks; np.resize bridges unequal block lengths)."""
    out = P0.copy()
    ym = pd.DataFrame({"y": dates_idx.year, "m": dates_idx.month, "i": np.arange(len(P0))})
    for _, g in ym.groupby("m"):
        blocks = [grp.i.to_numpy() for _, grp in g.groupby("y")]
        k = len(blocks)
        if k < 2:
            continue
        s = rng.integers(1, k)
        for j, tgt in enumerate(blocks):
            src = blocks[(j + s) % k]
            out[tgt] = np.resize(P0[src], len(tgt))
    return out


def analyse_basin(bid, ds, q, p, dates, sim, idx, rng):
    obs, pers = q[idx], q[idx - 1]
    mu = obs.mean()
    P0 = p[idx]
    wet, dry = P0 > 1.0, P0 <= 0.1
    if mu <= 0 or wet.sum() < 40 or dry.sum() < 40:
        return None
    ar2 = ar2_all(q, idx)
    r = (obs - sim) / mu
    ctx, hist, pt = design(p, q, dates, idx, mu)
    pt_shuf = rng.permutation(pt)
    pt_blk = block_shuffle(pt, dates[idx], rng)
    X = {"M0": ctx, "M1": np.column_stack([ctx, hist]), "M2": np.column_stack([ctx, pt]),
         "M3": np.column_stack([ctx, hist, pt]),
         "M2_shuf": np.column_stack([ctx, pt_shuf]), "M3_shuf": np.column_stack([ctx, hist, pt_shuf]),
         "M2_blk": np.column_stack([ctx, pt_blk]), "M3_blk": np.column_stack([ctx, hist, pt_blk])}
    row = dict(dataset=ds, basin_id=bid, n=len(idx), n_test=len(idx) - len(idx) // 2,
               ac1=float(pd.Series(q).autocorr(1)), nse_tfm=v2.nse(obs, sim), nse_pers=v2.nse(obs, pers),
               nse_ar2=v2.nse(obs, ar2))
    for k, Xk in X.items():
        row[f"mse_red_{k}"], row[f"var_red_{k}"] = fit_score(r, Xk)
    row["inc_fd_given_hist"] = row["mse_red_M3"] - row["mse_red_M1"]      # M3 - M1
    row["inc_fd_alone"] = row["mse_red_M2"] - row["mse_red_M0"]           # M2 - M0
    row["inc_hist_alone"] = row["mse_red_M1"] - row["mse_red_M0"]         # M1 - M0
    row["inc_both"] = row["mse_red_M3"] - row["mse_red_M0"]               # M3 - M0
    row["inc_fd_given_hist_null_shuf"] = row["mse_red_M3_shuf"] - row["mse_red_M1"]
    row["inc_fd_given_hist_null_blk"] = row["mse_red_M3_blk"] - row["mse_red_M1"]
    row["inc_fd_alone_null_shuf"] = row["mse_red_M2_shuf"] - row["mse_red_M0"]
    row["inc_fd_alone_null_blk"] = row["mse_red_M2_blk"] - row["mse_red_M0"]
    h = len(r) // 2
    row["test_bias_share"] = r[h:].mean() ** 2 / np.mean(r[h:] ** 2)    # squared mean / MSE of the raw test residual
    # rain-day frequency and conditional error
    row["frac_wet"], row["frac_dry"] = wet.mean(), dry.mean()
    row["frac_mid"] = 1 - row["frac_wet"] - row["frac_dry"]
    for m, s in (("tfm", sim), ("pers", pers), ("ar2", ar2)):
        se = (obs - s) ** 2
        row[f"sse_share_wet_{m}"] = se[wet].sum() / se.sum()
        row[f"conc_{m}"] = row[f"sse_share_wet_{m}"] / row["frac_wet"]
        row[f"mse_wet_{m}"] = se[wet].mean() / mu ** 2
        row[f"mse_dry_{m}"] = se[dry].mean() / mu ** 2
    return row


def selfcheck():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 3)); r = X @ np.array([1.0, -2.0, 0.5]) + 0.3
    m, v = fit_score(r, X)
    assert m > 0.999 and v > 0.999, (m, v)
    d = pd.date_range("2010-01-01", periods=1000)
    P = rng.exponential(size=1000)
    Ps = block_shuffle(P, d, rng)
    for mth in range(1, 13):
        a, b = np.sort(P[d.month == mth]), np.sort(Ps[d.month == mth])
        assert len(a) == len(b) and not np.array_equal(P[d.month == mth], Ps[d.month == mth])
    print("[selfcheck OK]")


def pct(x):
    return f"{100 * np.nanmedian(x):6.1f}"


def main():
    rng = np.random.default_rng(SEED)
    rows = []
    for ds in DS:
        basins = load_with_precip_dates(ds)
        z = np.load(RES / f"timesfm_rainref_{ds}_perday.npz")
        for bid in sorted(basins):
            if f"{bid}__sim" not in z.files:
                continue
            q, p, dates = basins[bid]
            sim, idx = z[f"{bid}__sim"].astype(np.float64), z[f"{bid}__idx"]
            assert idx[-1] < len(q) and idx[0] >= CTX, (ds, bid)
            row = analyse_basin(bid, ds, q, p, dates, sim, idx, rng)
            if row:
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "review4_rain_ablation_per_basin.csv", index=False)

    qs = df.ac1.quantile([0.25, 0.5, 0.75]).values
    df["q"] = pd.cut(df.ac1, [-np.inf, *qs, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
    G = list(df.groupby("q", observed=True)) + [("ALL", df)] + list(df.groupby("dataset"))
    say(f"REVIEW4 RAIN ABLATION -- {len(df)} basins ({df.groupby('dataset').size().to_dict()}), every-day TimesFM points,")
    say(f"fit on first half / scored on second half (median test n = {df.n_test.median():.0f} days); medians of per-basin values.")
    say(f"Quartiles = rho_1 quartiles of this subset (Q1 flashiest); cut points {qs.round(3).tolist()}.")

    say("\n(1) HELD-OUT REDUCTION OF MEAN SQUARED RESIDUAL (%), relative to the raw TimesFM residual")
    say(f"{'bin':10s} {'n':>5s} {'rho1':>6s} | {'M0 ctx':>7s} {'M1 +hist':>8s} {'M2 +Pt':>7s} {'M3 both':>8s} | "
        f"{'M2-M0':>6s} {'M3-M1':>6s} {'M1-M0':>6s} {'M3-M0':>6s} | {'M3shuf':>6s} {'M3blk':>6s} {'M2shuf':>6s} {'M2blk':>6s}")
    for b, g in G:
        say(f"{str(b):10s} {len(g):5d} {g.ac1.median():6.3f} | {pct(g.mse_red_M0):>7s} {pct(g.mse_red_M1):>8s} {pct(g.mse_red_M2):>7s} {pct(g.mse_red_M3):>8s} | "
            f"{pct(g.inc_fd_alone):>6s} {pct(g.inc_fd_given_hist):>6s} {pct(g.inc_hist_alone):>6s} {pct(g.inc_both):>6s} | "
            f"{pct(g.mse_red_M3_shuf):>6s} {pct(g.mse_red_M3_blk):>6s} {pct(g.mse_red_M2_shuf):>6s} {pct(g.mse_red_M2_blk):>6s}")
    say("Null increments (P_t replaced): M3null-M1 shuf / blk ; M2null-M0 shuf / blk")
    for b, g in G:
        say(f"{str(b):10s} {len(g):5d} | {pct(g.inc_fd_given_hist_null_shuf):>6s} {pct(g.inc_fd_given_hist_null_blk):>6s} ; "
            f"{pct(g.inc_fd_alone_null_shuf):>6s} {pct(g.inc_fd_alone_null_blk):>6s}")
    say("Share of basins where the increment exceeds its block-shuffled null (M3-M1 > M3blk-M1):")
    for b, g in G:
        say(f"{str(b):10s} {len(g):5d} | {100 * (g.inc_fd_given_hist > g.inc_fd_given_hist_null_blk).mean():5.1f} %")

    say("\n(1b) HELD-OUT VARIANCE reduction (%) for comparison with the MSE reduction (same fits)")
    say(f"{'bin':10s} {'n':>5s} | {'M0':>7s} {'M1':>7s} {'M2':>7s} {'M3':>7s} | bias share of raw test MSE (mean^2/MSE)")
    for b, g in G:
        say(f"{str(b):10s} {len(g):5d} | {pct(g.var_red_M0):>7s} {pct(g.var_red_M1):>7s} {pct(g.var_red_M2):>7s} {pct(g.var_red_M3):>7s} | {pct(g.test_bias_share):>6s} %")

    say("\n(2) RAIN-DAY FREQUENCY AND CONDITIONAL ERROR (P>1 mm rain day, P<=0.1 mm dry day)")
    say(f"{'bin':10s} {'n':>5s} | {'days wet':>8s} {'dry':>6s} {'mid':>6s} | SSE share on rain days TFM/pers/AR2 | conc. factor TFM/pers/AR2 | "
        f"MSE per rain day TFM/pers/AR2 | MSE per dry day TFM/pers/AR2 (per mean flow^2)")
    for b, g in G:
        say(f"{str(b):10s} {len(g):5d} | {pct(g.frac_wet):>7s}% {pct(g.frac_dry):>5s}% {pct(g.frac_mid):>5s}% | "
            f"{pct(g.sse_share_wet_tfm):>5s}/{pct(g.sse_share_wet_pers):>5s}/{pct(g.sse_share_wet_ar2):>5s} % | "
            f"{g.conc_tfm.median():4.2f}/{g.conc_pers.median():4.2f}/{g.conc_ar2.median():4.2f} | "
            f"{g.mse_wet_tfm.median():.4f}/{g.mse_wet_pers.median():.4f}/{g.mse_wet_ar2.median():.4f} | "
            f"{g.mse_dry_tfm.median():.5f}/{g.mse_dry_pers.median():.5f}/{g.mse_dry_ar2.median():.5f}")
    say("Rain-day / dry-day MSE ratio (median of per-basin ratios) TFM/pers/AR2:")
    for b, g in G:
        say(f"{str(b):10s} {len(g):5d} | {(g.mse_wet_tfm / g.mse_dry_tfm).median():6.1f} / {(g.mse_wet_pers / g.mse_dry_pers).median():6.1f} / {(g.mse_wet_ar2 / g.mse_dry_ar2).median():6.1f}")
    say("TimesFM / persistence MSE on rain days | dry days (median of per-basin ratios):")
    for b, g in G:
        say(f"{str(b):10s} {len(g):5d} | {(g.mse_wet_tfm / g.mse_wet_pers).median():5.2f} | {(g.mse_dry_tfm / g.mse_dry_pers).median():5.2f}")

    say("\n(3) MEMORY vs RECOVERABLE RAINFALL VALUE: Spearman(rho_1, increment), n")
    for name, col in (("M3-M1 (P_t given history)", "inc_fd_given_hist"), ("M2-M0 (P_t alone)", "inc_fd_alone"),
                      ("M1-M0 (history alone)", "inc_hist_alone"), ("M3-M0 (both)", "inc_both"), ("M3 total", "mse_red_M3")):
        parts = []
        for lab, g in [("pooled", df)] + list(df.groupby("dataset")):
            rr = stats.spearmanr(g.ac1, g[col], nan_policy="omit")
            parts.append(f"{lab} {rr[0]:+.3f} (p={rr[1]:.1e}, n={len(g)})")
        say(f"  {name:26s}: " + "; ".join(parts))
    say("Quartile medians of M3-M1 / M2-M0 (%), by archive:")
    for ds, g in df.groupby("dataset"):
        say(f"  {ds:10s} " + " ".join(f"{b}: {pct(gg.inc_fd_given_hist).strip()}/{pct(gg.inc_fd_alone).strip()} (n={len(gg)})"
                                       for b, gg in g.groupby("q", observed=True)))

    # LaTeX table
    tex = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
           r"\caption{Rainfall-correction ablation on the 1,230 CAMELS-US and CAMELS-AUS basins with daily precipitation (every-day TimesFM "
           r"points; linear corrections of the mean-flow-normalised residual fitted on the first half of each basin's days and scored on the "
           r"second half; medians of per-basin values; Q1 = flashiest $\rho_1$ quartile of the subset). Top: held-out reduction of the mean "
           r"squared residual (\%) for the context-only model M0 (day-of-year harmonics, $Q_{t-1}$, $Q_{t-1}-Q_{t-2}$), M1 = M0 + rainfall to "
           r"$t-1$, M2 = M0 + forecast-day rainfall $P_t$, M3 = M0 + both; the increments M2$-$M0 and M3$-$M1 isolate $P_t$; the two null columns "
           r"give M3 with $P_t$ replaced by an unrestricted shuffle and by a within-month block shuffle. Bottom: share of scored days with "
           r"$P_t>1$\,mm, share of each forecaster's squared error on those days, and the concentration factor (error share / day share).}",
           r"\label{tab:rain_ablation}", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrrrrr}", r"\toprule",
           r"Bin & $n$ & $\rho_1$ & M0 & M1 & M2 & M3 & M2$-$M0 & M3$-$M1 & M3 shuf.\ & M3 block \\", r"\midrule"]
    for b, g in list(df.groupby("q", observed=True)) + [("All", df)]:
        tex.append(f"{b} & {len(g)} & {g.ac1.median():.3f} & {pct(g.mse_red_M0).strip()} & {pct(g.mse_red_M1).strip()} & {pct(g.mse_red_M2).strip()} & "
                   f"{pct(g.mse_red_M3).strip()} & {pct(g.inc_fd_alone).strip()} & {pct(g.inc_fd_given_hist).strip()} & "
                   f"{pct(g.mse_red_M3_shuf).strip()} & {pct(g.mse_red_M3_blk).strip()} \\\\")
    tex += [r"\midrule", r"\multicolumn{11}{l}{\emph{Rain-day frequency (\% of days), error share (\%) and concentration factor: TimesFM / persistence / AR(2)}} \\",
            r"Bin & $n$ & $P_t>1$ & $P_t\le0.1$ & \multicolumn{3}{c}{SSE share, rain days} & \multicolumn{3}{c}{concentration} & \\", r"\midrule"]
    for b, g in list(df.groupby("q", observed=True)) + [("All", df)]:
        tex.append(f"{b} & {len(g)} & {pct(g.frac_wet).strip()} & {pct(g.frac_dry).strip()} & \\multicolumn{{3}}{{c}}{{{pct(g.sse_share_wet_tfm).strip()} / "
                   f"{pct(g.sse_share_wet_pers).strip()} / {pct(g.sse_share_wet_ar2).strip()}}} & \\multicolumn{{3}}{{c}}{{{g.conc_tfm.median():.2f} / "
                   f"{g.conc_pers.median():.2f} / {g.conc_ar2.median():.2f}}} & \\\\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "table_rain_ablation.tex").write_text("\n".join(tex), encoding="utf-8")
    (RES / "REVIEW4_RAIN_ABLATION.txt").write_text("\n".join(L), encoding="utf-8")
    print("[OK] REVIEW4_RAIN_ABLATION.txt, review4_rain_ablation_per_basin.csv, table_rain_ablation.tex")


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        selfcheck()
    else:
        main()
