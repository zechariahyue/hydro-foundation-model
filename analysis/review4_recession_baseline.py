"""Recession-extrapolation references for the every-day TimesFM comparison (review 4, points 3.4 / 3.9).

A dry day is not necessarily a recession day, and persistence is not a recession model. This script
adds three context-fitted references, refit for every target on its own 512-observation context
exactly as the AR(2) is (context for target idx = q[idx-512:idx]):
  R1  exponential recession  Qhat_{t+1} = Q_t exp(-k), k = median over the context's falling days
      (Q_t < Q_{t-1}, both > 0) of ln(Q_{t-1}/Q_t); fewer than 10 falling days -> k = 0 (= persistence).
  R2  nonlinear storage-discharge dQ/dt = -a Q^b: OLS of ln(Q_{t-1}-Q_t) on ln Q_{t-1} over the falling
      days; Qhat_{t+1} = max(Q_t - a Q_t^b, 0); falls back to R1 if < 10 points, b outside [0, 3] or
      the regressor is constant.
  R3  recession-or-persistence hybrid: R1 if the last context day was falling (Q_t < Q_{t-1}), else Q_t.
R1 and R2 always predict a fall (or no change) and so can never forecast a rise; R3 exists for that
reason. All are scored on the identical every-day targets of timesfm_s1_<DS>_perday.npz, with
persistence q[idx-1] and the context AR(2) (stride1_check_lib.ar2_all) recomputed on the same days,
and once more at the seventh-day benchmark targets (offset 0) for comparability with Tables 1-2.
Second part: on the 1,230 CAMELS-US / CAMELS-AUS precipitation basins (timesfm_rainref_<DS>_perday.npz,
precipitation joined as in rainfall_ceiling_test_v2.load_with_precip) the per-basin MAE ratio of
TimesFM to R1 / R2 / R3 / persistence / AR(2) on dry days (P <= 0.1 mm), rain days (P > 1 mm), rise days
(obs > yesterday) and recession days (obs < yesterday), plus the post-peak recession days of
rain_event_validation.py (two days after a local maximum above the 95th percentile).

Inputs : experiments/results/timesfm_s1_<DS>_perday.npz, timesfm_rainref_<DS>_perday.npz,
         stride1_per_basin.csv (pooled rho_1 quartile `q`), processed parquets via load_basin_series.
Outputs: experiments/results/REVIEW4_RECESSION.txt, review4_recession_per_basin.csv,
         review4_recession_rain_per_basin.csv, table_recession.tex
Usage  : python experiments/analysis/review4_recession_baseline.py   (CPU, ~10 min; deterministic, no sampling)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "models"))
from run_foundation_models import load_basin_series  # noqa: E402
from stride1_check_lib import ar2_all  # noqa: E402
import rainfall_ceiling_test_v2 as v2  # noqa: E402

RES = HERE.parent / "results"
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
CTX, MIN_FALL = 512, 10
RAIN_REFS = ["pers", "r1", "r2", "r3", "ar2"]       # references in the rain-subset day-type table (R2 added, review 6)
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def recession_all(q, idx):
    """Vectorised R1 / R2 / R3 one-step forecasts for the targets in idx (context q[idx-512:idx])."""
    W = sliding_window_view(q, CTX)[idx - CTX]                  # (n_t, 512)
    prev, cur = W[:, :-1], W[:, 1:]
    fall = (cur < prev) & (cur > 0) & (prev > 0)
    nf = fall.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(fall, np.log(prev / cur), np.nan)
        k = np.nanmedian(np.where(nf[:, None] > 0, r, 0.0), axis=1)   # rows with nf == 0 -> 0
    k = np.where(nf >= MIN_FALL, k, 0.0)
    qt = W[:, -1]
    r1 = qt * np.exp(-k)
    # R2: ln(dQ) = ln a + b ln Q_{t-1} on falling days
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):   # degenerate fits overflow and are masked by `ok`
        x = np.where(fall, np.log(prev), 0.0)
        y = np.where(fall, np.log(prev - cur), 0.0)
        n = np.maximum(nf, 1)
        mx, my = x.sum(1) / n, y.sum(1) / n
        sxx = (np.where(fall, (x - mx[:, None]) ** 2, 0.0)).sum(1)
        sxy = (np.where(fall, (x - mx[:, None]) * (y - my[:, None]), 0.0)).sum(1)
        b = sxy / sxx
        lna = my - b * mx
        r2 = np.maximum(qt - np.exp(lna) * np.power(qt, b), 0.0)
    ok = (nf >= MIN_FALL) & (sxx > 0) & np.isfinite(b) & (b >= 0) & (b <= 3) & np.isfinite(r2)
    r2 = np.where(ok, r2, r1)
    r3 = np.where(qt < W[:, -2], r1, qt)
    return r1, r2, r3, k, ok


def selfcheck():
    """Loop reference on one synthetic series: the vectorised forecasts must match a plain re-fit."""
    rng = np.random.default_rng(0)
    q = np.abs(np.cumsum(rng.normal(size=1500))) + 1 + rng.random(1500)
    idx = np.array([512, 700, 1499])
    r1, r2, r3, k, ok = recession_all(q, idx)
    for j, t in enumerate(idx):
        c = q[t - CTX:t]
        f = (c[1:] < c[:-1]) & (c[1:] > 0) & (c[:-1] > 0)
        kk = np.median(np.log(c[:-1][f] / c[1:][f])) if f.sum() >= MIN_FALL else 0.0
        assert np.isclose(k[j], kk) and np.isclose(r1[j], c[-1] * np.exp(-kk))
        X = np.column_stack([np.ones(f.sum()), np.log(c[:-1][f])])
        beta = np.linalg.lstsq(X, np.log(c[:-1][f] - c[1:][f]), rcond=None)[0]
        exp2 = max(c[-1] - np.exp(beta[0]) * c[-1] ** beta[1], 0) if (f.sum() >= MIN_FALL and 0 <= beta[1] <= 3) else r1[j]
        assert np.isclose(r2[j], exp2), (r2[j], exp2)
        assert np.isclose(r3[j], r1[j] if c[-1] < c[-2] else c[-1])
    # a context that never falls -> k = 0 -> R1 = persistence
    r1, r2, r3, k, ok = recession_all(np.arange(600, dtype=float) + 1, np.array([512]))
    assert k[0] == 0 and r1[0] == 512 and r2[0] == 512 and r3[0] == 512 and not ok[0]   # Q_t = q[511] = 512
    print("[selfcheck OK]")


def main():
    selfcheck()
    per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
    per = per.dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"]).set_index(["dataset", "basin_id"])
    rows = []
    for ds in DS:
        z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
        basins = load_basin_series(ds, last_years=5)
        n_ds = 0
        for bid, qs in basins.items():
            if (ds, bid) not in per.index or f"{bid}__sim" not in z.files:
                continue
            q = qs.values.astype(np.float32).astype(np.float64)
            idx = z[f"{bid}__idx"]
            sim = z[f"{bid}__sim"].astype(np.float64)
            obs, pers = q[idx], q[idx - 1]
            ar2 = ar2_all(q, idx)
            r1, r2, r3, k, ok = recession_all(q, idx)
            fc = dict(tfm=sim, pers=pers, ar2=ar2, r1=r1, r2=r2, r3=r3)
            s7 = slice(0, None, 7)                                  # offset 0 = the benchmark's targets
            r = dict(dataset=ds, basin_id=bid, ac1=per.loc[(ds, bid), "ac1"], q=per.loc[(ds, bid), "q"],
                     n_s1=len(idx), n_s7=len(idx[s7]), k_median=float(np.median(k)), r2_fit_share=float(ok.mean()),
                     share_last_day_falling=float((q[idx - 1] < q[idx - 2]).mean()))
            mse_p = ((obs - pers) ** 2).mean()
            for m, f in fc.items():
                r[f"nse_{m}_s1"] = nse(obs, f)
                r[f"nse_{m}_s7"] = nse(obs[s7], f[s7])
                r[f"pss_{m}_s1"] = 1 - ((obs - f) ** 2).mean() / mse_p if mse_p > 0 else np.nan
            rows.append(r); n_ds += 1
        say(f"{ds}: {n_ds} basins scored")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "review4_recession_per_basin.csv", index=False)
    say(f"Total {len(df)} basins; every-day targets (n per basin median {df.n_s1.median():.0f}); R2 fit accepted on "
        f"{100 * df.r2_fit_share.mean():.1f} % of targets (else R1); median context recession constant k = {df.k_median.median():.4f} /d; "
        f"last context day falling on {100 * df.share_last_day_falling.median():.1f} % of targets (median basin)")

    M = ["tfm", "pers", "ar2", "r1", "r2", "r3"]
    groups = [(ds, df[df.dataset == ds]) for ds in DS] + [(qq, df[df.q == qq]) for qq in ["Q1", "Q2", "Q3", "Q4"]] + [("All", df)]

    def win(g, a, b, s):
        x, y = g[f"nse_{a}_{s}"], g[f"nse_{b}_{s}"]
        m = x.notna() & y.notna() & (x != y)
        return 100 * (x[m] > y[m]).mean(), int(m.sum())

    def block(s, title):
        say(f"\n=== {title} ===")
        say(f"{'group':10s} {'n':>5s} | median NSE: " + " ".join(f"{m:>6s}" for m in M)
            + " | win %: TFM>pers TFM>AR2 TFM>R1 TFM>R2 TFM>R3 R3>pers R1>pers AR2>R1 (n)")
        for name, g in groups:
            w = [win(g, "tfm", "pers", s), win(g, "tfm", "ar2", s), win(g, "tfm", "r1", s), win(g, "tfm", "r2", s),
                 win(g, "tfm", "r3", s), win(g, "r3", "pers", s), win(g, "r1", "pers", s), win(g, "ar2", "r1", s)]
            say(f"{name:10s} {len(g):5d} | " + " ".join(f"{g[f'nse_{m}_{s}'].median():6.3f}" for m in M) + " | "
                + " ".join(f"{x[0]:7.1f}" for x in w) + f"  ({w[0][1]})")

    block("s1", "EVERY-DAY TARGETS (stride 1; pooled rho_1 quartiles Q1 = flashiest)")
    say("\nMedian PSS vs persistence (1 - MSE_model/MSE_pers), every-day targets:")
    say(f"{'group':10s} {'n':>5s} | " + " ".join(f"{m:>7s}" for m in ["tfm", "ar2", "r1", "r2", "r3"]))
    for name, g in groups:
        say(f"{name:10s} {len(g):5d} | " + " ".join(f"{g[f'pss_{m}_s1'].median():+7.3f}" for m in ["tfm", "ar2", "r1", "r2", "r3"]))
    block("s7", "SEVENTH-DAY BENCHMARK TARGETS (offset 0), one line per group for comparability")

    # ---------------------------------------------------------------- rainfall subset: day types
    say("\n=== PRECIPITATION BASINS (CAMELS-US Daymet / CAMELS-AUS): per-basin MAE ratio TimesFM / reference by day type ===")
    rrows = []
    for ds in ["CAMELS-US", "CAMELS-AUS"]:
        zt = np.load(RES / f"timesfm_rainref_{ds}_perday.npz")
        for bid, (q32, p32) in v2.load_with_precip(ds).items():
            if f"{bid}__sim" not in zt.files:
                continue
            q, p = q32.astype(np.float64), p32.astype(np.float64)
            idx = zt[f"{bid}__idx"]
            tfm = zt[f"{bid}__sim"].astype(np.float64)
            if len(tfm) != len(idx):
                continue
            obs, pers = q[idx], q[idx - 1]
            r1, r2, r3, k, ok = recession_all(q, idx)
            pt = p[idx]
            mu = obs.mean()
            if mu <= 0:
                continue
            dq = obs - pers
            p95 = np.quantile(obs, 0.95)
            peak = np.zeros(len(obs), bool)
            peak[1:-1] = (obs[1:-1] > obs[:-2]) & (obs[1:-1] >= obs[2:]) & (obs[1:-1] > p95)
            post = np.zeros(len(obs), bool)
            for j in np.flatnonzero(peak):
                post[j + 1:j + 3] = True
            post &= ~peak & ~(dq > 0.5 * mu)
            days = dict(dry=pt <= 0.1, rain=pt > 1.0, rise=dq > 0, recess=dq < 0, dryrecess=(pt <= 0.1) & (dq < 0), postpeak=post)
            r = dict(dataset=ds, basin_id=bid, n=len(idx), ac1=float(pd.Series(q).autocorr(1)))
            ae = dict(tfm=np.abs(obs - tfm), pers=np.abs(obs - pers), r1=np.abs(obs - r1), r2=np.abs(obs - r2), r3=np.abs(obs - r3), ar2=np.abs(obs - ar2_all(q, idx)))
            for dn, m in days.items():
                r[f"n_{dn}"] = int(m.sum())
                if m.sum() < 20:
                    continue
                for ref in RAIN_REFS:
                    d = ae[ref][m].mean()
                    r[f"ratio_{ref}_{dn}"] = ae["tfm"][m].mean() / d if d > 0 else np.nan
            rrows.append(r)
    rd = pd.DataFrame(rrows)
    rd.to_csv(RES / "review4_recession_rain_per_basin.csv", index=False)
    qs = rd.ac1.quantile([0.25, 0.5, 0.75]).values
    rd["q"] = pd.cut(rd.ac1, [-np.inf, *qs, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
    say(f"Basins: {len(rd)} ({rd.groupby('dataset').size().to_dict()}); quartiles of rho_1 within this subset; "
        f"median days per basin: " + ", ".join(f"{dn} {rd[f'n_{dn}'].median():.0f}" for dn in ["dry", "rain", "rise", "recess", "dryrecess", "postpeak"]))
    say("Each cell: median per-basin ratio MAE_TimesFM / MAE_ref  (share of basins with ratio < 1, %)  [n basins]")
    for dn, label in [("dry", "DRY days (P <= 0.1 mm)"), ("rain", "RAIN days (P > 1 mm)"), ("rise", "RISE days (obs > yesterday)"),
                      ("recess", "RECESSION days (obs < yesterday)"), ("dryrecess", "DRY and RECESSION days"),
                      ("postpeak", "POST-PEAK recession days (two days after a >p95 local maximum)")]:
        say(f"\n-- {label} --")
        say(f"{'bin':4s} " + " ".join(f"{'TFM/' + ref:>24s}" for ref in RAIN_REFS))
        for b, g in list(rd.groupby("q", observed=True)) + [("All", rd)]:
            cells = []
            for ref in RAIN_REFS:
                v = g[f"ratio_{ref}_{dn}"].dropna()
                cells.append(f"{v.median():6.3f} ({100 * (v < 1).mean():4.1f}) [{len(v):4d}]" if len(v) else f"{'--':>24s}")
            say(f"{str(b):4s} " + " ".join(f"{c:>24s}" for c in cells))

    # ---------------------------------------------------------------- LaTeX table (every-day targets)
    tex = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize",
           r"\caption{Recession-extrapolation references, every day scored (" + f"{len(df):,}" + r" basins, identical targets). "
           r"R1: exponential recession $\hat Q_{t+1}=Q_t e^{-k}$ with $k$ the median recession constant of the 512-observation context; "
           r"R2: nonlinear storage--discharge $dQ/dt=-aQ^b$ fitted to the context's falling days (R1 where the fit is degenerate); "
           r"R3: R1 if the last context day was falling, otherwise persistence. R1 and R2 can never forecast a rise. "
           r"Median NSE per pooled $\rho_1$ quartile (Q1 = flashiest) and the share of basins in which the first forecaster has the higher NSE.}",
           r"\label{tab:recession}", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{lrcccccccccc}", r"\toprule",
           r" & & \multicolumn{6}{c}{Median NSE} & \multicolumn{4}{c}{Win rate (\%)} \\",
           r"\cmidrule(lr){3-8}\cmidrule(lr){9-12}",
           r"Quartile & $n$ & TFM & Pers. & AR(2) & R1 & R2 & R3 & TFM$>$R1 & TFM$>$R2 & TFM$>$R3 & R3$>$Pers. \\", r"\midrule"]
    for name, g in [(qq, df[df.q == qq]) for qq in ["Q1", "Q2", "Q3", "Q4"]] + [("All", df)]:
        w = [win(g, "tfm", "r1", "s1")[0], win(g, "tfm", "r2", "s1")[0], win(g, "tfm", "r3", "s1")[0], win(g, "r3", "pers", "s1")[0]]
        tex.append(f"{name} & {len(g):,} & " + " & ".join(f"{g[f'nse_{m}_s1'].median():.3f}" for m in M) + " & "
                   + " & ".join(f"{x:.1f}" for x in w) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "table_recession.tex").write_text("\n".join(tex), encoding="utf-8")
    (RES / "REVIEW4_RECESSION.txt").write_text("\n".join(L), encoding="utf-8")
    print("[OK] REVIEW4_RECESSION.txt, review4_recession_per_basin.csv, review4_recession_rain_per_basin.csv, table_recession.tex")


if __name__ == "__main__":
    main()
