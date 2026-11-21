"""Rain-day attribution: thresholds, precipitation-to-discharge lag, event timing, normalisation.

On the 1,230 CAMELS-US / CAMELS-AUS basins with daily precipitation and the identical every-day
forecast points of rainfall_ceiling_v3.py (TimesFM per-day forecasts, persistence, and the LSTM
given the forecast day's rainfall as the perfect-precipitation reference), this script asks whether
the "rain-day error" reading survives (i) other rain-day thresholds, (ii) a lag between rainfall and
the discharge response, (iii) an event-based view (rise days, peak days, recession days) and
(iv) a flow-of-the-day (log) normalisation instead of mean-flow normalisation.
Outputs: RAIN_EVENT_VALIDATION.txt, rain_event_per_basin.csv, table_rain_events.tex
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

RES = v2.RES
DS = ["CAMELS-US", "CAMELS-AUS"]
THR = [0.5, 1.0, 2.0, 5.0, 10.0]
LAGS = [0, 1, 2, 3]
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def load_lstm(ds):
    z = np.load(RES / f"lstm_rainref_{ds}_perday.npz")
    out = {}
    for k in z.files:
        bid, key = k.rsplit("__", 1)
        out.setdefault(bid, {})[key] = z[k]
    return out


rows = []
for ds in DS:
    basins = v2.load_with_precip(ds)
    lstm = load_lstm(ds)
    zt = np.load(RES / f"timesfm_rainref_{ds}_perday.npz")
    for bid, (q, p) in basins.items():
        if bid not in lstm or f"{bid}__sim" not in zt.files:
            continue
        rec = lstm[bid]
        idx = rec["idx"]
        q64, p64 = q.astype(np.float64), p.astype(np.float64)
        obs = q64[idx]
        tfm = zt[f"{bid}__sim"].astype(np.float64)
        if len(tfm) != len(idx) or not np.allclose(rec["obs"], obs):
            continue
        pers = q64[idx - 1]
        same = rec["sameday"].astype(np.float64)
        mu = obs.mean()
        if mu <= 0:
            continue
        e = {"tfm": obs - tfm, "pers": obs - pers, "same": obs - same}
        se = {m: v ** 2 for m, v in e.items()}
        tot = {m: v.sum() for m, v in se.items()}
        dry = p64[idx] <= 0.1
        r = dict(dataset=ds, basin_id=bid, n=len(idx), ac1=float(pd.Series(q64).autocorr(1)))
        # (i) thresholds: wet/dry |e| ratio and TimesFM/persistence on wet and dry days
        for T in THR:
            wet = p64[idx] > T
            if wet.sum() < 20 or dry.sum() < 20:
                continue
            for m in ["tfm", "pers"]:
                a = np.abs(e[m])
                r[f"ratio_{m}_T{T}"] = a[wet].mean() / a[dry].mean() if a[dry].mean() > 0 else np.nan
            r[f"tfm_over_pers_wet_T{T}"] = np.abs(e["tfm"])[wet].mean() / np.abs(e["pers"])[wet].mean()
            r[f"tfm_over_pers_dry_T{T}"] = np.abs(e["tfm"])[dry].mean() / np.abs(e["pers"])[dry].mean()
        # (ii) lag: share of each model's squared error on days with rain (P>1) k days before the target;
        #      Spearman of |e_t| with P_{t-k}
        for k in LAGS:
            wk = p64[idx - k] > 1.0
            for m in ["tfm", "pers", "same"]:
                r[f"share_{m}_lag{k}"] = se[m][wk].sum() / tot[m] if tot[m] > 0 else np.nan
            r[f"rho_abs_e_tfm_P_lag{k}"] = stats.spearmanr(np.abs(e["tfm"]), p64[idx - k]).statistic
        w01 = (p64[idx] > 1.0) | (p64[idx - 1] > 1.0)
        for m in ["tfm", "pers", "same"]:
            r[f"share_{m}_lag01"] = se[m][w01].sum() / tot[m] if tot[m] > 0 else np.nan
        r["frac_days_rain0"] = float((p64[idx] > 1.0).mean()); r["frac_days_rain01"] = float(w01.mean())
        # (iii) events: rise days (q_t - q_{t-1} > 0.5 mean flow), peak days (local max above the 95th pct),
        #       recession days (the two days after a peak); relative error |e|/q_t and share of SSE
        dq = obs - pers
        rise = dq > 0.5 * mu
        p95 = np.quantile(obs, 0.95)
        peak = np.zeros(len(obs), bool)
        peak[1:-1] = (obs[1:-1] > obs[:-2]) & (obs[1:-1] >= obs[2:]) & (obs[1:-1] > p95)
        rec_days = np.zeros(len(obs), bool)
        pk = np.flatnonzero(peak)
        for j in pk:
            rec_days[j + 1:j + 3] = True
        rec_days &= ~peak & ~rise
        r["n_rise"], r["n_peak"] = int(rise.sum()), int(peak.sum())
        for name, m_ in [("rise", rise), ("peak", peak), ("recess", rec_days), ("event", rise | peak)]:
            if m_.sum() < 5:
                continue
            for m in ["tfm", "pers", "same"]:
                r[f"relerr_{m}_{name}"] = float(np.median(np.abs(e[m][m_]) / np.maximum(obs[m_], 1e-9)))
                r[f"share_{m}_{name}"] = se[m][m_].sum() / tot[m] if tot[m] > 0 else np.nan
        if rise.sum() >= 5:
            # does TimesFM anticipate the rise at all? (forecast above yesterday's flow), and by how much of it
            r["tfm_anticipates_rise"] = float((tfm[rise] > pers[rise]).mean())
            r["tfm_rise_fraction"] = float(np.median((tfm[rise] - pers[rise]) / dq[rise]))
            r["same_rise_fraction"] = float(np.median((same[rise] - pers[rise]) / dq[rise]))
        # (iv) normalisation: wet/dry ratio of log-space error, and TimesFM/persistence on wet and dry days in log space
        c = 0.01 * mu
        wet1 = p64[idx] > 1.0
        if wet1.sum() >= 20 and dry.sum() >= 20:
            for m, s_ in [("tfm", tfm), ("pers", pers)]:
                le = np.abs(np.log((np.maximum(s_, 0) + c) / (obs + c)))
                r[f"logratio_{m}"] = le[wet1].mean() / le[dry].mean()
                r[f"log_wet_{m}"], r[f"log_dry_{m}"] = le[wet1].mean(), le[dry].mean()
            r["log_tfm_over_pers_wet"] = r["log_wet_tfm"] / r["log_wet_pers"]
            r["log_tfm_over_pers_dry"] = r["log_dry_tfm"] / r["log_dry_pers"]
        rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(RES / "rain_event_per_basin.csv", index=False)
qs = df.ac1.quantile([0.25, 0.5, 0.75]).values
df["q"] = pd.cut(df.ac1, [-np.inf, *qs, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
G = list(df.groupby("q", observed=True)) + [("ALL", df)]
say(f"Basins: {len(df)} ({df.groupby('dataset').size().to_dict()}); every-day points; medians of per-basin values")

say("\n(i) RAIN-DAY THRESHOLD: wet/dry |e| ratio (TimesFM | persistence) and TimesFM/persistence on wet | dry days; dry = P<=0.1 mm")
say(f"{'bin':5s} " + " ".join(f"{'P>' + str(T):>26s}" for T in THR))
for b, g in G:
    say(f"{str(b):5s} " + " ".join(f"{g[f'ratio_tfm_T{T}'].median():5.1f}|{g[f'ratio_pers_T{T}'].median():4.1f} {g[f'tfm_over_pers_wet_T{T}'].median():5.2f}|{g[f'tfm_over_pers_dry_T{T}'].median():4.2f}" for T in THR))

say("\n(ii) LAG: share of squared error on days with P>1 mm k days BEFORE the target (TimesFM / persistence / LSTM+forecast-day rain), and share of days")
say(f"{'bin':5s} " + " ".join(f"{'lag ' + str(k):>19s}" for k in LAGS) + f" {'lag 0 or 1':>19s} {'days P>1 (lag0 / 0or1)':>22s}")
for b, g in G:
    say(f"{str(b):5s} " + " ".join(f"{g[f'share_tfm_lag{k}'].median():5.2f}/{g[f'share_pers_lag{k}'].median():4.2f}/{g[f'share_same_lag{k}'].median():4.2f}" for k in LAGS)
        + f" {g['share_tfm_lag01'].median():5.2f}/{g['share_pers_lag01'].median():4.2f}/{g['share_same_lag01'].median():4.2f}"
        + f" {g.frac_days_rain0.median():9.2f} / {g.frac_days_rain01.median():4.2f}")
say("Spearman(|e_TimesFM|, P_{t-k}) by lag, median over basins: " + ", ".join(f"lag {k} {df[f'rho_abs_e_tfm_P_lag{k}'].median():+.3f}" for k in LAGS))

say("\n(iii) EVENTS: rise days (dq > 0.5 mean flow), peak days (local max > 95th pct), recession days (two days after a peak)")
say(f"{'bin':5s} {'n_rise':>6s} {'n_peak':>6s} | median rel. error TFM/pers/LSTM+rain: rise | peak | recession | share of SSE on rise+peak days TFM/pers/LSTM+rain | TFM anticipates rise (%) | median fraction of rise forecast TFM / LSTM+rain")
for b, g in G:
    say(f"{str(b):5s} {g.n_rise.median():6.0f} {g.n_peak.median():6.0f} | "
        f"{g.relerr_tfm_rise.median():.2f}/{g.relerr_pers_rise.median():.2f}/{g.relerr_same_rise.median():.2f} | "
        f"{g.relerr_tfm_peak.median():.2f}/{g.relerr_pers_peak.median():.2f}/{g.relerr_same_peak.median():.2f} | "
        f"{g.relerr_tfm_recess.median():.2f}/{g.relerr_pers_recess.median():.2f}/{g.relerr_same_recess.median():.2f} | "
        f"{g.share_tfm_event.median():.2f}/{g.share_pers_event.median():.2f}/{g.share_same_event.median():.2f} | "
        f"{100 * g.tfm_anticipates_rise.median():5.1f} | {g.tfm_rise_fraction.median():+.2f} / {g.same_rise_fraction.median():+.2f}")

say("\n(iv) NORMALISATION: wet/dry ratio of log-space (flow-of-the-day) error TimesFM | persistence, and TimesFM/persistence on wet | dry days in log space")
for b, g in G:
    say(f"{str(b):5s} {g.logratio_tfm.median():5.2f} | {g.logratio_pers.median():5.2f}   TFM/pers wet {g.log_tfm_over_pers_wet.median():.2f} | dry {g.log_tfm_over_pers_dry.median():.2f}")

# LaTeX table for the SI: thresholds (Q1 + all), lag shares, events
tex = [r"\begin{table}[htbp]", r"\centering", r"\small",
       r"\caption{Rain-day attribution under other thresholds, lags, an event-based view and a flow-of-the-day normalisation (1,230 basins, every day scored; medians of per-basin values; Q1 = flashiest memory quartile of the subset). Top: TimesFM's mean absolute error relative to persistence on rain days and on dry days for five rain-day thresholds (dry $\leq0.1$\,mm). Middle: share of each forecaster's squared error that falls on days with more than 1\,mm of rain on the target day (lag 0), the day before (lag 1), two days before (lag 2), or on either of the target day and the day before. Bottom: median relative error $|e|/q_t$ on rise days ($q_t-q_{t-1}>0.5$ mean flow), peak days (local maxima above the 95th percentile) and the two recession days after a peak; the share of basins' rises that TimesFM forecasts above yesterday's flow; and the rain/dry ratio of log-space error.}",
       r"\label{tab:rain_events}", r"\footnotesize\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
       r"\multicolumn{7}{l}{\emph{TimesFM / persistence absolute error, rain $\mid$ dry days, by threshold}} \\",
       r"Bin & $P>0.5$ & $P>1$ & $P>2$ & $P>5$ & $P>10$\,mm & \\", r"\midrule"]
for b, g in [("Q1", df[df.q == "Q1"]), ("Q4", df[df.q == "Q4"]), ("All", df)]:
    tex.append(f"{b} & " + " & ".join(f"{g[f'tfm_over_pers_wet_T{T}'].median():.2f} $\\mid$ {g[f'tfm_over_pers_dry_T{T}'].median():.2f}" for T in THR) + r" & \\")
tex += [r"\midrule", r"\multicolumn{7}{l}{\emph{Share of squared error on rain days (TimesFM / persistence)}} \\",
        r"Bin & lag 0 & lag 1 & lag 2 & lag 3 & lag 0 or 1 & days $P>1$ \\", r"\midrule"]
for b, g in [("Q1", df[df.q == "Q1"]), ("Q4", df[df.q == "Q4"]), ("All", df)]:
    tex.append(f"{b} & " + " & ".join(f"{g[f'share_tfm_lag{k}'].median():.2f}/{g[f'share_pers_lag{k}'].median():.2f}" for k in LAGS)
               + f" & {g['share_tfm_lag01'].median():.2f}/{g['share_pers_lag01'].median():.2f} & {g.frac_days_rain0.median():.2f} \\\\")
tex += [r"\midrule", r"\multicolumn{7}{l}{\emph{Events (TimesFM / persistence / LSTM with forecast-day rainfall); normalisation}} \\",
        r"Bin & rel.\ err.\ rise & rel.\ err.\ peak & rel.\ err.\ recession & rises forecast up (\%) & log rain/dry TFM $\mid$ pers. & \\", r"\midrule"]
for b, g in [("Q1", df[df.q == "Q1"]), ("Q4", df[df.q == "Q4"]), ("All", df)]:
    tex.append(f"{b} & {g.relerr_tfm_rise.median():.2f}/{g.relerr_pers_rise.median():.2f}/{g.relerr_same_rise.median():.2f}"
               f" & {g.relerr_tfm_peak.median():.2f}/{g.relerr_pers_peak.median():.2f}/{g.relerr_same_peak.median():.2f}"
               f" & {g.relerr_tfm_recess.median():.2f}/{g.relerr_pers_recess.median():.2f}/{g.relerr_same_recess.median():.2f}"
               f" & {100 * g.tfm_anticipates_rise.median():.0f} & {g.logratio_tfm.median():.2f} $\\mid$ {g.logratio_pers.median():.2f} & \\\\")
tex += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
(RES / "table_rain_events.tex").write_text("\n".join(tex), encoding="utf-8")
(RES / "RAIN_EVENT_VALIDATION.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] RAIN_EVENT_VALIDATION.txt, table_rain_events.tex")
