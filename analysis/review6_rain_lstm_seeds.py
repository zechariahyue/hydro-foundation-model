#!/usr/bin/env python3
"""
Review 6: is the Q4 ordering of the perfect-precipitation experiment (LSTM +forecast-day
rainfall BELOW the discharge-only LSTM in the most damped quartile) optimisation noise?

Scores every available seed of models/run_lstm_rainfall_reference.py (seed 42 = the shipped
files without suffix, plus _seed1, _seed2, ...) on the identical stride-1 days used by
rainfall_ceiling_v3.py: the per-day forecasts, observations, persistence and forecast-day
rainfall are read from lstm_rainref_<DS>_perday<suffix>.npz, TimesFM from
timesfm_rainref_<DS>_perday.npz, and the v3 basin filter (mean flow > 0, >= 40 rain days,
>= 40 dry days) is applied unchanged.

Reports, per seed, pooled over basin x seed rows, and for the seed-ensemble mean forecast:
  * median NSE by POOLED rho_1 quartile (stride1_per_basin.csv column q; Q1 flashiest) and overall
  * paired median dNSE sameday - uni and sameday - lagged with basin-bootstrap 95 % CIs (B = 2000)
  * across-seed range of every quartile median and the share of basins where sameday beats uni
Also re-derives the v3 table (quartiles cut WITHIN the 1,230-basin subset, as v3 does) from the
seed-42 files as a reproduction check.

Outputs: experiments/results/REVIEW6_RAIN_LSTM_SEEDS.txt, review6_rain_lstm_seeds_per_basin.csv,
table_review6_rain_lstm_seeds.tex
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
DS = ["CAMELS-US", "CAMELS-AUS"]
VARS = ["uni", "lagged", "sameday"]
QS = ["Q1", "Q2", "Q3", "Q4"]
B = 2000
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def load_npz(f):
    z = np.load(f)
    out = {}
    for k in z.files:
        bid, key = k.rsplit("__", 1)
        out.setdefault(bid, {})[key] = z[k]
    return out


def find_seeds():
    """{seed_label: suffix} for every suffix that has an npz for BOTH archives."""
    seeds = {}
    for f in RES.glob("lstm_rainref_CAMELS-US_perday*.npz"):
        suf = f.stem[len("lstm_rainref_CAMELS-US_perday"):]
        if all((RES / f"lstm_rainref_{ds}_perday{suf}.npz").exists() for ds in DS):
            m = re.fullmatch(r"_seed(\d+)", suf)
            seeds["42" if suf == "" else (m.group(1) if m else suf.lstrip("_"))] = suf
    return dict(sorted(seeds.items(), key=lambda kv: (kv[1] != "", kv[0])))


def boot_median(d, rng, n_boot=B):
    """Basin bootstrap of the median of d. d is (n,) or (n, S): basins are resampled, all S
    seed columns of a drawn basin are kept, the median is over every drawn value."""
    d = np.asarray(d, float)
    n = d.shape[0]
    if n == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, n, (n_boot, n))
    meds = np.nanmedian(d[idx].reshape(n_boot, -1), axis=1)
    return float(np.nanmedian(d)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main():
    seeds = find_seeds()
    say(f"Seeds found (both archives): {', '.join(f'{k} (suffix {v or chr(39)+chr(39)})' for k, v in seeds.items())}")
    if "42" not in seeds:
        raise SystemExit("seed-42 files lstm_rainref_<DS>_perday.npz are missing: nothing to anchor on")
    S = list(seeds)

    rows = []
    for ds in DS:
        tfz = np.load(RES / f"timesfm_rainref_{ds}_perday.npz")
        tfm = {k[:-5]: tfz[k] for k in tfz.files if k.endswith("__sim")}
        per_seed = {s: load_npz(RES / f"lstm_rainref_{ds}_perday{suf}.npz") for s, suf in seeds.items()}
        ref = per_seed["42"]
        common = set(ref) & set(tfm)
        for s in S[1:]:
            common &= set(per_seed[s])
        say(f"{ds}: seed-42 basins {len(ref)}, with TimesFM {len(set(ref) & set(tfm))}, in every seed {len(common)}")
        skipped = 0
        for bid in sorted(common):
            rec = ref[bid]
            idx = rec["idx"]
            obs = rec["obs"].astype(np.float64)
            if len(tfm[bid]) != len(idx):
                skipped += 1; continue
            if any(not np.allclose(per_seed[s][bid]["obs"], rec["obs"]) for s in S[1:]):
                skipped += 1; continue
            P0 = rec["P0"]
            wet, dry = P0 > 1.0, P0 <= 0.1
            mu = obs.mean()
            if mu <= 0 or wet.sum() < 40 or dry.sum() < 40:
                skipped += 1; continue
            r = {"dataset": ds, "basin_id": bid, "n": len(idx),
                 "nse_tfm": nse(obs, tfm[bid].astype(np.float64)), "nse_pers": nse(obs, rec["pers"].astype(np.float64))}
            for v in VARS:
                preds = [per_seed[s][bid][v].astype(np.float64) for s in S]
                for s, p in zip(S, preds):
                    r[f"nse_{v}_s{s}"] = nse(obs, p)
                r[f"nse_{v}_ens"] = nse(obs, np.mean(preds, axis=0))
            rows.append(r)
        if skipped:
            say(f"  {ds}: {skipped} basins skipped (day mismatch or v3 rain/dry-day filter)")
    df = pd.DataFrame(rows)

    # pooled rho_1 quartile from stride1_per_basin.csv (Q1 flashiest), joined as strings
    s1 = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})[["dataset", "basin_id", "ac1", "q"]]
    df["basin_id"] = df["basin_id"].astype(str)
    df = df.merge(s1.rename(columns={"ac1": "ac1_s1"}), on=["dataset", "basin_id"], how="left")
    miss = df["q"].isna().sum()
    say(f"\nBasins scored: {len(df)} ({df.groupby('dataset').size().to_dict()}); "
        f"without a pooled quartile in stride1_per_basin.csv: {miss}")
    df.to_csv(RES / "review6_rain_lstm_seeds_per_basin.csv", index=False)

    # ---- reproduction check: v3 quartiles (cut WITHIN this subset on v3's ac1), seed 42 ----
    v3f = RES / "rainfall_ceiling_v3_per_basin.csv"
    if v3f.exists():
        v3 = pd.read_csv(v3f, dtype={"basin_id": str})[["dataset", "basin_id", "ac1"]]
        chk = df.merge(v3, on=["dataset", "basin_id"], how="inner")
        qs = chk.ac1.quantile([0.25, 0.5, 0.75]).values
        chk["q_v3"] = pd.cut(chk.ac1, [-np.inf, *qs, np.inf], labels=QS)
        say(f"\nREPRODUCTION CHECK vs RAINFALL_CEILING_V3.txt (seed 42, quartiles cut within the {len(chk)}-basin subset)")
        cols = ["nse_tfm", "nse_pers"] + [f"nse_{v}_s42" for v in VARS]
        say(f"{'bin':6s} {'n':>5s} | " + " ".join(f"{c.replace('nse_', '').replace('_s42', ''):>8s}" for c in cols))
        for b, g in list(chk.groupby("q_v3", observed=True)) + [("ALL", chk)]:
            say(f"{str(b):6s} {len(g):5d} | " + " ".join(f"{g[c].median():8.3f}" for c in cols))
        say("  expected (v3): Q1 0.209 -0.031 0.227 0.271 0.521; Q4 0.890 0.907 0.922 0.899 0.879; "
            "ALL 0.495 0.486 0.580 0.617 0.727")
    else:
        say("\n(rainfall_ceiling_v3_per_basin.csv not found: reproduction check skipped)")

    # ---- main results on POOLED quartiles ----
    groups = list(df.groupby("q", observed=True)) + [("ALL", df)]
    rng = np.random.default_rng(0)

    say("\n\nMEDIAN NSE BY POOLED rho_1 QUARTILE (stride1_per_basin.csv q; Q1 flashiest), stride 1, last five years")
    say("reference: tfm / pers are seed-independent")
    say(f"{'bin':6s} {'n':>5s} | {'tfm':>7s} {'pers':>7s}")
    for b, g in groups:
        say(f"{str(b):6s} {len(g):5d} | {g.nse_tfm.median():7.3f} {g.nse_pers.median():7.3f}")

    med = {}      # (variant, seedlabel, bin) -> median
    for v in VARS:
        say(f"\n  {v}: per seed, pooled over basin x seed rows, seed-ensemble mean forecast, across-seed range")
        say(f"  {'bin':6s} | " + " ".join(f"{'s' + s:>7s}" for s in S) + f" | {'pooled':>7s} {'ens':>7s} | {'min':>7s} {'max':>7s} {'range':>6s}")
        for b, g in groups:
            per = [g[f"nse_{v}_s{s}"].median() for s in S]
            pooled = np.median(np.concatenate([g[f"nse_{v}_s{s}"].values for s in S]))
            ens = g[f"nse_{v}_ens"].median()
            for s, m in zip(S, per):
                med[(v, s, str(b))] = m
            med[(v, "pooled", str(b))] = pooled; med[(v, "ens", str(b))] = ens
            med[(v, "min", str(b))] = min(per); med[(v, "max", str(b))] = max(per)
            say(f"  {str(b):6s} | " + " ".join(f"{m:7.3f}" for m in per)
                + f" | {pooled:7.3f} {ens:7.3f} | {min(per):7.3f} {max(per):7.3f} {max(per) - min(per):6.3f}")

    say("\n\nPAIRED dNSE (median; basin-bootstrap 95 % CI, B = 2000; per seed, pooled over basin x seed, ensemble)")
    pair = {}
    for a_, b_ in (("sameday", "uni"), ("sameday", "lagged"), ("lagged", "uni")):
        say(f"\n  {a_} - {b_}")
        say(f"  {'bin':6s} | " + " | ".join(f"{'seed ' + s:>26s}" for s in S) + f" | {'pooled':>26s} | {'ensemble':>26s}")
        for b, g in groups:
            cells = []
            for s in S:
                m, lo, hi = boot_median(g[f"nse_{a_}_s{s}"].values - g[f"nse_{b_}_s{s}"].values, rng)
                cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                pair[(a_, b_, s, str(b))] = (m, lo, hi)
            D = np.column_stack([g[f"nse_{a_}_s{s}"].values - g[f"nse_{b_}_s{s}"].values for s in S])
            m, lo, hi = boot_median(D, rng); pair[(a_, b_, "pooled", str(b))] = (m, lo, hi)
            cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            m, lo, hi = boot_median(g[f"nse_{a_}_ens"].values - g[f"nse_{b_}_ens"].values, rng)
            pair[(a_, b_, "ens", str(b))] = (m, lo, hi)
            cells.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            say(f"  {str(b):6s} | " + " | ".join(f"{c:>26s}" for c in cells))

    say("\n\nSHARE OF BASINS WHERE sameday > uni (and sameday > lagged), per seed and for the ensemble")
    win = {}
    for a_, b_ in (("sameday", "uni"), ("sameday", "lagged")):
        say(f"\n  {a_} > {b_}")
        say(f"  {'bin':6s} | " + " ".join(f"{'s' + s:>7s}" for s in S) + f" | {'pooled':>7s} {'ens':>7s}")
        for b, g in groups:
            per = [100 * (g[f"nse_{a_}_s{s}"] > g[f"nse_{b_}_s{s}"]).mean() for s in S]
            pooled = float(np.mean(per))
            ens = 100 * (g[f"nse_{a_}_ens"] > g[f"nse_{b_}_ens"]).mean()
            win[(a_, b_, "pooled", str(b))] = pooled; win[(a_, b_, "ens", str(b))] = ens
            for s, w in zip(S, per):
                win[(a_, b_, s, str(b))] = w
            say(f"  {str(b):6s} | " + " ".join(f"{w:6.1f}%" for w in per) + f" | {pooled:6.1f}% {ens:6.1f}%")

    if len(S) > 1:
        say("\n\nACROSS-SEED SPREAD OF PER-BASIN NSE (median over basins of max - min across seeds)")
        say(f"  {'bin':6s} | " + " ".join(f"{v:>8s}" for v in VARS) + f" | {'d(sameday-uni)':>15s}")
        for b, g in groups:
            sp = [np.median(np.ptp(np.column_stack([g[f"nse_{v}_s{s}"].values for s in S]), axis=1)) for v in VARS]
            dd = np.median(np.ptp(np.column_stack([g[f"nse_sameday_s{s}"].values - g[f"nse_uni_s{s}"].values for s in S]), axis=1))
            say(f"  {str(b):6s} | " + " ".join(f"{x:8.3f}" for x in sp) + f" | {dd:15.3f}")
        say("\nQ4 verdict: sameday - uni median per seed = " + ", ".join(
            f"s{s} {pair[('sameday', 'uni', s, 'Q4')][0]:+.3f}" for s in S)
            + f"; pooled {pair[('sameday', 'uni', 'pooled', 'Q4')][0]:+.3f} "
              f"[{pair[('sameday', 'uni', 'pooled', 'Q4')][1]:+.3f}, {pair[('sameday', 'uni', 'pooled', 'Q4')][2]:+.3f}]; "
              f"ensemble {pair[('sameday', 'uni', 'ens', 'Q4')][0]:+.3f}")
    else:
        say("\n(only one seed present: across-seed spread, pooled and ensemble columns equal the seed-42 values)")

    # ---- LaTeX table ----
    def rng_str(v, b):
        lo, hi = med[(v, "min", b)], med[(v, "max", b)]
        return f"{med[(v, 'pooled', b)]:.3f}" + (f" ({lo:.3f}--{hi:.3f})" if len(S) > 1 else "")

    def ci_str(a_, b_, b):
        m, lo, hi = pair[(a_, b_, "pooled", b)]
        return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    seeds_txt = ", ".join(S)
    tex = [r"\begin{sidewaystable}[htbp]", r"\centering", r"\footnotesize",
           r"\caption{Seed dependence of the perfect-precipitation experiment. Three global LSTMs per archive "
           r"(discharge only; + forcings to $t-1$; + forcings including the forecast day's rainfall) were trained with "
           f"seeds {seeds_txt} and scored on the identical stride-1 days of the {len(df):,} CAMELS-US / CAMELS-AUS basins "
           r"with daily precipitation. Medians are pooled over basin $\times$ seed rows, with the range of the per-seed "
           r"medians in parentheses; $\Delta$NSE is the paired median difference with a basin-bootstrap 95\,\% interval "
           r"($B=2000$); the last column is the share of basins where the rainfall-informed LSTM beats the discharge-only "
           r"LSTM (mean over seeds / seed-ensemble mean forecast). Quartiles are the pooled $\rho_1$ quartiles of the "
           r"benchmark (Q1 flashiest).}",
           r"\label{tab:rain_lstm_seeds}",
           r"\setlength{\tabcolsep}{4pt}",
           r"\begin{adjustbox}{max width=\textheight}\begin{tabular}{lrlllllr}", r"\toprule",
           r"Quartile & $n$ & LSTM & +forcing($t-1$) & +forcing($t$) & $\Delta$ +forcing($t$) $-$ LSTM & "
           r"$\Delta$ +forcing($t$) $-$ +forcing($t-1$) & rain $>$ LSTM (\%) \\",
           r"\midrule"]
    for b, g in groups:
        b = str(b)
        tex.append(f"{b if b != 'ALL' else 'All'} & {len(g):,} & {rng_str('uni', b)} & {rng_str('lagged', b)} & "
                   f"{rng_str('sameday', b)} & {ci_str('sameday', 'uni', b)} & {ci_str('sameday', 'lagged', b)} & "
                   f"{win[('sameday', 'uni', 'pooled', b)]:.0f} / {win[('sameday', 'uni', 'ens', b)]:.0f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}\end{adjustbox}", r"\end{sidewaystable}"]
    (RES / "table_review6_rain_lstm_seeds.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (RES / "REVIEW6_RAIN_LSTM_SEEDS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] wrote {RES / 'REVIEW6_RAIN_LSTM_SEEDS.txt'}, review6_rain_lstm_seeds_per_basin.csv, "
          f"table_review6_rain_lstm_seeds.tex")


if __name__ == "__main__":
    main()
