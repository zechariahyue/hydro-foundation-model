#!/usr/bin/env python3
"""
Review 4, brief B2: seasonal-climatology and direct horizon-specific AR(2) references at leads 1, 3 and 7.

Purpose. The lead-time test (analysis/lead_time_test.py) scores TimesFM at leads 1/3/7 d against persistence
and the context-fitted AR(2) iterated h steps. Reviewer point 3.9 asks for (i) a direct horizon-specific AR
and (ii) seasonal climatology references. This script adds, on the IDENTICAL origins and targets of
lead_time_test.py (512-observation context, last five years, stride 7, n = 6,471 basins):
  (b) direct AR(2)_h   : OLS of Q_{t+h} on (1, Q_t, Q_{t-1}) over the 512-observation context, forecast directly;
  (c) climatology      : mean flow on the same day of year +/- 7 d over the basin's record BEFORE the evaluation
                         window (>= 5 prior calendar years required, else NaN);
  (d) anomaly persistence: clim_{t+h} + (Q_t - clim_t);
  (e) blend            : lambda*Q_t + (1-lambda)*clim_{t+h}, lambda by one-parameter OLS on the context at the
                         same lead (unconstrained; the share of lambda outside [0, 1] is reported).
TimesFM, persistence and iterated-AR(2) NSE are taken from the published lead_time_per_basin.csv so that the
Letter's lead-time numbers are reproduced exactly; the recomputed persistence NSE is checked against it (target
alignment), and if lead_time_test.py --store has written timesfm_lead_<DS>_perday.npz the stored paths are
re-scored and compared with the CSV as well.

Calendar. Every archive except CAMELS-BR carries a genuine daily index in the parquet. CAMELS-BR's index is
degenerate (year in nanoseconds), so its dates are recovered row for row from the raw ANA streamflow files
(02_CAMELS_BR_streamflow_all_catchments.zip in the raw CAMELS-BR directory; analysis/verify_camels_br.py showed
every processed CAMELS-BR series is the raw file row for row). Day of year is taken from the calendar date, so dates
after 28 February sit one bin apart in leap and non-leap years; the +/- 7 d window absorbs that.

Inputs : experiments/results/lead_time_per_basin.csv, basin_attributes.csv, processed parquets, raw CAMELS-BR zip,
         (optional) timesfm_lead_<DS>_perday.npz.
Outputs: experiments/results/REVIEW4_LEAD_REFERENCES.txt   (human-readable report),
         experiments/results/review4_lead_references.csv   (per basin: all references, all leads),
         experiments/results/table_lead_references.tex     (lead x quartile: % basins TimesFM > each reference).
Usage  : python experiments/analysis/review4_lead_references.py            (compute + report; CPU only, ~10 min)
         python experiments/analysis/review4_lead_references.py --report   (report only, from the saved CSV)
Deterministic (no sampling).
"""
import os
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
import run_foundation_models as rfm  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
RAW_BR = Path(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS-BR/02_CAMELS_BR_streamflow_all_catchments.zip"))
DATASETS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
CTX, HMAX, STRIDE, LEADS = 512, 7, 7, (1, 3, 7)
N_KEEP = int(5 * 365.25)          # positional window used for CAMELS-BR by load_basin_series
RIDGE, HALF, MIN_PRIOR_DAYS = 1e-6, 7, 5 * 365
REFS = ["pers", "ar2", "ar2d", "clim", "anom", "blend"]
REF_NAME = {"pers": "persistence", "ar2": "iterated AR(2)", "ar2d": "direct AR(2)_h", "clim": "climatology",
            "anom": "anomaly persistence", "blend": "pers/clim blend"}
QLAB = ["Q1 flashiest", "Q2", "Q3", "Q4 damped"]
lines = []


def say(s=""):
    print(s, flush=True); lines.append(s)


def nse(o, s):
    ok = np.isfinite(o) & np.isfinite(s)
    if ok.sum() < 10:
        return np.nan
    o, s = o[ok], s[ok]
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def ar2_direct(W, h):
    """Direct AR(2)_h: for every context row W[j] (length 512) regress Q_{k} on (1, Q_{k-h}, Q_{k-h-1}) by OLS
    (ridge 1e-6) and forecast Q_{t+h} from the last two context values."""
    y, x1, x2 = W[:, h + 1:], W[:, 1:-h], W[:, :-h - 1]
    n = y.shape[1]
    S1, S2, Sy = x1.sum(1), x2.sum(1), y.sum(1)
    S11, S22, S12 = (x1 * x1).sum(1), (x2 * x2).sum(1), (x1 * x2).sum(1)
    S1y, S2y = (x1 * y).sum(1), (x2 * y).sum(1)
    XtX = np.stack([np.stack([np.full_like(S1, float(n)), S1, S2], -1),
                    np.stack([S1, S11, S12], -1),
                    np.stack([S2, S12, S22], -1)], 1) + RIDGE * np.eye(3)
    beta = np.linalg.solve(XtX, np.stack([Sy, S1y, S2y], -1)[..., None])[..., 0]
    return beta[:, 0] + beta[:, 1] * W[:, -1] + beta[:, 2] * W[:, -2]


def climatology(prior_vals, prior_dates):
    """366-bin day-of-year mean with a +/- HALF-day circular window; NaN bins where no prior day falls."""
    doy = np.asarray(prior_dates.dayofyear) - 1
    s = np.bincount(doy, weights=prior_vals, minlength=366)
    c = np.bincount(doy, minlength=366).astype(float)
    ws = sum(np.roll(s, k) for k in range(-HALF, HALF + 1))
    wc = sum(np.roll(c, k) for k in range(-HALF, HALF + 1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wc > 0, ws / wc, np.nan)


def br_raw_dates(bids):
    """Calendar date of every processed CAMELS-BR row, from the raw ANA file (row-for-row match)."""
    z = zipfile.ZipFile(RAW_BR)
    names = {n.split("/")[-1].split("_")[0]: n for n in z.namelist() if n.endswith("_streamflow.txt")}
    out = {}
    for bid in bids:
        if bid in names:
            raw = pd.read_csv(io.BytesIO(z.read(names[bid])), sep=r"\s+")
            out[bid] = (pd.to_datetime(raw[["year", "month", "day"]]).to_numpy(),
                        pd.to_numeric(raw["streamflow_m3s"], errors="coerce").to_numpy())
    return out


def compute():
    lt = pd.read_csv(RES / "lead_time_per_basin.csv", dtype={"bid": str})
    rows = []
    for ds in DATASETS:
        want = set(lt.loc[lt.dataset == ds, "bid"])
        win = rfm.load_basin_series(ds, last_years=5)
        full = rfm.load_basin_series(ds)
        raw = br_raw_dates(sorted(want)) if ds == "CAMELS-BR" else {}
        npz = RES / f"timesfm_lead_{ds}_perday.npz"
        stored = np.load(npz) if npz.exists() else None
        n_done = 0
        for bid, s in win.items():
            bid = str(bid)
            if bid not in want or bid not in full:
                continue
            q = s.values.astype(np.float64)
            qf = full[bid].values.astype(np.float64)
            n_prior = len(qf) - len(q)
            assert n_prior >= 0 and np.allclose(qf[-len(q):], q), f"{ds} {bid}: window is not a suffix of the record"
            if ds == "CAMELS-BR":
                if bid not in raw:
                    continue
                rd, rv = raw[bid]
                fin = np.isfinite(rv)
                assert fin.sum() == len(qf), f"{ds} {bid}: raw/processed length mismatch"
                all_dates = pd.DatetimeIndex(rd[fin])
                # positional window: last N_KEEP rows, then NaNs dropped -> a suffix of the finite rows
                assert len(pd.DatetimeIndex(rd[-N_KEEP:][fin[-N_KEEP:]])) == len(q)
            else:
                all_dates = pd.DatetimeIndex(full[bid].index)
            win_dates, prior_dates = all_dates[n_prior:], all_dates[:n_prior]
            starts = np.arange(0, len(q) - CTX - HMAX + 1, STRIDE)
            if len(starts) < 30:
                continue
            t0 = starts + CTX
            W = sliding_window_view(q, CTX)[starts]                       # (n_or, 512) = q[t0-512:t0]
            prior_years = (prior_dates[-1] - prior_dates[0]).days / 365.25 if n_prior > 1 else 0.0
            has_clim = n_prior > 1 and (prior_dates[-1] - prior_dates[0]).days >= MIN_PRIOR_DAYS
            cw = climatology(qf[:n_prior], prior_dates)[np.asarray(win_dates.dayofyear) - 1] if has_clim \
                else np.full(len(q), np.nan)
            CW = sliding_window_view(cw, CTX)[starts]
            r = dict(dataset=ds, bid=bid, n_origins=len(starts), prior_years=round(prior_years, 2),
                     has_clim=bool(has_clim), win_start=str(win_dates[0].date()), win_end=str(win_dates[-1].date()))
            sim = stored[f"{bid}__sim"] if stored is not None and f"{bid}__sim" in stored.files else None
            if sim is not None:
                assert np.array_equal(stored[f"{bid}__t0"], t0), f"{ds} {bid}: stored origins differ"
            for h in LEADS:
                tgt = t0 + h - 1
                obs, qt = q[tgt], q[t0 - 1]
                ch, ct = cw[tgt], cw[t0 - 1]
                r[f"nse_pers_chk_{h}"] = nse(obs, qt)
                r[f"nse_ar2d_{h}"] = nse(obs, ar2_direct(W, h))
                r[f"nse_clim_{h}"] = nse(obs, ch)
                r[f"nse_anom_{h}"] = nse(obs, ch + qt - ct)
                # blend: one-parameter OLS of (Q_{k} - clim_k) on (Q_{k-h} - clim_k) over the context, per origin
                y, x = W[:, h:] - CW[:, h:], W[:, :-h] - CW[:, h:]
                with np.errstate(invalid="ignore", divide="ignore"):
                    lam = np.nansum(x * y, 1) / np.nansum(x * x, 1)
                r[f"nse_blend_{h}"] = nse(obs, lam * qt + (1 - lam) * ch)
                r[f"lambda_med_{h}"] = float(np.nanmedian(lam)) if has_clim else np.nan
                r[f"lambda_out01_{h}"] = float(np.mean((lam < 0) | (lam > 1))) if has_clim else np.nan
                if sim is not None:
                    r[f"nse_tfm_npz_{h}"] = nse(obs, sim[:, h - 1].astype(np.float64))
            rows.append(r); n_done += 1
        print(f"  {ds}: {n_done} basins", flush=True)
    pd.DataFrame(rows).to_csv(RES / "review4_lead_references.csv", index=False)


def fmt_pct(x):
    return "--" if not np.isfinite(x) else f"{x:.1f}"


def block(g, h, label):
    """One summary row: medians of TimesFM and all references, % TimesFM > each (common finite subset)."""
    cols = [f"nse_tfm_{h}"] + [f"nse_{ref}_{h}" for ref in REFS]
    gg = g.dropna(subset=cols)
    out = dict(lead=h, bin=label, n_all=len(g), n=len(gg), tfm=gg[f"nse_tfm_{h}"].median())
    for ref in REFS:
        out[f"med_{ref}"] = gg[f"nse_{ref}_{h}"].median()
        out[f"win_{ref}"] = 100 * (gg[f"nse_tfm_{h}"] > gg[f"nse_{ref}_{h}"]).mean() if len(gg) else np.nan
    # full-sample rates for the two references that exist for every basin (the Letter's numbers)
    for ref in ("pers", "ar2"):
        out[f"winfull_{ref}"] = 100 * (g[f"nse_tfm_{h}"] > g[f"nse_{ref}_{h}"]).mean()
    meds = {ref: out[f"med_{ref}"] for ref in REFS}
    wins = {ref: out[f"win_{ref}"] for ref in REFS}
    out["strongest_by_median"] = max(meds, key=meds.get) if len(gg) else ""
    out["hardest_to_beat"] = min(wins, key=wins.get) if len(gg) else ""
    out["win_strongest"] = wins[out["hardest_to_beat"]] if len(gg) else np.nan
    return out


def print_table(df, h, key, labels):
    say(f"\nLEAD {h} d  by {key}   n = basins with every reference finite (n_all = all basins in the bin)")
    say(f"  {'bin':14s} {'n_all':>5s} {'n':>5s} | median NSE: {'TFM':>6s} {'pers':>6s} {'AR2it':>6s} {'AR2d':>6s} "
        f"{'clim':>6s} {'anom':>6s} {'blend':>6s} | %TFM>: {'pers':>5s} {'AR2it':>5s} {'AR2d':>5s} {'clim':>5s} "
        f"{'anom':>5s} {'blend':>5s} | strongest(median) hardest-to-beat")
    out = []
    for lab in labels:
        g = df if lab == "ALL" else df[df[key] == lab]
        if len(g) == 0:
            continue
        r = block(g, h, lab); out.append(r)
        say(f"  {lab:14s} {r['n_all']:5d} {r['n']:5d} | {'':12s}{r['tfm']:6.3f} " +
            " ".join(f"{r[f'med_{ref}']:6.3f}" for ref in REFS) + " | " + " " * 7 +
            " ".join(f"{fmt_pct(r[f'win_{ref}']):>5s}" for ref in REFS) +
            f" | {r['strongest_by_median']:<10s} {r['hardest_to_beat']} ({fmt_pct(r['win_strongest'])} %)")
    return out


def report():
    new = pd.read_csv(RES / "review4_lead_references.csv", dtype={"bid": str})
    lt = pd.read_csv(RES / "lead_time_per_basin.csv", dtype={"bid": str})
    attr = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
    for d in (lt, attr, new):
        us = d.dataset == "CAMELS-US"
        d.loc[us, "bid"] = d.loc[us, "bid"].astype(str).str.zfill(8)
        la = d.dataset == "LamaH-CE"
        d.loc[la, "bid"] = d.loc[la, "bid"].astype(str).str.replace("ID_", "", regex=False)
    # the lead_time_test.py sample (n = 6,471) and its pooled rho_1 quartiles, reproduced exactly
    df = attr[["dataset", "bid", "ac1", "nse_timesfm", "nse_persistence"]].merge(lt, on=["dataset", "bid"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()      # same filter as lead_time_test.report -> n = 6,471
    df["q"] = pd.qcut(df.ac1, 4, labels=QLAB).astype(str)
    df = df.merge(new.drop(columns=["n_origins"]), on=["dataset", "bid"], how="left")
    say("REVIEW 4 / B2 -- seasonal climatology and direct horizon-specific AR(2) at leads 1, 3, 7 d")
    say("Targets: identical to analysis/lead_time_test.py (512-obs context, last five years, stride 7).")
    say(f"Basins in the lead-time sample: {len(df)}; with the new references computed: {df.nse_ar2d_1.notna().sum()}; "
        f"with a climatology (>= 5 prior calendar years): {int(df.has_clim.fillna(False).sum())}")
    say("Climatology coverage by archive (basins with clim / basins in sample; median prior record, years):")
    for ds, g in df.groupby("dataset"):
        say(f"  {ds:11s} {int(g.has_clim.fillna(False).sum()):5d} / {len(g):5d}   prior record median {g.prior_years.median():5.1f} y")
    chk = [np.nanmedian(np.abs(df[f"nse_pers_chk_{h}"] - df[f"nse_pers_{h}"])) for h in LEADS]
    say("Alignment check, recomputed persistence NSE vs lead_time_per_basin.csv, median |diff| at leads 1/3/7: " +
        " / ".join(f"{c:.2e}" for c in chk) + f"  (max {max(np.nanmax(np.abs(df[f'nse_pers_chk_{h}'] - df[f'nse_pers_{h}'])) for h in LEADS):.2e})")
    if "nse_tfm_npz_1" in df:
        d1 = [np.nanmedian(np.abs(df[f"nse_tfm_npz_{h}"] - df[f"nse_tfm_{h}"])) for h in LEADS]
        say("Stored TimesFM paths (lead_time_test.py --store re-run) vs published CSV, median |NSE diff| at leads 1/3/7: " +
            " / ".join(f"{c:.4f}" for c in d1) + f"; basins with stored paths {df.nse_tfm_npz_1.notna().sum()}")
    say("Blend weight lambda (median over origins, then over basins) and share of origins with lambda outside [0,1]:")
    for h in LEADS:
        say(f"  lead {h}: lambda median {df[f'lambda_med_{h}'].median():.3f}; outside [0,1] {100 * df[f'lambda_out01_{h}'].mean():.1f} % of origins")
    say("\nWin rate = % basins with NSE_TimesFM > NSE_reference on identical targets (strict; NaN pairs excluded).")
    say("Column n = basins where ALL six references are finite (the table's common subset); n_all = all basins in the bin.")

    summ = []
    for h in LEADS:
        summ += print_table(df, h, "q", QLAB + ["ALL"])
    say("\nFull-sample (n_all) rates for the two references defined for every basin, i.e. the Letter's lead-time numbers:")
    for r in summ:
        say(f"  lead {r['lead']} {r['bin']:14s} n={r['n_all']:5d}  TFM>pers {r['winfull_pers']:5.1f} %  TFM>AR2it {r['winfull_ar2']:5.1f} %")
    say("\nDoes the gradient survive against the STRONGEST reference (the one TimesFM beats least often) at each lead?")
    for h in LEADS:
        rr = [r for r in summ if r["lead"] == h and r["bin"] != "ALL"]
        say(f"  lead {h}: TFM > hardest reference by quartile Q1..Q4 = " +
            " / ".join(f"{fmt_pct(r['win_strongest'])}" for r in rr) + " %  (hardest: " +
            ", ".join(f"{r['bin'].split()[0]} {r['hardest_to_beat']}" for r in rr) + ")")
        say(f"           TFM > climatology           Q1..Q4 = " + " / ".join(f"{fmt_pct(r['win_clim'])}" for r in rr) +
            " %;  TFM > anomaly persistence Q1..Q4 = " + " / ".join(f"{fmt_pct(r['win_anom'])}" for r in rr) +
            " %;  TFM > blend Q1..Q4 = " + " / ".join(f"{fmt_pct(r['win_blend'])}" for r in rr) +
            " %;  TFM > direct AR(2)_h Q1..Q4 = " + " / ".join(f"{fmt_pct(r['win_ar2d'])}" for r in rr) + " %")
    say("\nPER ARCHIVE")
    arch = []
    for h in LEADS:
        arch += print_table(df, h, "dataset", DATASETS)
    pd.DataFrame(summ + arch).to_csv(RES / "review4_lead_references_summary.csv", index=False)

    # LaTeX table: lead x quartile rows, % TimesFM > each reference on the common subset
    short = {"pers": "pers.", "ar2": "AR(2)$_{\\mathrm{it}}$", "ar2d": "AR(2)$_h$", "clim": "clim.", "anom": "anom.", "blend": "blend"}
    tex = ["% generated by analysis/review4_lead_references.py -- do not edit by hand",
           "\\begin{table}[htbp]", "\\centering", "\\footnotesize",
           "\\caption{Share of basins (\\%) in which TimesFM's NSE exceeds each reference on identical targets, by "
           "lead and pooled $\\rho_1$ quartile (Q1 flashiest). References: persistence; context-fitted AR(2) iterated "
           "$h$ steps; direct horizon-specific AR(2)$_h$; day-of-year climatology ($\\pm$7 d, record before the "
           "window, $\\geq$5 prior years); anomaly persistence $\\mathrm{clim}_{t+h}+(Q_t-\\mathrm{clim}_t)$; "
           "persistence/climatology blend with weight fitted on the context. $n$ = basins with every reference "
           "finite. Column heads name the reference; the last column names the one TimesFM beats least often.}",
           "\\label{tab:lead_references}",
           "\\setlength{\\tabcolsep}{4pt}",
           "\\begin{tabular}{llr" + "r" * len(REFS) + "l}", "\\toprule",
           "Lead & Q & $n$ & " + " & ".join(short[r] for r in REFS) + " & hardest \\\\", "\\midrule"]
    for h in LEADS:
        for r in [x for x in summ if x["lead"] == h]:
            lab = r["bin"].replace(" flashiest", "").replace(" damped", "").replace("ALL", "all")
            tex.append(f"{h} d & {lab} & {r['n']:,} & " + " & ".join(fmt_pct(r[f'win_{ref}']) for ref in REFS) +
                       f" & {short[r['hardest_to_beat']]} \\\\")
        if h != LEADS[-1]:
            tex.append("\\midrule")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (RES / "table_lead_references.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (RES / "REVIEW4_LEAD_REFERENCES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[OK] wrote REVIEW4_LEAD_REFERENCES.txt, review4_lead_references.csv, review4_lead_references_summary.csv, table_lead_references.tex")


def selfcheck():
    # direct AR(2)_h continues an exact AR(2) process exactly at any lead
    x = np.zeros(700); x[:2] = [0.3, -0.1]
    for t in range(2, 700):
        x[t] = 0.5 + 0.6 * x[t - 1] + 0.3 * x[t - 2]
    W = sliding_window_view(x, CTX)[[0, 7, 100]]
    for h in LEADS:
        assert np.allclose(ar2_direct(W, h), x[np.array([0, 7, 100]) + CTX + h - 1], atol=1e-5), h
    # climatology: a pure annual cycle is recovered to within the +/-7 d smoothing
    d = pd.date_range("2000-01-01", "2009-12-31")
    v = np.cos(2 * np.pi * (d.dayofyear - 1) / 365.25)
    c = climatology(v, d)
    assert np.nanmax(np.abs(c - np.cos(2 * np.pi * np.arange(366) / 365.25))) < 0.01
    assert np.isfinite(c).all()


if __name__ == "__main__":
    selfcheck()
    if "--report" not in sys.argv:
        compute()
    report()
