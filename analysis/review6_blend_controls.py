"""Review-6 blend controls: does the averaging gain need a foundation model at all?

Review 4/5 found that a constant 50/50 average of TimesFM and persistence beats every single forecaster
and every selection rule. This script scores, on the identical every-day targets of all 6,569 basins
(timesfm_s1_<DS>_perday.npz; context 512, lead 1), the single forecasts TFM / persistence / context
AR(2) / R3 (recession-or-persistence, review4_recession_baseline.recession_all) and the equal-weight
blends TFM+pers, TFM+AR2, TFM+R3, AR2+pers, AR2+R3, pers+R3 and the foundation-model-free three-way
(AR2+pers+R3)/3. By pooled rho_1 quartile (stride1_per_basin.csv `q`, Q1 = flashiest) and overall:
median NSE, share of basins beating persistence, share beating TFM+pers, paired median dNSE vs TFM+pers
with a basin-bootstrap 95 % CI (B = 2,000) for AR2+pers and AR2+R3 vs TFM+pers (pooled and Q1).
Error decomposition per basin for TFM+pers and AR2+pers: MSE_1, MSE_2, E[e1 e2] (each / Var(obs), so
unit-free) and corr(e1, e2); medians by quartile; MSE_blend = (MSE_1 + MSE_2 + 2 E[e1 e2]) / 4 asserted.
On the 600-basin Chronos every-day subset (chronos_s1_subset_<DS>_perday.npz) TFM+Chronos, Chronos+pers
and TFM+pers are added on those basins only. The file opens with the per-basin target counts (every day
n_s1 and seventh-day n_s7 = offset 0) that the article quotes as "approximately 185 per basin".

Inputs : $RESULTS_DIR/timesfm_s1_<DS>_perday.npz, chronos_s1_subset_<DS>_perday.npz, stride1_per_basin.csv,
         processed parquets under $CAMELS_DATA_DIR via load_basin_series(ds, last_years=5).
Outputs: $RESULTS_DIR/REVIEW6_BLEND_CONTROLS.txt, review6_blend_controls_per_basin.csv, table_review6_blend_controls.tex
Usage  : python experiments/analysis/review6_blend_controls.py      (CPU, ~10 min; deterministic apart from the seeded bootstrap)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import review4_recession_baseline as rb  # noqa: E402

RES = rb.RES
L = []
SINGLE = ["tfm", "pers", "ar2", "r3"]
BLENDS = ["b_tfm_pers", "b_tfm_ar2", "b_tfm_r3", "b_ar2_pers", "b_ar2_r3", "b_pers_r3", "b_3nofm"]
LABEL = {"tfm": "TFM", "pers": "Pers.", "ar2": "AR(2)", "r3": "R3", "b_tfm_pers": "TFM+Pers", "b_tfm_ar2": "TFM+AR2",
         "b_tfm_r3": "TFM+R3", "b_ar2_pers": "AR2+Pers", "b_ar2_r3": "AR2+R3", "b_pers_r3": "Pers+R3", "b_3nofm": "AR2+Pers+R3",
         "chr": "Chronos", "b_tfm_chr": "TFM+Chronos", "b_chr_pers": "Chronos+Pers"}


def say(s=""):
    print(s, flush=True); L.append(s)


def decomp(obs, f1, f2):
    """Unit-free error decomposition of the 50/50 blend of f1 and f2."""
    e1, e2 = obs - f1, obs - f2
    v = obs.var()
    if v <= 0:
        return dict(mse1=np.nan, mse2=np.nan, cross=np.nan, corr=np.nan, mse_blend=np.nan)
    c = np.corrcoef(e1, e2)[0, 1] if e1.std() > 0 and e2.std() > 0 else np.nan
    return dict(mse1=(e1 ** 2).mean() / v, mse2=(e2 ** 2).mean() / v, cross=(e1 * e2).mean() / v, corr=c,
                mse_blend=((obs - 0.5 * (f1 + f2)) ** 2).mean() / v)


def main():
    rb.selfcheck()
    per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
    per = per.dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"]).set_index(["dataset", "basin_id"])
    rows, checked = [], False
    for ds in rb.DS:
        z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
        zc = np.load(RES / f"chronos_s1_subset_{ds}_perday.npz")
        basins = rb.load_basin_series(ds, last_years=5)
        n_ds, n_chr = 0, 0
        for bid, qs in basins.items():
            if (ds, bid) not in per.index or f"{bid}__sim" not in z.files:
                continue
            q = qs.values.astype(np.float32).astype(np.float64)
            idx = z[f"{bid}__idx"]
            sim = z[f"{bid}__sim"].astype(np.float64)
            obs, pers = q[idx], q[idx - 1]
            ar2 = rb.ar2_all(q, idx)
            r1, r2, r3, k, ok = rb.recession_all(q, idx)
            fc = dict(tfm=sim, pers=pers, ar2=ar2, r3=r3,
                      b_tfm_pers=0.5 * (sim + pers), b_tfm_ar2=0.5 * (sim + ar2), b_tfm_r3=0.5 * (sim + r3),
                      b_ar2_pers=0.5 * (ar2 + pers), b_ar2_r3=0.5 * (ar2 + r3), b_pers_r3=0.5 * (pers + r3),
                      b_3nofm=(ar2 + pers + r3) / 3.0)
            r = dict(dataset=ds, basin_id=bid, ac1=per.loc[(ds, bid), "ac1"], q=per.loc[(ds, bid), "q"],
                     n_s1=len(idx), n_s7=len(idx[::7]))
            for m, f in fc.items():
                r[f"nse_{m}"] = rb.nse(obs, f)
            for tag, (f1, f2) in dict(tp=(sim, pers), ap=(ar2, pers)).items():
                d = decomp(obs, f1, f2)
                if not checked and np.isfinite(d["mse_blend"]):
                    assert np.isclose(d["mse_blend"], (d["mse1"] + d["mse2"] + 2 * d["cross"]) / 4), d
                    checked = True
                for kk, vv in d.items():
                    r[f"{tag}_{kk}"] = vv
            if f"{bid}__sim" in zc.files:
                cidx = zc[f"{bid}__idx"]
                assert np.array_equal(cidx, idx), f"{ds} {bid}: Chronos subset targets differ from TimesFM targets"
                chr_ = zc[f"{bid}__sim"].astype(np.float64)
                r["nse_chr"] = rb.nse(obs, chr_)
                r["nse_b_tfm_chr"] = rb.nse(obs, 0.5 * (sim + chr_))
                r["nse_b_chr_pers"] = rb.nse(obs, 0.5 * (chr_ + pers))
                n_chr += 1
            rows.append(r); n_ds += 1
        say(f"{ds}: {n_ds} basins ({n_chr} in the Chronos every-day subset)")
    assert checked, "blend identity never checked"
    df = pd.DataFrame(rows)
    df.to_csv(RES / "review6_blend_controls_per_basin.csv", index=False)

    # ---------------------------------------------------------------- Task 5: targets per basin
    out = [f"=== TARGETS PER BASIN ({len(df)} basins; every day = stride 1; seventh day = offset 0 of the same targets) ==="]
    for c, lab in [("n_s7", "seventh-day n_s7"), ("n_s1", "every-day n_s1")]:
        v = df[c]
        out.append(f"{lab:18s}: mean {v.mean():7.1f}  median {v.median():6.0f}  IQR [{v.quantile(.25):.0f}, {v.quantile(.75):.0f}]  "
                   f"min {v.min()}  max {v.max()}  total {int(v.sum()):,}")
    out.append(f"(seventh-day total vs the 1,100,174 seventh-day contexts of the scale check: {int(df.n_s7.sum()):,}; "
               f"'approximately 185 per basin' refers to the median/mean of a full 5-year window 1,826/7 = 261 only when no day is missing; "
               f"the actual numbers above are after the loader's dropna() and the 512-day context.)")
    L[:0] = out + [""]
    for s in out:
        print(s)

    say(f"\nTotal {len(df)} basins, every-day targets; pooled rho_1 quartiles from stride1_per_basin.csv (Q1 = flashiest)")
    say("Blend = equal-weight average of the forecasts named; b_3nofm = (AR(2) + persistence + R3)/3, no foundation model.")
    ALL = SINGLE + BLENDS
    groups = [(f"Q{k}", df.q == f"Q{k}") for k in range(1, 5)] + [("All", df.q.notna())]

    say("\n=== Median NSE by quartile ===")
    say(f"{'unit':>4s} {'n':>5s} " + " ".join(f"{LABEL[m]:>12s}" for m in ALL))
    for name, m in groups:
        say(f"{name:>4s} {int(m.sum()):5d} " + " ".join(f"{df.loc[m, f'nse_{x}'].median():12.3f}" for x in ALL))

    say("\n=== Share of basins (%) where the forecast beats persistence ===")
    say(f"{'unit':>4s} " + " ".join(f"{LABEL[m]:>12s}" for m in ALL))
    for name, m in groups:
        d = df.loc[m]
        say(f"{name:>4s} " + " ".join(f"{100 * (d[f'nse_{x}'] > d.nse_pers).mean():12.1f}" for x in ALL))

    say("\n=== Share of basins (%) where the forecast beats TFM+Pers | median paired dNSE vs TFM+Pers ===")
    say(f"{'unit':>4s} " + " ".join(f"{LABEL[m]:>18s}" for m in ALL if m != "b_tfm_pers"))
    for name, m in groups:
        d = df.loc[m]
        say(f"{name:>4s} " + " ".join(f"{100 * (d[f'nse_{x}'] > d.nse_b_tfm_pers).mean():6.1f} | {(d[f'nse_{x}'] - d.nse_b_tfm_pers).median():+9.4f}"
                                      for x in ALL if x != "b_tfm_pers"))

    rng = np.random.default_rng(20261206)
    say("\n=== Basin-bootstrap 95 % CI (B=2000) on the paired median NSE(blend) - NSE(TFM+Pers) ===")
    for b in ["b_ar2_pers", "b_ar2_r3", "b_3nofm"]:
        for name, m in [("All", df.q.notna()), ("Q1", df.q == "Q1")]:
            diff = (df.loc[m, f"nse_{b}"] - df.loc[m, "nse_b_tfm_pers"]).values
            boot = [np.median(diff[rng.integers(0, len(diff), len(diff))]) for _ in range(2000)]
            say(f"  {LABEL[b]:>12s} vs TFM+Pers, {name:>3s} (n={len(diff)}): {np.median(diff):+.4f} [{np.percentile(boot, 2.5):+.4f}, {np.percentile(boot, 97.5):+.4f}]")

    say("\n=== Error decomposition of the two blends (per-basin medians; all MSE terms divided by Var(obs)) ===")
    say("MSE_blend = (MSE_1 + MSE_2 + 2 E[e1 e2]) / 4 (asserted on the first basin). 1 = first member, 2 = second member.")
    say(f"{'unit':>4s} | {'TFM+Pers: MSE_TFM':>17s} {'MSE_pers':>9s} {'E[e1e2]':>9s} {'corr':>6s} {'MSE_blend':>9s} | "
        f"{'AR2+Pers: MSE_AR2':>17s} {'MSE_pers':>9s} {'E[e1e2]':>9s} {'corr':>6s} {'MSE_blend':>9s}")
    for name, m in groups:
        d = df.loc[m]
        say(f"{name:>4s} | " + " ".join(f"{d[f'tp_{k}'].median():{w}.3f}" for k, w in [("mse1", 17), ("mse2", 9), ("cross", 9), ("corr", 6), ("mse_blend", 9)])
            + " | " + " ".join(f"{d[f'ap_{k}'].median():{w}.3f}" for k, w in [("mse1", 17), ("mse2", 9), ("cross", 9), ("corr", 6), ("mse_blend", 9)]))

    sub = df[df.nse_chr.notna()]
    say(f"\n=== Chronos every-day subset ({len(sub)} basins; same pooled quartiles): median NSE | share beating persistence (%) ===")
    CM = ["tfm", "pers", "chr", "b_tfm_pers", "b_tfm_chr", "b_chr_pers", "b_ar2_pers"]
    say(f"{'unit':>4s} {'n':>4s} " + " ".join(f"{LABEL[m]:>16s}" for m in CM))
    for name, m in [(f"Q{k}", sub.q == f"Q{k}") for k in range(1, 5)] + [("All", sub.q.notna())]:
        d = sub.loc[m]
        say(f"{name:>4s} {int(m.sum()):4d} " + " ".join(f"{d[f'nse_{x}'].median():7.3f} | {100 * (d[f'nse_{x}'] > d.nse_pers).mean():5.1f}" for x in CM))
    say("Share (%) beating TFM+Pers on the subset: " + ", ".join(f"{LABEL[x]} {100 * (sub[f'nse_{x}'] > sub.nse_b_tfm_pers).mean():.1f}"
                                                                for x in ["b_tfm_chr", "b_chr_pers", "b_ar2_pers"]))

    # ---------------------------------------------------------------- key question
    a, t = df.nse_b_ar2_pers, df.nse_b_tfm_pers
    q1 = df.q == "Q1"
    say("\n=== KEY QUESTION: does the averaging gain require a foundation model? ===")
    say(f"Pooled median NSE: TFM+Pers {t.median():.3f} vs AR2+Pers {a.median():.3f} (paired median dNSE {(a - t).median():+.4f}; "
        f"AR2+Pers higher in {100 * (a > t).mean():.1f} % of basins); persistence alone {df.nse_pers.median():.3f}, AR(2) alone {df.nse_ar2.median():.3f}.")
    say(f"Q1 (flashiest) median NSE: TFM+Pers {t[q1].median():.3f} vs AR2+Pers {a[q1].median():.3f} (paired {(a - t)[q1].median():+.4f}; "
        f"AR2+Pers higher in {100 * (a[q1] > t[q1]).mean():.1f} %); persistence {df.nse_pers[q1].median():.3f}, AR(2) {df.nse_ar2[q1].median():.3f}, TFM {df.nse_tfm[q1].median():.3f}.")
    say(f"Beats persistence: TFM+Pers {100 * (t > df.nse_pers).mean():.1f} % pooled / {100 * (t[q1] > df.nse_pers[q1]).mean():.1f} % Q1; "
        f"AR2+Pers {100 * (a > df.nse_pers).mean():.1f} % / {100 * (a[q1] > df.nse_pers[q1]).mean():.1f} %; "
        f"AR2+Pers+R3 {100 * (df.nse_b_3nofm > df.nse_pers).mean():.1f} % / {100 * (df.nse_b_3nofm[q1] > df.nse_pers[q1]).mean():.1f} %.")

    # ---------------------------------------------------------------- LaTeX table
    tex = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
           r"\caption{Equal-weight blends with and without a foundation model, every day scored (" + f"{len(df):,}" + r" basins, identical targets, "
           r"pooled $\rho_1$ quartiles, Q1 = flashiest). Median NSE of the single forecasts and of the 50/50 averages named (AR2+Pers+R3 is the "
           r"three-way mean and contains no foundation model); the last two columns give the share of basins in which AR2+Pers, respectively "
           r"AR2+Pers+R3, has a higher NSE than TFM+Pers.}",
           r"\label{tab:blend_controls}",
           r"\begin{tabular}{lr" + "c" * len(ALL) + "cc}", r"\toprule",
           r" & & \multicolumn{" + str(len(SINGLE)) + r"}{c}{Single} & \multicolumn{" + str(len(BLENDS)) + r"}{c}{Equal-weight blends} & \multicolumn{2}{c}{$>$TFM+Pers (\%)} \\",
           r"\cmidrule(lr){3-" + str(2 + len(SINGLE)) + r"}\cmidrule(lr){" + str(3 + len(SINGLE)) + "-" + str(2 + len(ALL)) + r"}\cmidrule(lr){" + str(3 + len(ALL)) + "-" + str(4 + len(ALL)) + "}",
           "Quartile & $n$ & " + " & ".join(LABEL[m] for m in ALL) + r" & AR2+Pers & AR2+Pers+R3 \\", r"\midrule"]
    for name, m in groups:
        d = df.loc[m]
        tex.append(f"{name} & {int(m.sum()):,} & " + " & ".join(f"{d[f'nse_{x}'].median():.3f}" for x in ALL)
                   + f" & {100 * (d.nse_b_ar2_pers > d.nse_b_tfm_pers).mean():.1f} & {100 * (d.nse_b_3nofm > d.nse_b_tfm_pers).mean():.1f}" + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "table_review6_blend_controls.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (RES / "REVIEW6_BLEND_CONTROLS.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[OK] REVIEW6_BLEND_CONTROLS.txt, review6_blend_controls_per_basin.csv, table_review6_blend_controls.tex")


if __name__ == "__main__":
    main()
