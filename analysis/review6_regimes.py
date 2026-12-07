"""Review-6 hydrological regime groups: does the memory gradient hold inside each process group?

Every-day NSE (stride1_per_basin.csv: tfm_s1, pers_s1, pooled rho_1 quartile `q`, Q1 = flashiest) joined to
basin_attributes.csv (flow signatures for all basins; archive attributes for ~3,600). Join key = normalised id
(leading zeros stripped, LamaH `ID_` prefix dropped), the count is asserted. Aridity is made PET/P in every
archive before thresholding: basin_attributes.csv stores a z-scored value for CAMELS-US (raw camels_clim.txt
aridity = PET/P is read instead) and P/PET for CAMELS-IND (aridity_p_pet; inverted here); BR / CL / AUS /
LamaH-CE already ship PET/P.
Groups (not mutually exclusive):
  snow        frac_snow >= 0.3 (archive attribute; CAMELS-IND ships none and is treated as 0)
  arid        PET/P >= 2 (UNEP semi-arid or drier); the within-sample upper tercile is reported as well
  intermittent zero_q_frac > 0.05 (flow signature, all basins)
  baseflow    bfi >= 0.6 (Lyne-Hollick, flow signature, all basins)
  regulated   regulation index in the upper quartile of its own archive (BR regulation_degree, CL interv_degree,
              AUS river_di, IND reservoir_index are different indices; CAMELS-US and LamaH-CE ship none)
  complement  rain-dominated perennial unregulated: none of the above, among basins with archive attributes
Per group: n, median rho_1, TimesFM > persistence (%) by pooled quartile and overall, median paired dNSE,
Spearman(rho_1, NSE_tfm), Spearman(rho_1, dNSE), and the win rate by rho_1 tercile WITHIN the group.

Inputs : $RESULTS_DIR/stride1_per_basin.csv, basin_attributes.csv; $CAMELS_RAW_DIR/CAMELS/camels_clim.txt
Outputs: $RESULTS_DIR/REVIEW6_REGIMES.txt, review6_regimes.csv, table_review6_regimes.tex
Usage  : python experiments/analysis/review6_regimes.py      (CPU, seconds)
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
US_CLIM = Path(os.environ.get("CAMELS_RAW_DIR", "")) / "CAMELS" / "camels_clim.txt"   # raw CAMELS-US climate attributes
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def norm(x):
    s = re.sub(r"^ID[_-]?", "", str(x).strip().upper()).lstrip("0")
    return s or "0"


def main():
    per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_s1", "pers_s1"])
    per["key"] = per.basin_id.map(norm)
    att = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
    att["key"] = att.bid.map(norm)
    att = att.drop_duplicates(["dataset", "key"])
    df = per.merge(att[["dataset", "key", "bfi", "zero_q_frac", "aridity", "frac_snow", "regulation"]], on=["dataset", "key"], how="left")
    assert len(df) == len(per), "join duplicated rows"
    say(f"Basins with every-day scores: {len(per)}; flow signatures joined: {df.bfi.notna().sum()}; archive attributes (aridity): {df.aridity.notna().sum()}")
    for ds, g in df.groupby("dataset"):
        say(f"  {ds:>10s}: n={len(g):4d}  bfi {g.bfi.notna().sum():4d}  aridity {g.aridity.notna().sum():4d}  frac_snow {g.frac_snow.notna().sum():4d}  regulation {g.regulation.notna().sum():4d}")
    # aridity -> PET/P everywhere
    us = pd.read_csv(US_CLIM, sep=";", dtype={"gauge_id": str})
    us_ar = dict(zip(us.gauge_id.map(norm), us.aridity))
    m_us = df.dataset == "CAMELS-US"
    df.loc[m_us, "aridity"] = df.loc[m_us, "key"].map(us_ar)
    m_in = df.dataset == "CAMELS-IND"
    df.loc[m_in, "aridity"] = 1.0 / df.loc[m_in, "aridity"]
    say("Aridity made PET/P: CAMELS-US replaced by raw camels_clim.txt (basin_attributes.csv holds a z-scored value); CAMELS-IND inverted "
        f"(aridity_p_pet = P/PET). Per-archive median PET/P: " + ", ".join(f"{ds} {g.aridity.median():.2f}" for ds, g in df.groupby("dataset")))
    df.loc[m_in & df.frac_snow.isna(), "frac_snow"] = 0.0
    df["dnse"] = df.tfm_s1 - df.pers_s1
    ter = df.aridity.quantile(2 / 3)
    reg_q75 = df.groupby("dataset").regulation.transform(lambda s: s.quantile(0.75))
    flags = {
        "snow (frac_snow >= 0.3)": df.frac_snow >= 0.3,
        "arid (PET/P >= 2)": df.aridity >= 2,
        f"arid, upper tercile (PET/P >= {ter:.2f})": df.aridity >= ter,
        "intermittent (zero-flow days > 5 %)": df.zero_q_frac > 0.05,
        "baseflow-dominated (BFI >= 0.6)": df.bfi >= 0.6,
        "regulated (upper quartile of archive index)": df.regulation.notna() & (df.regulation >= reg_q75) & (df.regulation > 0),
    }
    core = [k for k in flags if "tercile" not in k]
    has_att = df.aridity.notna()
    comp = has_att.copy()
    for k in core:
        comp &= ~flags[k].fillna(False)
    flags["rain-dominated perennial unregulated (complement, with attributes)"] = comp
    flags["all basins"] = pd.Series(True, index=df.index)

    def win(d):
        m = d.tfm_s1 != d.pers_s1
        return 100 * (d.tfm_s1[m] > d.pers_s1[m]).mean() if m.sum() else np.nan

    rows = []
    say("\n=== Per group: n | median rho_1 | TimesFM > persistence (%) by pooled quartile Q1..Q4 and overall | median paired dNSE | "
        "Spearman(rho_1, NSE_tfm) | Spearman(rho_1, dNSE) | win rate by rho_1 tercile WITHIN the group (T1 flashiest) ===")
    say(f"{'group':64s} {'n':>5s} {'rho1':>6s} | {'Q1':>5s} {'Q2':>5s} {'Q3':>5s} {'Q4':>5s} {'All':>5s} | {'dNSE':>7s} | {'r(NSE)':>7s} {'r(dNSE)':>7s} | {'T1':>5s} {'T2':>5s} {'T3':>5s}")
    for name, f in flags.items():
        d = df[f.fillna(False)]
        if len(d) < 20:
            say(f"{name:64s} {len(d):5d}  (too few)"); continue
        wq = {qq: win(d[d.q == qq]) for qq in ["Q1", "Q2", "Q3", "Q4"]}
        nq = {qq: int((d.q == qq).sum()) for qq in wq}
        r1 = spearmanr(d.ac1, d.tfm_s1, nan_policy="omit")
        r2 = spearmanr(d.ac1, d.dnse, nan_policy="omit")
        tb = pd.qcut(d.ac1.rank(method="first"), 3, labels=["T1", "T2", "T3"])
        wt = {t: win(d[tb == t]) for t in ["T1", "T2", "T3"]}
        say(f"{name:64s} {len(d):5d} {d.ac1.median():6.3f} | " + " ".join(f"{wq[qq]:5.1f}" for qq in wq) + f" {win(d):5.1f} | {d.dnse.median():+7.4f} | "
            f"{r1.statistic:+7.3f} {r2.statistic:+7.3f} | " + " ".join(f"{wt[t]:5.1f}" for t in wt))
        say(f"{'':64s} {'':5s} {'':6s} | " + " ".join(f"{nq[qq]:5d}" for qq in nq) + f" {len(d):5d}   (n per pooled quartile)")
        rows.append(dict(group=name, n=len(d), rho1_median=d.ac1.median(), **{f"win_{qq}": wq[qq] for qq in wq}, **{f"n_{qq}": nq[qq] for qq in nq},
                         win_all=win(d), dnse_median=d.dnse.median(), nse_tfm_median=d.tfm_s1.median(), nse_pers_median=d.pers_s1.median(),
                         spearman_rho1_nse=r1.statistic, spearman_rho1_dnse=r2.statistic, **{f"win_{t}": wt[t] for t in wt},
                         rho1_tercile_edges=f"{d.ac1.quantile(1/3):.3f}/{d.ac1.quantile(2/3):.3f}"))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "review6_regimes.csv", index=False)
    say("\nArchive composition of each group: " + "; ".join(f"{k.split(' (')[0]}: " + ", ".join(f"{ds} {n}" for ds, n in df[f.fillna(False)].dataset.value_counts().items())
                                                           for k, f in flags.items() if k != "all basins"))
    say("\nKEY QUESTION: within every group the pooled-quartile win rate falls from Q1 to Q4 and the within-group tercile win rate falls from T1 to T3 "
        "if and only if all rows above are monotone; Spearman(rho_1, dNSE) negative in every group = the gradient holds inside each regime.")
    mono = all((out[["win_Q1", "win_Q2", "win_Q3", "win_Q4"]].diff(axis=1).iloc[:, 1:] <= 0).all(axis=1))
    monot = all((out[["win_T1", "win_T2", "win_T3"]].diff(axis=1).iloc[:, 1:] <= 0).all(axis=1))
    say(f"Pooled-quartile win rate monotone decreasing in every group: {mono}; within-group tercile monotone: {monot}; "
        f"Spearman(rho_1, dNSE) < 0 in every group: {bool((out.spearman_rho1_dnse < 0).all())} (range {out.spearman_rho1_dnse.min():+.3f} .. {out.spearman_rho1_dnse.max():+.3f})")

    tex = [r"\begin{table}[htbp]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
           r"\caption{The memory gradient inside hydrological regime groups, every day scored. Groups are not mutually exclusive; snow fraction, aridity "
           r"(PET/P) and regulation are archive attributes (available for " + f"{int(has_att.sum()):,}" + r" basins), zero-flow share and BFI are flow "
           r"signatures (all basins). Columns: basins, median $\rho_1$, share of basins with TimesFM NSE above persistence by pooled $\rho_1$ quartile "
           r"(Q1 = flashiest) and overall, by $\rho_1$ tercile within the group (T1 = flashiest third), median paired $\Delta$NSE and the Spearman "
           r"correlations of $\rho_1$ with TimesFM NSE and with $\Delta$NSE.}",
           r"\label{tab:regimes}",
           r"\begin{tabular}{lrrccccccccrrr}", r"\toprule",
           r" & & & \multicolumn{5}{c}{TimesFM $>$ pers. (\%), pooled quartile} & \multicolumn{3}{c}{within-group tercile} & & \multicolumn{2}{c}{Spearman($\rho_1,\cdot$)} \\",
           r"\cmidrule(lr){4-8}\cmidrule(lr){9-11}\cmidrule(lr){13-14}",
           r"Group & $n$ & med.\ $\rho_1$ & Q1 & Q2 & Q3 & Q4 & All & T1 & T2 & T3 & med.\ $\Delta$NSE & NSE & $\Delta$NSE \\", r"\midrule"]
    short = {"snow (frac_snow >= 0.3)": r"Snow-dominated ($f_{\mathrm{snow}}\geq0.3$)", "arid (PET/P >= 2)": r"Arid (PET/P $\geq 2$)",
             "intermittent (zero-flow days > 5 %)": r"Intermittent (zero-flow days $>5$\,\%)", "baseflow-dominated (BFI >= 0.6)": r"Baseflow-dominated (BFI $\geq0.6$)",
             "regulated (upper quartile of archive index)": r"Regulated (upper quartile of archive index)",
             "rain-dominated perennial unregulated (complement, with attributes)": r"Rain-dominated perennial unregulated", "all basins": "All basins"}
    for r in out.itertuples():
        if r.group not in short:
            continue
        tex.append(f"{short[r.group]} & {r.n:,} & {r.rho1_median:.3f} & " + " & ".join(f"{getattr(r, f'win_{qq}'):.1f}" for qq in ["Q1", "Q2", "Q3", "Q4"])
                   + f" & {r.win_all:.1f} & " + " & ".join(f"{getattr(r, f'win_{t}'):.1f}" for t in ["T1", "T2", "T3"])
                   + f" & ${r.dnse_median:+.3f}$ & ${r.spearman_rho1_nse:+.2f}$ & ${r.spearman_rho1_dnse:+.2f}$" + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (RES / "table_review6_regimes.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (RES / "REVIEW6_REGIMES.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[OK] REVIEW6_REGIMES.txt, review6_regimes.csv, table_review6_regimes.tex")


if __name__ == "__main__":
    main()
