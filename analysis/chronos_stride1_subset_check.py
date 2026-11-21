"""Does every-day scoring move Chronos the way it moves TimesFM? (stratified subset)

Reads chronos_stride1_subset.csv (models/run_chronos_stride1_subset.py) and the TimesFM/persistence/
AR(2) every-day scores (stride1_per_basin.csv) for the same basins. Reports, per archive and per pooled
rho_1 quartile (quartiles of the full benchmark set): Chronos > persistence and Chronos > TimesFM at the
seventh-day stride (shipped draw and this run's offset-0 draw) and at every day; medians.
Outputs: CHRONOS_STRIDE1_SUBSET.txt, chronos_stride1_subset_summary.csv
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parents[1] / "results"
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


c = pd.read_csv(RES / "chronos_stride1_subset.csv", dtype={"basin_id": str})
per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_csv", "pers_csv"])
per["q"] = pd.qcut(per.ac1, 4, labels=["Q1", "Q2", "Q3", "Q4"])
d = c.merge(per[["dataset", "basin_id", "ac1", "q", "tfm_csv", "tfm_s1", "pers_csv", "pers_s1", "ar2_csv", "ar2_s1"]], on=["dataset", "basin_id"])
say(f"Subset basins with every-day Chronos: {len(d)} ({d.groupby('dataset').size().to_dict()})")
say(f"Chronos seventh-day, this draw vs shipped draw: median |diff| {(d.nse_chr_s7 - d.nse_chr_csv).abs().median():.3f} "
    f"(sampling noise of 20 trajectories); win vs persistence shipped {100 * (d.nse_chr_csv > d.pers_csv).mean():.1f}% vs re-drawn {100 * (d.nse_chr_s7 > d.pers_csv).mean():.1f}%")
rows = []


def line(name, g):
    r = dict(unit=name, n=len(g),
             chr_pers_s7=100 * (g.nse_chr_s7 > g.pers_csv).mean(), chr_pers_s1=100 * (g.nse_chr_s1 > g.pers_s1).mean(),
             chr_tfm_s7=100 * (g.nse_chr_s7 > g.tfm_csv).mean(), chr_tfm_s1=100 * (g.nse_chr_s1 > g.tfm_s1).mean(),
             chr_ar2_s7=100 * (g.nse_chr_s7 > g.ar2_csv).mean(), chr_ar2_s1=100 * (g.nse_chr_s1 > g.ar2_s1).mean(),
             tfm_pers_s7=100 * (g.tfm_csv > g.pers_csv).mean(), tfm_pers_s1=100 * (g.tfm_s1 > g.pers_s1).mean(),
             med_chr_s7=g.nse_chr_s7.median(), med_chr_s1=g.nse_chr_s1.median(), med_tfm_s1=g.tfm_s1.median(), med_pers_s1=g.pers_s1.median())
    rows.append(r)
    say(f"{name:14s} {len(g):4d} | {r['chr_pers_s7']:6.1f} {r['chr_pers_s1']:6.1f} | {r['chr_tfm_s7']:6.1f} {r['chr_tfm_s1']:6.1f} | "
        f"{r['chr_ar2_s7']:6.1f} {r['chr_ar2_s1']:6.1f} | {r['tfm_pers_s7']:6.1f} {r['tfm_pers_s1']:6.1f} | {r['med_chr_s7']:6.3f} {r['med_chr_s1']:6.3f} {r['med_tfm_s1']:6.3f} {r['med_pers_s1']:6.3f}")


say(f"\n{'unit':14s} {'n':>4s} | {'Chr>pers 7th':>6s} {'every':>6s} | {'Chr>TFM 7th':>6s} {'every':>6s} | {'Chr>AR2 7th':>6s} {'every':>6s} | {'TFM>pers 7th':>6s} {'every':>6s} | {'med Chr7':>6s} {'Chr1':>6s} {'TFM1':>6s} {'pers1':>6s}")
for ds, g in d.groupby("dataset", sort=False):
    line(ds, g)
for qq in ["Q1", "Q2", "Q3", "Q4"]:
    line(f"pooled {qq}", d[d.q == qq])
line("pooled all", d)
say(f"\nSpearman(rho1, NSE_Chronos): seventh-day {stats.spearmanr(d.ac1, d.nse_chr_s7).statistic:+.3f}, every-day {stats.spearmanr(d.ac1, d.nse_chr_s1).statistic:+.3f}")
for qq in ["Q1", "Q2", "Q3", "Q4"]:
    g = d[d.q == qq]
    pss7 = (1 - (1 - g.nse_chr_s7) / (1 - g.pers_csv)).median(); pss1 = (1 - (1 - g.nse_chr_s1) / (1 - g.pers_s1)).median()
    say(f"  {qq}: median PSS Chronos vs persistence seventh-day {pss7:+.3f}, every-day {pss1:+.3f}")
pd.DataFrame(rows).to_csv(RES / "chronos_stride1_subset_summary.csv", index=False)
(RES / "CHRONOS_STRIDE1_SUBSET.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] CHRONOS_STRIDE1_SUBSET.txt")
