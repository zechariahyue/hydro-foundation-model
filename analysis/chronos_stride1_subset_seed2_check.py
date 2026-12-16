"""Is the Chronos every-day subset result a property of one sampling draw?

The 2026-11-21 subset run (chronos_stride1_subset.csv) set no torch seed. This compares it with an
independent 20-trajectory draw on the identical 600 basins (run_chronos_stride1_subset.py --seed 2
--out_suffix _seed2 -> chronos_stride1_subset_seed2.csv): per pooled rho_1 quartile and per archive,
Chronos > persistence / Chronos > TimesFM at every day and at the seventh-day stride for both draws,
the per-basin NSE difference between draws, and the Spearman(rho_1, NSE) for each.
Outputs: CHRONOS_STRIDE1_SUBSET_SEED2.txt, chronos_stride1_subset_seed2_summary.csv
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RES = Path(__file__).resolve().parents[1] / "results"
L = []


def say(s=""):
    print(s)
    L.append(s)


a = pd.read_csv(RES / "chronos_stride1_subset.csv", dtype={"basin_id": str})
b = pd.read_csv(RES / "chronos_stride1_subset_seed2.csv", dtype={"basin_id": str})
per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_s1", "pers_s1"])
d = a.merge(b, on=["dataset", "basin_id", "q_arch", "n_s1", "nse_pers_s1", "nse_pers_s7", "nse_chr_csv"], suffixes=("_a", "_b"))
assert len(d) == len(a) == len(b) == 600, (len(d), len(a), len(b))
d = d.merge(per[["dataset", "basin_id", "ac1", "q", "tfm_s1", "tfm_csv"]], on=["dataset", "basin_id"])
assert len(d) == 600

say(f"Subset basins in both draws: {len(d)} ({d.dataset.value_counts().sort_index().to_dict()})")
dd = d.nse_chr_s1_b - d.nse_chr_s1_a
say(f"Every-day Chronos NSE, draw 2 minus draw 1: median {dd.median():+.4f}, median |diff| {dd.abs().median():.4f}, "
    f"90th pct |diff| {dd.abs().quantile(0.9):.4f}, max |diff| {dd.abs().max():.3f}; Spearman between draws {stats.spearmanr(d.nse_chr_s1_a, d.nse_chr_s1_b)[0]:.4f}")
d7 = d.nse_chr_s7_b - d.nse_chr_s7_a
say(f"Seventh-day Chronos NSE, draw 2 minus draw 1: median |diff| {d7.abs().median():.4f}")
say("Ensemble = mean of the two draws' per-basin NSE is NOT a forecast ensemble; only per-draw rates are reported.")
say()
say(f"{'unit':14s} {'n':>5s} | {'Chr>pers every d1':>18s} {'d2':>6s} | {'Chr>TFM every d1':>17s} {'d2':>6s} | {'Chr>pers 7th d1':>16s} {'d2':>6s} | {'med Chr1 d1':>11s} {'d2':>6s}")
rows = []


def line(name, g):
    r = dict(unit=name, n=len(g),
             chr_gt_pers_s1_d1=100 * (g.nse_chr_s1_a > g.nse_pers_s1).mean(), chr_gt_pers_s1_d2=100 * (g.nse_chr_s1_b > g.nse_pers_s1).mean(),
             chr_gt_tfm_s1_d1=100 * (g.nse_chr_s1_a > g.tfm_s1).mean(), chr_gt_tfm_s1_d2=100 * (g.nse_chr_s1_b > g.tfm_s1).mean(),
             chr_gt_pers_s7_d1=100 * (g.nse_chr_s7_a > g.nse_pers_s7).mean(), chr_gt_pers_s7_d2=100 * (g.nse_chr_s7_b > g.nse_pers_s7).mean(),
             med_chr_s1_d1=g.nse_chr_s1_a.median(), med_chr_s1_d2=g.nse_chr_s1_b.median())
    rows.append(r)
    say(f"{name:14s} {r['n']:5d} | {r['chr_gt_pers_s1_d1']:18.1f} {r['chr_gt_pers_s1_d2']:6.1f} | {r['chr_gt_tfm_s1_d1']:17.1f} {r['chr_gt_tfm_s1_d2']:6.1f} | "
        f"{r['chr_gt_pers_s7_d1']:16.1f} {r['chr_gt_pers_s7_d2']:6.1f} | {r['med_chr_s1_d1']:11.3f} {r['med_chr_s1_d2']:6.3f}")


for ds in ["CAMELS-US", "CAMELS-AUS", "CAMELS-IND", "CAMELS-CL", "LamaH-CE", "CAMELS-BR"]:
    line(ds, d[d.dataset == ds])
for q in [1, 2, 3, 4]:
    line(f"pooled Q{q}", d[d.q == f"Q{q}"])
line("pooled all", d)
say()
say(f"Spearman(rho1, every-day NSE_Chronos): draw 1 {stats.spearmanr(d.ac1, d.nse_chr_s1_a)[0]:+.3f}, draw 2 {stats.spearmanr(d.ac1, d.nse_chr_s1_b)[0]:+.3f}")
for q in [1, 2, 3, 4]:
    g = d[d.q == f"Q{q}"]
    pss = lambda x: (1 - (1 - x) / (1 - g.nse_pers_s1)).median()
    say(f"  Q{q}: median PSS Chronos vs persistence every day: draw 1 {pss(g.nse_chr_s1_a):+.3f}, draw 2 {pss(g.nse_chr_s1_b):+.3f}")
pd.DataFrame(rows).to_csv(RES / "chronos_stride1_subset_seed2_summary.csv", index=False)
(RES / "CHRONOS_STRIDE1_SUBSET_SEED2.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
print("[OK] wrote CHRONOS_STRIDE1_SUBSET_SEED2.txt, chronos_stride1_subset_seed2_summary.csv")
