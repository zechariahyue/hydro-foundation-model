"""Aridity on one scale: Spearman(PET/P, TimesFM NSE) over the basins with an archive aridity attribute.

Until 2026-12-12 the harmonised attribute table (results/basin_attributes.csv) stored a z-scored aridity for CAMELS-US
and P/PET for CAMELS-IND, so a pooled rank correlation over its `aridity` column mixed three scales, and this script
rebuilt PET/P itself (CAMELS-US from the raw camels_clim.txt `aridity` column, CAMELS-IND by inversion). Since
2026-12-12 build_basin_attributes.py writes PET/P for every archive, so the column is used as is and the two blocks
below ("mixed-scale column" = the column as stored, "PET/P on one scale") must now be identical; the first block is
kept so the pre-fix output (REVIEW6_ARIDITY_CHECK_pre_aridity_fix.txt) can be compared line by line. Reports
Spearman(PET/P, NSE) for TimesFM, persistence and the paired dNSE at the seventh-day and every-day strides, pooled
and per archive.

Inputs : $RESULTS_DIR/basin_attributes.csv, stride1_per_basin.csv
Outputs: $RESULTS_DIR/REVIEW6_ARIDITY_CHECK.txt
Usage  : python experiments/analysis/review6_aridity_check.py   (CPU, seconds)
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("RESULTS_DIR", HERE.parent / "results"))
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def norm_id(ds, b):
    b = str(b)
    if ds == "CAMELS-US":
        return b.zfill(8)
    if ds == "CAMELS-AUS":
        return b.lstrip("0")
    if ds == "LamaH-CE":
        return b.replace("ID_", "")
    return b


def main():
    a = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
    a["key"] = [norm_id(d, b) for d, b in zip(a.dataset, a.bid)]
    s1 = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
    s1["key"] = [norm_id(d, b) for d, b in zip(s1.dataset, s1.basin_id)]
    d = a.merge(s1[["dataset", "key", "tfm_s1", "pers_s1"]], on=["dataset", "key"], how="left")
    d["petp_mixed"] = d["aridity"]                 # the column as stored (PET/P everywhere since 2026-12-12)
    d["petp"] = d["aridity"].astype(float)         # no per-archive conversion any more (see docstring)
    d = d[np.isfinite(d.petp) & np.isfinite(d.nse_timesfm)]
    say(f"Basins with an aridity attribute and a seventh-day TimesFM NSE: {len(d)}; per archive "
        + ", ".join(f"{k} {v}" for k, v in d.dataset.value_counts().items()))
    say("Per-archive median PET/P after harmonisation: " + ", ".join(f"{k} {v:.2f}" for k, v in d.groupby('dataset').petp.median().items()))
    say("")
    for col, lab in [("petp_mixed", "mixed-scale column (as in basin_attributes.csv)"), ("petp", "PET/P on one scale")]:
        say(f"=== Spearman({lab}, .) ===")
        for y, yl in [("nse_timesfm", "TimesFM NSE, seventh day"), ("tfm_s1", "TimesFM NSE, every day"),
                      ("nse_persistence", "persistence NSE, seventh day"), ("pers_s1", "persistence NSE, every day"),
                      ("ac1", "rho_1")]:
            x = d[[col, y]].dropna()
            r, p = spearmanr(x.iloc[:, 0], x.iloc[:, 1])
            say(f"  {yl:32s} n={len(x):5d}  rho={r:+.3f}  p={p:.2g}")
        x = d[[col, "tfm_s1", "pers_s1"]].dropna()
        r, p = spearmanr(x[col], x.tfm_s1 - x.pers_s1)
        say(f"  {'paired dNSE (TFM - pers), every day':32s} n={len(x):5d}  rho={r:+.3f}  p={p:.2g}")
        say("  per archive, Spearman with every-day TimesFM NSE: " + ", ".join(
            f"{k} {spearmanr(g[col], g.tfm_s1)[0]:+.2f}" for k, g in d.dropna(subset=[col, 'tfm_s1']).groupby('dataset')))
        say("")
    (RES / "REVIEW6_ARIDITY_CHECK.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("[OK] REVIEW6_ARIDITY_CHECK.txt")


if __name__ == "__main__":
    main()
