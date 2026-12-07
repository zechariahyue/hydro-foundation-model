"""Review-6 incremental-skill map: gauges coloured by the every-day paired dNSE = NSE_TimesFM - NSE_persistence.

Mirrors the SI absolute-skill map (build_real_basin_map.plot_skill: same extent 130W-160E / 57S-62N, coastline,
graticule, marker size) with a diverging colormap centred at 0 and clipped to [-0.3, +0.3] (clip stated in the
colorbar label). Coordinates from build_real_basin_map.LOADERS (LamaH-CE EPSG:3035 inverted there), scores from
stride1_per_basin.csv (tfm_s1, pers_s1). Prints and records the share of gauges with dNSE > +0.05, < -0.05 and in between.

Inputs : $RESULTS_DIR/stride1_per_basin.csv, the gauge coordinate tables read by build_real_basin_map.py
Outputs: $FIGURES_DIR/figure_si_incremental_skill_map.{png,pdf} (also copied to $AWR_COPY_DIR if that variable is set),
         $RESULTS_DIR/REVIEW6_SKILL_MAP.txt
Usage  : python experiments/analysis/review6_skill_map.py      (run from the repo root; CPU, seconds)
"""
import os
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_real_basin_map import LOADERS, norm, base_ax  # noqa: E402

RES = Path(os.environ.get("RESULTS_DIR", HERE.parent / "results"))
FIG = Path(os.environ.get("FIGURES_DIR", HERE.parent / "figures"))
AWR = Path(os.environ["AWR_COPY_DIR"]) if os.environ.get("AWR_COPY_DIR") else None
CLIP, THR = 0.3, 0.05


def main():
    plt.rcParams.update({"font.size": 11, "axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10})
    per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_s1", "pers_s1"])
    per["dnse"] = per.tfm_s1 - per.pers_s1
    rows, lines = [], []
    for ds, loader in LOADERS.items():
        cm = loader()
        g = per[per.dataset == ds]
        hit = 0
        for r in g.itertuples():
            c = cm.get(norm(r.basin_id))
            if c is None or pd.isna(c[0]) or pd.isna(c[1]):
                continue
            rows.append(dict(dataset=ds, lat=float(c[0]), lon=float(c[1]), dnse=r.dnse)); hit += 1
        lines.append(f"{ds:12s} mapped {hit:5d} / {len(g):5d} scored basins")
    df = pd.DataFrame(rows)
    assert df.lon.between(-130, 160).all() and df.lat.between(-57, 62).all(), "gauge outside the cropped map"
    pos, neg = (df.dnse > THR).mean(), (df.dnse < -THR).mean()
    lines.append(f"TOTAL mapped {len(df)} of {len(per)} basins with every-day scores")
    lines.append(f"dNSE = NSE_TimesFM - NSE_persistence (every day): > +{THR:g}: {100 * pos:.1f} %; < -{THR:g}: {100 * neg:.1f} %; "
                 f"within +/-{THR:g}: {100 * (1 - pos - neg):.1f} %; clipped to [-{CLIP:g}, +{CLIP:g}] on the map: {100 * (df.dnse.abs() > CLIP).mean():.1f} % of gauges "
                 f"(below -{CLIP:g}: {100 * (df.dnse < -CLIP).mean():.1f} %, above +{CLIP:g}: {100 * (df.dnse > CLIP).mean():.1f} %)")
    for ds, g in df.groupby("dataset"):
        lines.append(f"  {ds:12s} > +{THR:g}: {100 * (g.dnse > THR).mean():5.1f} %  < -{THR:g}: {100 * (g.dnse < -THR).mean():5.1f} %  median dNSE {g.dnse.median():+.4f}")

    fig, ax = plt.subplots(figsize=(12, 5.6))
    base_ax(ax, "")
    d = df.copy()
    d["c"] = d.dnse.clip(-CLIP, CLIP)
    d = d.iloc[np.argsort(d.dnse.abs().values)]              # largest |dNSE| drawn last, on top
    sc = ax.scatter(d.lon, d.lat, s=6, c=d.c, cmap="RdBu", vmin=-CLIP, vmax=CLIP, alpha=0.8, edgecolors="none", zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.85, pad=0.02, extend="both")
    cb.set_label(f"$\\Delta$NSE = NSE$_\\mathrm{{TimesFM}}$ $-$ NSE$_\\mathrm{{persistence}}$\n(every day scored; clipped to $\\pm{CLIP:g}$)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"figure_si_incremental_skill_map.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    if AWR is not None and AWR.exists():
        shutil.copy(FIG / "figure_si_incremental_skill_map.png", AWR / "figure_si_incremental_skill_map.png")
    (RES / "REVIEW6_SKILL_MAP.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("[OK] figure_si_incremental_skill_map.png/.pdf, REVIEW6_SKILL_MAP.txt")


if __name__ == "__main__":
    main()
