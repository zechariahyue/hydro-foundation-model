"""Figure for the forecast-combination result (review 6): median NSE by pooled rho_1 quartile and share of
basins beating persistence for persistence, TimesFM, the context AR(2), the TimesFM/persistence average and
the foundation-model-free AR(2)/persistence average, every day scored on 6,569 basins.

Inputs : $RESULTS_DIR/review6_blend_controls_per_basin.csv (written by review6_blend_controls.py)
Outputs: $FIGURES_DIR/figure_blend_controls.png (300 dpi); also copied to $AWR_COPY_DIR if that variable is set
Usage  : python experiments/analysis/review6_blend_figure.py   (CPU, seconds)
"""
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("RESULTS_DIR", HERE.parent / "results"))
FIG = Path(os.environ.get("FIGURES_DIR", HERE.parent / "figures"))
AWR = Path(os.environ["AWR_COPY_DIR"]) if os.environ.get("AWR_COPY_DIR") else None

SERIES = [("nse_pers", "Persistence", "#D55E00", ""), ("nse_tfm", "TimesFM", "#0072B2", ""),
          ("nse_ar2", "AR(2)", "#CC79A7", ""), ("nse_b_tfm_pers", "TimesFM + persistence", "#0072B2", "//"),
          ("nse_b_ar2_pers", "AR(2) + persistence", "#CC79A7", "//")]
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "legend.fontsize": 9})


def main():
    d = pd.read_csv(RES / "review6_blend_controls_per_basin.csv", dtype={"basin_id": str})
    d["q"] = d["q"].astype(str).str.replace("Q", "").astype(int)
    groups = [("Q1\n(flashiest)", d.q == 1), ("Q2", d.q == 2), ("Q3", d.q == 3), ("Q4\n(most damped)", d.q == 4),
              ("All", np.ones(len(d), bool))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    w = 0.16
    x = np.arange(len(groups))
    for k, (col, lab, c, hatch) in enumerate(SERIES):
        med = [d.loc[m, col].median() for _, m in groups]
        win = [100 * (d.loc[m, col] > d.loc[m, "nse_pers"]).mean() for _, m in groups]
        kw = dict(color=c if not hatch else "white", edgecolor=c, hatch=hatch, linewidth=1.2, label=lab)
        axes[0].bar(x + (k - 2) * w, med, w, **kw)
        axes[1].bar(x + (k - 2) * w, win, w, **kw)
    axes[0].set_ylabel("Median NSE (every day scored)")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_title("(a) Median NSE by memory quartile")
    axes[1].set_ylabel("Basins with NSE above persistence (%)")
    axes[1].axhline(50, color="k", lw=0.8, ls="--")
    axes[1].set_ylim(0, 100)
    axes[1].set_title("(b) Share of basins beating persistence")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([g for g, _ in groups])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="upper left", frameon=False, ncol=1)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    out = FIG / "figure_blend_controls.png"
    fig.savefig(out, dpi=300)
    if AWR is not None and AWR.exists():
        shutil.copy(out, AWR / out.name)
    # numbers for the caption
    for col, lab, _, _ in SERIES:
        print(lab, [round(d.loc[m, col].median(), 3) for _, m in groups],
              [round(100 * (d.loc[m, col] > d.loc[m, "nse_pers"]).mean(), 1) for _, m in groups])
    print("[OK]", out)


if __name__ == "__main__":
    main()
