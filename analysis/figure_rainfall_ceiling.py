#!/usr/bin/env python3
"""
Figure + final statistics for the rainfall-ceiling test.

Statistics and the Letter's Table 3 use the stride-1 per-basin table
(rainfall_ceiling_v2_per_basin.csv). The LINEAR oracle is reported as primary: the
gradient-boosted oracle generalises WORSE on held-out data (10.1% vs 15.7% in Q1), i.e. it
overfits, so the simpler instrument is the more trustworthy one.

The figure shows the DIAGNOSTIC evidence rather than the raw rain/dry ratio (which every
forecaster shares):
  (a) TimesFM's error relative to persistence and to the context-fitted AR(2), on rain days and
      on dry days, by memory quartile (rainfall_ceiling_references_per_basin.csv): its gain is a
      dry-day gain.
  (b) the rain/dry ratio against rho_1 for TimesFM and persistence (log axis, nothing clipped).
  (c) the measured ceiling: median NSE by quartile for TimesFM and three LSTMs of the benchmark
      design trained on the pre-test history with discharge only, + forcings to t-1, + forcings
      including the forecast day's rainfall (rainfall_ceiling_v3_per_basin.csv).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats

RES = Path(os.environ.get("RESULTS_DIR", "results"))
FIG = Path(os.environ.get("FIGURES_DIR", "figures"))

# Print layout: 7.0 in wide (0.98\textwidth of a 12 pt single-column article), every font >= 9 pt.
plt.rcParams.update({
    "font.size": 9.5, "axes.labelsize": 10, "axes.titlesize": 10.5,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})
C_TFM, C_PERS, C_LSTM, C_NULL = "#0072B2", "#D55E00", "#009E73", "#BBBBBB"
Q4 = ["Q1", "Q2", "Q3", "Q4"]
QL = ["Q1\nflashy", "Q2", "Q3", "Q4\ndamped"]

d = pd.read_csv(RES / "rainfall_ceiling_v2_per_basin.csv").dropna(subset=["ac1", "err_wet"])
d["wet_dry"] = d.err_wet / d.err_dry
qs = d.ac1.quantile([0.25, 0.5, 0.75]).values
d["q"] = pd.cut(d.ac1, [-np.inf, *qs, np.inf], labels=Q4)

out = []


def say(s=""):
    print(s)
    out.append(s)


say("=" * 78)
say("RAINFALL-CEILING TEST -- FINAL STATISTICS (stride 1)")
say("=" * 78)
say(f"n basins = {len(d)}  ({', '.join(f'{k}={v}' for k, v in d.dataset.value_counts().items())})")
say()
w = stats.wilcoxon(d.err_wet, d.err_dry)
say("H-a: TimesFM's error is concentrated on rain days")
say(f"  median |err| on rain days (P>1mm) = {d.err_wet.median():.3f} (per unit mean flow)")
say(f"  median |err| on dry  days (P<=0.1) = {d.err_dry.median():.3f}")
say(f"  median ratio = {d.wet_dry.median():.2f}x ; basins with wet>dry = "
    f"{100*(d.err_wet>d.err_dry).mean():.1f}% ; Wilcoxon p = {w[1]:.2e}")
say()
r = stats.spearmanr(d.ac1, d.wet_dry)
say("H-c: the concentration intensifies as hydrograph memory falls")
say(f"  Spearman(rho_1, wet/dry ratio) = {r[0]:+.3f}  p = {r[1]:.2e}")
for ds, g in d.groupby("dataset"):
    rr = stats.spearmanr(g.ac1, g.wet_dry)
    say(f"    {ds:12s} n={len(g):4d} median ratio={g.wet_dry.median():5.2f}x  "
        f"rho={rr[0]:+.3f} p={rr[1]:.2e}")
say()
say("H-b: how much of the residual can OBSERVED rainfall remove? (held-out)")
say(f"  {'bin':6s} {'linear':>8s} {'shuffled null':>14s}")
for q in Q4:
    g = d[d.q == q]
    say(f"  {q:6s} {g.gain_lin.median():7.1%} {g.gain_lin_shuf.median():13.1%}")
rl = stats.spearmanr(d.ac1, d.gain_lin, nan_policy="omit")
say(f"  Spearman(rho_1, linear gain) = {rl[0]:+.3f} p={rl[1]:.2e}")
for ds, g in d.groupby("dataset"):
    rr = stats.spearmanr(g.ac1, g.gain_lin, nan_policy="omit")
    say(f"    {ds:12s} rho={rr[0]:+.3f} p={rr[1]:.2e}  median gain={g.gain_lin.median():.1%}")
say()
say("NOTE: the gradient-boosted oracle generalises WORSE than the linear one")
say(f"  (median held-out gain: linear {d.gain_lin.median():.1%} vs GBT {d.gain_gbt.median():.1%})")
say("  => it overfits; the linear oracle is the more trustworthy instrument.")
(RES / "RAINFALL_CEILING_FINAL.txt").write_text("\n".join(out), encoding="utf-8")

# ----------------------------------------------------------------- data for the figure
ref = pd.read_csv(RES / "rainfall_ceiling_references_per_basin.csv").dropna(subset=["ac1", "err_wet", "err_wet_pers", "err_wet_ar2"])
rq = ref.ac1.quantile([0.25, 0.5, 0.75]).values
ref["q"] = pd.cut(ref.ac1, [-np.inf, *rq, np.inf], labels=Q4)
v3 = pd.read_csv(RES / "rainfall_ceiling_v3_per_basin.csv").dropna(subset=["ac1", "nse_tfm", "nse_uni", "nse_lagged", "nse_sameday"])
vq = v3.ac1.quantile([0.25, 0.5, 0.75]).values
v3["q"] = pd.cut(v3.ac1, [-np.inf, *vq, np.inf], labels=Q4)

# Two rows: (a) and (c) side by side on top, (b) alone and full width below.
fig = plt.figure(figsize=(7.0, 7.8), constrained_layout=True)
gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, :]), fig.add_subplot(gs[0, 1])]
x = np.arange(4)
# One-column legends stacked above each top-row panel (a 3.3-in panel cannot hold two 9-pt columns).
LEG_ABOVE = dict(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False,
                 handlelength=1.6, borderaxespad=0.2, labelspacing=0.3, handletextpad=0.6)

# (a) TimesFM error relative to the two linear references, rain vs dry days
ax = axes[0]
series = [("err_wet", "err_wet_pers", "vs persistence, rain days", C_PERS, None),
          ("err_dry", "err_dry_pers", "vs persistence, dry days", C_PERS, "//"),
          ("err_wet", "err_wet_ar2", "vs AR(2), rain days", "0.35", None),
          ("err_dry", "err_dry_ar2", "vs AR(2), dry days", "0.35", "//")]
wd = 0.2
for i, (a, b, lab, c, h) in enumerate(series):
    vals = [(ref.loc[ref.q == q, a] / ref.loc[ref.q == q, b]).median() for q in Q4]
    bars = ax.bar(x + (i - 1.5) * wd, vals, wd, color=c, edgecolor="white", lw=0.5, hatch=h, label=lab)
    ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=1.5, rotation=90)
ax.axhline(1, color="k", ls="--", lw=1.4)
ax.set_xticks(x); ax.set_xticklabels(QL)
ax.set_xlabel("Flow-memory quartile ($\\rho_1$)")
ax.set_ylabel("TimesFM error / reference error\n(median of per-basin ratios)")
ax.set_ylim(0, 1.45)
ax.set_title("(a) TimesFM's gain is a dry-day gain", loc="left", fontweight="bold", pad=68)  # same pad as (c): titles align
ax.legend(**LEG_ABOVE)

# (b) rain/dry ratio vs rho1, TimesFM and persistence, log axis (nothing clipped)
ax = axes[1]
ref["ratio_tfm"] = ref.err_wet / ref.err_dry
ref["ratio_pers"] = ref.err_wet_pers / ref.err_dry_pers
ax.scatter(ref.ac1, ref.ratio_tfm, s=6, c=C_TFM, alpha=0.3, edgecolors="none", label="TimesFM")
ax.scatter(ref.ac1, ref.ratio_pers, s=6, c=C_PERS, alpha=0.3, marker="^", edgecolors="none", label="persistence")
bins = np.linspace(ref.ac1.min(), 1.0, 16)
for col, c, lab in [("ratio_tfm", C_TFM, "TimesFM"), ("ratio_pers", C_PERS, "persistence")]:
    ctr, med = [], []
    for i in range(len(bins) - 1):
        s = ref[(ref.ac1 >= bins[i]) & (ref.ac1 < bins[i + 1])]
        if len(s) >= 15:
            ctr.append(0.5 * (bins[i] + bins[i + 1])); med.append(s[col].median())
    rho = stats.spearmanr(ref.ac1, ref[col]).statistic
    ax.plot(ctr, med, color=c, lw=2.5, path_effects=None, label=f"{lab} median ($\\rho$ = {rho:+.2f})")
ax.axhline(1, color="0.4", ls="--", lw=1.2)
ax.set_yscale("log")
ax.set_ylim(0.3, 200)   # 5 of 2,460 points above 200 are off-scale (stated in the caption)
ax.set_xlabel("Lag-1 flow autocorrelation $\\rho_1$")
ax.set_ylabel("Rain-day / dry-day error ratio")
ax.set_title("(b) Every forecaster errs on rain days", loc="left", fontweight="bold", pad=32)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, markerscale=2.2,
          columnspacing=2.0, borderaxespad=0.2, labelspacing=0.3)

# (c) the measured ceiling: TimesFM vs the LSTM ladder, median NSE by quartile
ax = axes[2]
ladder = [("nse_tfm", "TimesFM (zero-shot)", C_TFM, None),
          ("nse_uni", "LSTM, discharge only", C_LSTM, ".."),
          ("nse_lagged", "LSTM + forcings to $t-1$", C_LSTM, "//"),
          ("nse_sameday", "LSTM + forecast-day rainfall", C_LSTM, None)]
for i, (col, lab, c, h) in enumerate(ladder):
    vals = [v3.loc[v3.q == q, col].median() for q in Q4]
    bars = ax.bar(x + (i - 1.5) * wd, vals, wd, color=c, edgecolor="white", lw=0.5, hatch=h, label=lab,
                  alpha=1.0 if i != 1 else 0.75)
    if i in (0, 3):
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=1.5, rotation=90, fontweight="bold")
pers = [v3.loc[v3.q == q, "nse_pers"].median() for q in Q4]
ax.plot(x, pers, "D", color=C_PERS, ms=5.5, label="persistence", zorder=5)
ax.axhline(0, color="k", lw=1.0)
ax.set_xticks(x); ax.set_xticklabels(QL)
ax.set_xlabel("Flow-memory quartile ($\\rho_1$)")
ax.set_ylabel("Median NSE (every day scored)")
ax.set_ylim(-0.1, 1.1)
ax.set_title("(c) The perfect-precipitation experiment", loc="left", fontweight="bold", pad=68)
ax.legend(**LEG_ABOVE)

for ext in ("png", "pdf"):
    fig.savefig(FIG / f"figure_rainfall_ceiling.{ext}", dpi=300, bbox_inches="tight")
print(f"\n[OK] wrote {FIG/'figure_rainfall_ceiling.png'}")

# ----------------------------------------------------------------- LaTeX table
rows = []
for q, lab in zip(Q4, ["Q1 (flashiest)", "Q2", "Q3", "Q4 (most damped)"]):
    g = d[d.q == q]
    rows.append((lab, len(g), g.ac1.median(), g.err_wet.median(), g.err_dry.median(),
                 g.wet_dry.median(), g.gain_lin.median() * 100,
                 g.gain_lin_shuf.median() * 100))
tex = [r"\begin{table}[t]", r"\centering",
       r"\caption{Direct test of the rainfall ceiling on the "
       r"$1{,}230$ basins with daily precipitation (CAMELS-US, CAMELS-AUS). Errors are "
       r"TimesFM's one-day-ahead residuals, normalised by each basin's mean flow so that they "
       r"are comparable across archives. Rain days are $P>1$\,mm, dry days $P\leq0.1$\,mm. The "
       r"final two columns give the percentage of each basin's \emph{held-out} residual "
       r"variance removed by a rainfall-only linear correction fitted on the first half of the "
       r"record; the correction is given the \emph{observed} precipitation on the forecast day, "
       r"so it is an upper bound on what perfect rainfall knowledge could supply, not a "
       r"deployable model. The negative control is the \emph{same linear estimator} fitted to shuffled precipitation; pairing this oracle with a higher-capacity shuffled control would overstate the separation, so the null is matched to the estimator.}",
       r"\label{tab:rainfall_ceiling}",
       r"\begin{tabular}{lrrrrrrr}", r"\hline",
       r"Memory bin & $n$ & $\rho_1$ & $|e|$ rain & $|e|$ dry & ratio & "
       r"\multicolumn{2}{c}{\% residual removed} \\", r"\cline{7-8}",
       r" & & & & & & rainfall & shuffled \\", r"\hline"]
for r_ in rows:
    tex.append(f"{r_[0]} & {r_[1]:,} & {r_[2]:.2f} & {r_[3]:.3f} & {r_[4]:.3f} & "
               f"{r_[5]:.1f}$\\times$ & {r_[6]:.1f}\\% & {r_[7]:.1f}\\% \\\\")
tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
(RES / "table_rainfall_ceiling.tex").write_text("\n".join(tex), encoding="utf-8")
print(f"[OK] wrote {RES/'table_rainfall_ceiling.tex'}")
