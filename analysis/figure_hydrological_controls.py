#!/usr/bin/env python3
"""
Figure: hydrological controls on zero-shot foundation-model skill.

(a) Zero-shot skill is governed by the memory of the hydrograph.
(b) SIGN TEST -- share of basins in which TimesFM beats lag-1 persistence and the
    context-fitted AR(2), every day (primary) and every seventh day (common protocol),
    with Chronos and PatchTST at the seventh day, by flow-memory quartile.
(c) Persistence skill score by flashiness quartile (how much of persistence's
    squared error the FM actually removes).
(d) Flow dynamics dominate; static catchment descriptors barely matter.

Fonts are deliberately large -- reviewers flagged unreadable figure text.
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

plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14.5,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11.5,
    "axes.spines.top": False, "axes.spines.right": False,
})

C_TFM, C_CHR, C_PTS, C_PERS = "#0072B2", "#E69F00", "#999999", "#D55E00"

df = pd.read_csv(RES / "basin_attributes.csv")
BB = pd.read_csv(RES / "spatial_block_bootstrap.csv")
PRO = pd.read_csv(RES / "prospective_screening.csv", dtype={"bid": str})
df = df[df["nse_timesfm"].notna() & df["nse_persistence"].notna()].copy()


def pss(m, ref):
    den = 1.0 - ref
    out = 1.0 - (1.0 - m) / den
    out[np.abs(den) < 1e-6] = np.nan
    return out


for m in ["timesfm", "chronos", "patchtst"]:
    df[f"pss_{m}"] = pss(df[f"nse_{m}"], df["nse_persistence"])
    df[f"win_{m}"] = (df[f"nse_{m}"] > df["nse_persistence"]).astype(float)

qs = df["ac1"].quantile([0.25, 0.5, 0.75]).values
df["mem_q"] = pd.cut(df["ac1"], [-np.inf, *qs, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
rq = df["rbi"].quantile([0.25, 0.5, 0.75]).values
df["rbi_q"] = pd.cut(df["rbi"], [-np.inf, *rq, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])

fig, axes = plt.subplots(2, 2, figsize=(12, 9.6))  # smaller canvas = larger type at page width

# ---- (a) skill vs memory -------------------------------------------------
ax = axes[0, 0]
d = df.dropna(subset=["ac1", "nse_timesfm"])
hb = ax.hexbin(d["ac1"], d["nse_timesfm"].clip(-0.5, 1.0), gridsize=45,
               cmap="Blues", bins="log", mincnt=1, linewidths=0)
cb = fig.colorbar(hb, ax=ax, pad=0.02)
cb.set_label("basins (log)", fontsize=11)
# median NSE in AC1 bins
bins = np.linspace(d["ac1"].min(), 1.0, 21)
ctr, med = [], []
for i in range(len(bins) - 1):
    s = d[(d["ac1"] >= bins[i]) & (d["ac1"] < bins[i + 1])]
    if len(s) >= 25:
        ctr.append(0.5 * (bins[i] + bins[i + 1]))
        med.append(s["nse_timesfm"].median())
ax.plot(ctr, med, color=C_TFM, lw=3, label="TimesFM median")
xx = np.linspace(0.4, 1.0, 50)
ax.plot(xx, 2 * xx - 1, ls="--", lw=2.5, color=C_PERS, label="persistence ($2\\rho_1-1$)")
rho = stats.spearmanr(d["ac1"], d["nse_timesfm"])[0]
ax.text(0.04, 0.95, f"Spearman $\\rho$ = {rho:+.3f}\n$n$ = {len(d):,} basins",
        transform=ax.transAxes, va="top", fontsize=12.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.9))
ax.set_xlabel("Lag-1 flow autocorrelation $\\rho_1$  (hydrograph memory)")
ax.set_ylabel("TimesFM zero-shot NSE")
ax.set_title("(a) Zero-shot skill tracks hydrograph memory", loc="left", fontweight="bold")
ax.set_ylim(-0.55, 1.02)
ax.legend(loc="lower right", framealpha=0.9)

# ---- (b) SIGN TEST: % basins beating persistence / AR(2) ----------------
# Every-day TimesFM rates (stride1_check.py) are the primary benchmark; seventh-day rates are the
# common cross-model protocol. The AR(2) comparison is shown as prominently as persistence.
S1 = pd.read_csv(RES / "stride1_quartiles.csv").set_index("statistic")
JB = pd.read_csv(RES / "review4_joint_bootstrap.csv")   # calendar-synchronised day blocks (+10-deg cells)
ax = axes[0, 1]
labs = ["Q1\nflashy", "Q2", "Q3", "Q4\ndamped"]
x = np.arange(4)
QS = ["Q1", "Q2", "Q3", "Q4"]
C_AR = "#56B4E9"
bars = [  # (label, values, colour, hatch, interval source)
    ("TimesFM > pers., every day", [S1.loc["TFM>pers, stride 1", q] for q in QS], C_TFM, None, ("joint", "win_pers")),
    ("TimesFM > pers., 7th day", [S1.loc["TFM>pers, stride 7 (benchmark)", q] for q in QS], C_TFM, "//", ("bb", "pct_TFM>pers")),
    ("TimesFM > AR(2), every day", [S1.loc["TFM>AR2, stride 1", q] for q in QS], C_AR, None, ("joint", "win_ar2")),
    ("TimesFM > AR(2), 7th day", [S1.loc["TFM>AR2, stride 7 (benchmark)", q] for q in QS], C_AR, "//", ("bb", "pct_TFM>AR2")),
    ("Chronos > pers., 7th day", [100 * df.loc[df.mem_q == q, "win_chronos"].mean() for q in QS], C_CHR, "//", ("bb", "pct_CHR>pers")),
    ("PatchTST > pers., 7th day", [100 * df.loc[df.mem_q == q, "win_patchtst"].mean() for q in QS], C_PTS, "..", None),
]
w = 0.14
bbins = ["Q1 flashiest", "Q2", "Q3", "Q4 damped"]
for i, (nm, v, c, h, src) in enumerate(bars):
    xi = x + (i - 2.5) * w
    ax.bar(xi, v, w, color=c, label=nm, edgecolor="white", lw=0.5, hatch=h)
    tops = list(v)
    if src is not None and src[0] == "bb":
        # 95% spatial block-bootstrap intervals (10-degree cells); none computed for PatchTST
        bb = BB[(BB.scheme == "10-deg cells") & (BB.stat == src[1])].set_index("bin")
        err = np.array([[v[j] - bb.loc[q, "lo"], bb.loc[q, "hi"] - v[j]] for j, q in enumerate(bbins)]).T
        ax.errorbar(xi, v, yerr=err, fmt="none", ecolor="k", elinewidth=1.0, capsize=2, zorder=4)
        tops = [bb.loc[q, "hi"] for q in bbins]
    elif src is not None and src[0] == "joint":
        # 2.5-97.5 percentile RANGE over calendar-synchronised 30-day blocks + 10-degree cells
        # (attenuated towards 50 %, so a range rather than a CI; drawn as a bar, not centred on the point)
        jb = JB[(JB.block_len == 30) & (JB.scheme == "synchronised days + 10-deg cells") & (JB.stat == src[1])].set_index("unit")
        lo = [jb.loc[f"pooled {q}", "lo"] for q in QS]
        hi = [jb.loc[f"pooled {q}", "hi"] for q in QS]
        ax.vlines(xi, lo, hi, color="k", lw=1.0, zorder=4)
        for xx_, l_, h_ in zip(xi, lo, hi):
            ax.hlines([l_, h_], xx_ - 0.03, xx_ + 0.03, color="k", lw=1.0, zorder=4)
        tops = [max(a, b) for a, b in zip(v, hi)]
    if nm.startswith("PatchTST") or nm.startswith("TimesFM") and h is not None:
        continue   # unlabelled: PatchTST, and the seventh-day TimesFM duplicates (values in Table 2)
    for j in range(4):   # value label just above the bar or its interval; 16 pt on the 13-in canvas
        # is >= 7 pt at 0.9\textwidth; rotated, and every other bar, so the labels never touch
        ax.text(xi[j], tops[j] + 2.0, f"{v[j]:.0f}", ha="center", va="bottom", rotation=90,
                fontsize=16, fontweight="bold", zorder=5)
ax.axhline(50, color="k", ls="--", lw=1.8)
ax.set_xticks(x)
ax.set_xticklabels(labs)
ax.set_xlabel("Flow-memory quartile ($\\rho_1$)")
ax.set_ylabel("% of basins won")
ax.set_title("(b) Incremental skill over persistence and AR(2)", loc="left", fontweight="bold")
ax.set_ylim(0, 142)
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.legend(loc="upper center", ncol=2, framealpha=0.95, fontsize=9.5, handlelength=1.6, columnspacing=1.0, borderaxespad=0.3)

# ---- (c) persistence skill score, same memory bins and order as (b) -------
ax = axes[1, 0]
med = [df.loc[df.mem_q == q, "pss_timesfm"].median() for q in ["Q1", "Q2", "Q3", "Q4"]]
lo = [df.loc[df.mem_q == q, "pss_timesfm"].quantile(0.25) for q in ["Q1", "Q2", "Q3", "Q4"]]
hi = [df.loc[df.mem_q == q, "pss_timesfm"].quantile(0.75) for q in ["Q1", "Q2", "Q3", "Q4"]]
# TimesFM blue throughout; negative PSS is shown as an open (white, blue-edged) bar so that
# grey keeps its single meaning in this figure (static descriptor, panel d)
ax.bar(range(4), med, 0.62, color=[C_TFM if v > 0 else "white" for v in med],
       edgecolor=[("white" if v > 0 else C_TFM) for v in med], lw=1.8,
       yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
       error_kw=dict(lw=1.4, capsize=5, ecolor="0.35"))
ax.axhline(0, color="k", lw=1.5)
ax.set_xticks(range(4))
ax.set_xticklabels(labs)
ax.set_xlabel("Flow-memory quartile ($\\rho_1$)")
ax.set_ylabel("TimesFM PSS vs persistence, 7th day\n(median, IQR)")
ax.set_title("(c) Relative squared-error skill vs persistence", loc="left", fontweight="bold")
ax.text(0.97, 0.95, "PSS > 0: TimesFM removes error\nthat persistence could not",
        transform=ax.transAxes, va="top", ha="right", fontsize=11.5,
        bbox=dict(fc="white", ec="0.7", alpha=0.9))

# ---- (d) dynamics vs descriptors ----------------------------------------
ax = axes[1, 1]
DYN = [("ac1", "Lag-1 autocorr."), ("rbi", "Flashiness"), ("q_skew", "Flow skewness"),
       ("bfi", "Baseflow index"), ("q_cv", "Flow CV"), ("zero_q_frac", "Zero-flow frac.")]
STAT = [("area", "Catchment area"), ("elev_mean", "Mean elevation"),
        ("slope_mean", "Mean slope"), ("frac_snow", "Snow fraction"),
        ("aridity", "Aridity"), ("regulation", "Regulation")]
names, vals, cols, pvs = [], [], [], []
# pre-window rho_1 (first 512 days, no scored target inside) so the signature-vs-descriptor
# comparison includes a predictor that is not concurrent with the scored window
_p = PRO.dropna(subset=["ac1_pre", "nse_timesfm"])
_r, _pv = stats.spearmanr(_p.ac1_pre, _p.nse_timesfm)
names.append("Lag-1 autocorr. (pre-window)"); vals.append(abs(_r)); pvs.append(_pv); cols.append(C_TFM)
for k, lab in DYN + STAT:
    d = df[[k, "nse_timesfm"]].dropna()
    if len(d) < 100:
        continue
    names.append(lab)
    r, pv = stats.spearmanr(d[k], d["nse_timesfm"])
    vals.append(abs(r))
    pvs.append(pv)
    cols.append(C_TFM if (k, lab) in DYN else "#BBBBBB")
order = np.argsort(vals)
ax.barh([names[i] for i in order], [vals[i] for i in order],
        color=[cols[i] for i in order], edgecolor="white",
        hatch=[None if cols[i] == C_TFM else "xx" for i in order])
# mark the associations that are not significant (Benjamini-Hochberg at 5 %, 13 tests)
m = len(pvs)
bh = sorted(range(m), key=lambda i: pvs[i])
crit = {i: pvs[i] > 0.05 * (rank + 1) / m for rank, i in enumerate(bh)}
for i in order:
    if crit[i]:
        ax.text(vals[i] + 0.01, names[i], "n.s.", va="center", fontsize=16, color="0.3")
ax.set_xlabel("|Spearman $\\rho$| with TimesFM zero-shot NSE")
ax.set_title("(d) Flow signatures vs static descriptors", loc="left", fontweight="bold")
h = [plt.Rectangle((0, 0), 1, 1, color=C_TFM),
     plt.Rectangle((0, 0), 1, 1, facecolor="#BBBBBB", edgecolor="white", hatch="xx")]
ax.legend(h, ["Flow signature (dynamic)", "Catchment attribute (static)"],
          loc="lower right", framealpha=0.95)
ax.set_xlim(0, 0.92)

fig.tight_layout(pad=1.6)
for ext in ("png", "pdf"):
    fig.savefig(FIG / f"figure_hydrological_controls.{ext}", dpi=300, bbox_inches="tight")
print(f"[OK] wrote {FIG/'figure_hydrological_controls.png'}")

# ---- LaTeX table ---------------------------------------------------------
rows = []
for q, lab in zip(["Q1", "Q2", "Q3", "Q4"],
                  ["Q1 (flashiest)", "Q2", "Q3", "Q4 (most damped)"]):
    s = df[df.mem_q == q]
    rows.append((lab, len(s), s["ac1"].median(), s["nse_persistence"].median(),
                 s["nse_timesfm"].median(), s["pss_timesfm"].median(),
                 100 * s["win_timesfm"].mean(), 100 * s["win_chronos"].mean(),
                 100 * s["win_patchtst"].mean(),
                 S1.loc["TFM>pers, stride 1", q], S1.loc["TFM>AR2, stride 1", q]))
tex = [
    r"\begin{table}[t]", r"\centering",
    r"\caption{Hydrological control on zero-shot foundation-model skill. Basins "
    r"($n=6{,}569$) are binned by the lag-1 autocorrelation of their observed hydrograph. "
    r"PSS is the persistence skill score, $1-(1-\mathrm{NSE_{model}})/(1-\mathrm{NSE_{pers}})$; "
    r"because all models are scored on identical target points the observed variance cancels, "
    r"so PSS is free of the ceiling that compresses $\Delta$NSE in high-memory basins. The "
    r"final three columns are a sign test---the percentage of basins in which each model "
    r"beats lag-1 persistence---which is insensitive to both the ceiling and NSE's "
    r"unbounded negative tail. The last two columns give TimesFM's rates with every day of the window scored "
    r"instead of every seventh (SI Sect.~S10); the persistence column is the seventh-day benchmark.}",
    r"\label{tab:hydro_controls}",
    r"\footnotesize\setlength{\tabcolsep}{3.5pt}",
    r"\begin{tabular}{lrrrrrrrrrr}", r"\hline",
    r"Memory bin & $n$ & $\rho_1$ & NSE$_{\text{pers}}$ & NSE$_{\text{TFM}}$ & "
    r"PSS$_{\text{TFM}}$ & \multicolumn{3}{c}{\% beating persistence (7th day)} & \multicolumn{2}{c}{TimesFM, every day (\%)} \\",
    r"\cline{7-9}\cline{10-11}", r" & & & & & & TimesFM & Chronos & PatchTST & $>$pers. & $>$AR(2) \\", r"\hline",
]
for r in rows:
    tex.append(f"{r[0]} & {r[1]:,} & {r[2]:.2f} & {r[3]:.3f} & {r[4]:.3f} & "
               f"{r[5]:+.3f} & {r[6]:.1f} & {r[7]:.1f} & {r[8]:.1f} & {r[9]:.1f} & {r[10]:.1f} \\\\")
tex += [r"\hline", r"\end{tabular}", r"\end{table}"]
(RES / "table_hydro_controls.tex").write_text("\n".join(tex), encoding="utf-8")
print(f"[OK] wrote {RES/'table_hydro_controls.tex'}")
