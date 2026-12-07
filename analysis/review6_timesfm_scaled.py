#!/usr/bin/env python3
"""
Review-6: does TimesFM's first-patch normalisation fallback change the result?

TimesFM-1.0-200m normalises a context by the mean/std of its first 32 values and uses std = 1 when
that std is below 1e-6, so a forecast from a context opening with 32 constant values depends on the
discharge unit (REVIEW4_SCALE_CHECK.txt). run_timesfm_stride1_scaled.py re-forecast every day of
every basin with each context divided by its own whole-context std (a causal, unit-free external
normalisation) and the forecast multiplied back. Unaffected forecasts are unchanged to matmul
rounding; only the fallback contexts change. This script compares the two runs on identical targets.

Inputs : results/timesfm_s1_<DS>_perday.npz (original), timesfm_s1scaled_<DS>_perday.npz (scaled, with
         per-target flag: bit0 original first patch constant, bit1 scaled first patch constant),
         stride1_per_basin.csv (every-day NSE of TimesFM / persistence / AR(2) on the same targets,
         whole-window rho_1 `ac1`, pooled quartile `q`, Q1 = flashiest), the discharge series (loader).
Outputs: results/REVIEW6_TIMESFM_SCALED.txt, review6_timesfm_scaled_per_basin.csv, table_review6_timesfm_scaled.tex
Usage  : python experiments/analysis/review6_timesfm_scaled.py        (CPU, ~2 min)
Conventions: win = strict NSE_a > NSE_b on identical targets; n given. "Ephemeral" = zero-flow days > 5 % of
the window (targets t >= 512). Extreme forecast = |forecast - obs| > 10 std(obs) over the basin's targets.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "models"))
from run_foundation_models import load_basin_series  # noqa: E402

import argparse  # noqa: E402
_ap = argparse.ArgumentParser(); _ap.add_argument("--datasets", nargs="*", default=None, help="subset of archives (for a dry run)")
DS = _ap.parse_args().datasets or ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
QL = ["Q1", "Q2", "Q3", "Q4"]
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def win(a, b):
    m = a.notna() & b.notna()
    return 100 * (a[m] > b[m]).mean(), int(m.sum())


def fmt4(v, f="{:5.1f}"):
    return " ".join(f.format(x) for x in v)


# ------------------------------------------------------------------ per-basin assembly
per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
per = per[per.dataset.isin(DS)]
rows, dstat = [], {ds: dict(n_unfl=0, max_abs_unfl=0.0, max_rel_unfl=0.0, rel_unfl=[], rel_fl=[], dsd_fl=[], dsd_unfl=[]) for ds in DS}
for ds in DS:
    o = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
    s = np.load(RES / f"timesfm_s1scaled_{ds}_perday.npz")
    basins = load_basin_series(ds, last_years=5)
    ids = per.loc[per.dataset == ds, "basin_id"].tolist()
    st = dstat[ds]
    for bid in ids:
        if f"{bid}__sim" not in s.files or f"{bid}__sim" not in o.files:
            continue
        io, i_s = o[f"{bid}__idx"], s[f"{bid}__idx"]
        assert np.array_equal(io, i_s), (ds, bid)
        fo, fs = o[f"{bid}__sim"].astype(np.float64), s[f"{bid}__sim"].astype(np.float64)
        flag = s[f"{bid}__flag"]
        q = basins[bid].values.astype(np.float32).astype(np.float64)
        obs, pers = q[io], q[io - 1]
        sd = obs.std()
        d = np.abs(fs - fo)
        rel = d / np.maximum(np.abs(fo), 1e-6)
        fl = (flag & 1) > 0
        st["n_unfl"] += int((~fl).sum())
        if (~fl).any():
            st["max_abs_unfl"] = max(st["max_abs_unfl"], d[~fl].max())
            st["max_rel_unfl"] = max(st["max_rel_unfl"], rel[~fl].max())
            st["rel_unfl"].append(rel[~fl]); st["dsd_unfl"].append(d[~fl] / sd if sd > 0 else d[~fl] * np.nan)
        if fl.any():
            st["rel_fl"].append(rel[fl]); st["dsd_fl"].append(d[fl] / sd if sd > 0 else d[fl] * np.nan)
        rows.append(dict(
            dataset=ds, basin_id=bid, n=len(io), n_flag_orig=int(fl.sum()), n_flag_scaled=int(((flag >> 1) & 1).sum()),
            zero_frac=float((obs == 0).mean()), sd_obs=sd,
            nse_orig=nse(obs, fo), nse_scaled=nse(obs, fs), nse_pers=nse(obs, pers),
            max_abs_diff=d.max(), max_abs_diff_unfl=(d[~fl].max() if (~fl).any() else 0.0),
            n_extreme_orig=int((np.abs(fo - obs) > 10 * sd).sum()) if sd > 0 else 0,
            n_extreme_scaled=int((np.abs(fs - obs) > 10 * sd).sum()) if sd > 0 else 0,
        ))
    print(f"  assembled {ds}: {sum(r['dataset'] == ds for r in rows)} basins", flush=True)

df = pd.DataFrame(rows).merge(per[["dataset", "basin_id", "ac1", "q", "tfm_s1", "pers_s1", "ar2_s1"]], on=["dataset", "basin_id"], how="inner")
# the stride-1 NSE recomputed here must reproduce the stored every-day columns (same loader, same targets)
chk_t, chk_p = (df.nse_orig - df.tfm_s1).abs().max(), (df.nse_pers - df.pers_s1).abs().max()
df["dnse"] = df.nse_scaled - df.nse_orig
df["affected"] = df.n_flag_orig > 0
df["ephemeral"] = df.zero_frac > 0.05
df.to_csv(RES / "review6_timesfm_scaled_per_basin.csv", index=False)

say("REVIEW 6 -- TimesFM with a causal whole-context normalisation (scaled) vs the original run (native units)")
say("Every day, identical targets, n = %d basins (stride1_per_basin.csv join). Scaled = each 512-day context divided by its std" % len(df))
say("(|mean| if std = 0, else 1), forecast multiplied back; only contexts whose first 32 values are constant can change.")
say(f"Consistency: recomputed every-day NSE vs stride1_per_basin.csv, max |diff| TimesFM {chk_t:.1e}, persistence {chk_p:.1e}")
say("Matmul precision is TF32 in both runs (the package default; the original run is reproduced bit for bit), so unflagged")
say("forecasts differ by TF32 rounding only: the self-check basin (CAMELS-US 01013500, no flagged context) gave median 1e-6,")
say("max 2.6e-2 relative where the forecast is small against the first-patch mean, |dNSE| 7e-7; with TF32 off the two agree to 5e-5.")

# ------------------------------------------------------------------ (1) counts
say("\n=== (1) Flagged contexts (first 32 values constant, std < 1e-6 in float32) ===")
say(f"{'archive':11s} {'basins':>6s} {'targets':>8s} | {'flag orig':>9s} {'%':>6s} | {'flag scaled':>11s} {'%':>6s} | {'basins >=1 flag':>15s} {'%':>6s}")
for ds in DS + ["All"]:
    g = df if ds == "All" else df[df.dataset == ds]
    say(f"{ds:11s} {len(g):6d} {g.n.sum():8d} | {g.n_flag_orig.sum():9d} {100 * g.n_flag_orig.sum() / g.n.sum():6.2f} | "
        f"{g.n_flag_scaled.sum():11d} {100 * g.n_flag_scaled.sum() / g.n.sum():6.2f} | {g.affected.sum():15d} {100 * g.affected.mean():6.1f}")
say("A constant first patch stays constant after dividing by the context std (a zero patch is zero in any unit), so the fallback")
say("still fires on the scaled contexts; the difference is that the scaled context is unit-free, which is what the comparison tests.")

# ------------------------------------------------------------------ (2) per-day differences
say("\n=== (2) Per-day forecast differences, scaled - original ===")
say(f"{'archive':11s} {'unflagged n':>11s} {'max |d|':>9s} {'max rel':>9s} {'med rel':>9s} {'p99 rel':>9s} {'p99 |d|/sd':>10s} | "
    f"{'flagged n':>9s} {'med rel':>9s} {'p90 rel':>9s} {'max rel':>9s} {'med |d|/sd':>10s} {'p90 |d|/sd':>10s} {'max |d|/sd':>10s}")
for ds in DS:
    st = dstat[ds]
    ru = np.concatenate(st["rel_unfl"]); du = np.concatenate(st["dsd_unfl"])
    line = (f"{ds:11s} {st['n_unfl']:11d} {st['max_abs_unfl']:9.3g} {st['max_rel_unfl']:9.2e} {np.median(ru):9.2e} {np.quantile(ru, .99):9.2e} "
            f"{np.nanquantile(du, .99):10.2e} | ")
    if st["rel_fl"]:
        rf = np.concatenate(st["rel_fl"]); dfl = np.concatenate(st["dsd_fl"])
        line += (f"{len(rf):9d} {np.median(rf):9.2e} {np.quantile(rf, .9):9.2e} {rf.max():9.2e} "
                 f"{np.nanmedian(dfl):10.2e} {np.nanquantile(dfl, .9):10.2e} {np.nanmax(dfl):10.2e}")
    else:
        line += f"{0:9d}"
    say(line)
say("rel = |d| / max(|original forecast|, 1e-6) (huge where the original forecast is ~0); |d|/sd = difference over the basin's std(obs).")

# ------------------------------------------------------------------ (3) NSE changes
say("\n=== (3) Every-day NSE, original vs scaled ===")
hdr = f"{'group':22s} {'n':>5s} {'med orig':>9s} {'med scal':>9s} {'med dNSE':>9s} {'mean dNSE':>9s} {'|d|>0.01 %':>10s} {'|d|>0.05 %':>10s} {'max |d|':>9s} {'worst basin':>22s}"
say(hdr)
TEX = []


def nse_block(label, g):
    if len(g) == 0:
        return
    j = g.dnse.abs().idxmax()
    say(f"{label:22s} {len(g):5d} {g.nse_orig.median():9.3f} {g.nse_scaled.median():9.3f} {g.dnse.median():+9.4f} {g.dnse.mean():+9.4f} "
        f"{100 * (g.dnse.abs() > 0.01).mean():10.1f} {100 * (g.dnse.abs() > 0.05).mean():10.1f} {g.dnse.abs().max():9.3f} "
        f"{(g.loc[j, 'dataset'] + ' ' + g.loc[j, 'basin_id']):>22s}")
    TEX.append((label, len(g), g.nse_orig.median(), g.nse_scaled.median(), g.dnse.median(), 100 * (g.dnse.abs() > 0.01).mean(), g.dnse.abs().max()))


for ds in DS:
    nse_block(ds, df[df.dataset == ds])
for q in QL:
    nse_block(f"pooled {q}", df[df.q == q])
nse_block("pooled", df)
nse_block("affected basins", df[df.affected])
nse_block("unaffected basins", df[~df.affected])
j = df.dnse.abs().idxmax()
r = df.loc[j]
say(f"largest per-basin change: {r.dataset} {r.basin_id}: NSE {r.nse_orig:.3f} -> {r.nse_scaled:.3f} (dNSE {r.dnse:+.3f}); persistence {r.nse_pers:.3f}; "
    f"{r.n_flag_orig} of {r.n} contexts flagged; zero-flow share {100 * r.zero_frac:.1f} %; quartile {r.q}")
say("ten largest |dNSE|:")
for _, r in df.reindex(df.dnse.abs().sort_values(ascending=False).index).head(10).iterrows():
    say(f"  {r.dataset:11s} {r.basin_id:>10s} {r.q}  NSE {r.nse_orig:8.3f} -> {r.nse_scaled:8.3f}  pers {r.nse_pers:8.3f}  flagged {r.n_flag_orig:4d}/{r.n}  zero {100 * r.zero_frac:5.1f} %")

# ------------------------------------------------------------------ (4) win rates
say("\n=== (4) Win rates (%), every day, strict NSE comparison; pooled rho_1 quartiles (Q1 = flashiest) ===")
WIN = []


def win_rows(label, g):
    if len(g) == 0:
        return
    out = {}
    for key, (a, b) in {"TFM>pers orig": ("nse_orig", "nse_pers"), "TFM>pers scaled": ("nse_scaled", "nse_pers"),
                        "TFM>AR2 orig": ("nse_orig", "ar2_s1"), "TFM>AR2 scaled": ("nse_scaled", "ar2_s1")}.items():
        out[key] = [win(g.loc[g.q == q, a], g.loc[g.q == q, b]) for q in QL] + [win(g[a], g[b])]
    ns = [n for _, n in out["TFM>pers orig"]]
    say(f"{label} (n Q1-Q4, all: {', '.join(str(n) for n in ns)})")
    for key, v in out.items():
        say(f"  {key:16s} " + fmt4([w for w, _ in v]))
    WIN.append((label, ns, {k: [w for w, _ in v] for k, v in out.items()}))


win_rows("all basins", df)
win_rows("CAMELS-IND", df[df.dataset == "CAMELS-IND"])
win_rows("CAMELS-AUS", df[df.dataset == "CAMELS-AUS"])
win_rows("affected basins only", df[df.affected])
say("per archive, all basins: TFM>pers orig / scaled | TFM>AR2 orig / scaled (n)")
for ds in DS:
    g = df[df.dataset == ds]
    a, b, c, d = win(g.nse_orig, g.nse_pers)[0], win(g.nse_scaled, g.nse_pers)[0], win(g.nse_orig, g.ar2_s1)[0], win(g.nse_scaled, g.ar2_s1)[0]
    say(f"  {ds:11s} {a:5.1f} / {b:5.1f} | {c:5.1f} / {d:5.1f}  (n={len(g)})")
    TEX.append(("arch_win", ds, len(g), a, b, c, d))
orig_q = WIN[0][2]["TFM>pers orig"][:4]; scal_q = WIN[0][2]["TFM>pers scaled"][:4]
say(f"Partition check: pooled TFM>pers every day {fmt4(orig_q)} (original; published 92.3/61.6/27.9/10.1) -> {fmt4(scal_q)} (scaled); "
    f"max change {max(abs(a - b) for a, b in zip(orig_q, scal_q)):.1f} points; "
    f"monotone decreasing {'yes' if all(scal_q[i] > scal_q[i + 1] for i in range(3)) else 'NO'}; majority only in "
    + ", ".join(q for q, w in zip(QL, scal_q) if w > 50) + ".")

# ------------------------------------------------------------------ (5) ephemeral basins
say("\n=== (5) Ephemeral basins (zero-flow days > 5 % of the window targets) ===")
say(f"{'archive':11s} {'n ephem':>7s} {'% of arch':>9s} | {'med NSE orig':>12s} {'med NSE scal':>12s} {'med dNSE':>9s} | {'TFM>pers orig':>13s} {'scaled':>7s} | {'TFM>AR2 orig':>12s} {'scaled':>7s} | {'med NSE pers':>12s}")
for ds in DS + ["All"]:
    g = df if ds == "All" else df[df.dataset == ds]
    e = g[g.ephemeral]
    if len(e) == 0:
        say(f"{ds:11s} {0:7d} {0:9.1f}"); continue
    say(f"{ds:11s} {len(e):7d} {100 * len(e) / len(g):9.1f} | {e.nse_orig.median():12.3f} {e.nse_scaled.median():12.3f} {e.dnse.median():+9.4f} | "
        f"{win(e.nse_orig, e.nse_pers)[0]:13.1f} {win(e.nse_scaled, e.nse_pers)[0]:7.1f} | {win(e.nse_orig, e.ar2_s1)[0]:12.1f} {win(e.nse_scaled, e.ar2_s1)[0]:7.1f} | {e.nse_pers.median():12.3f}")
    if ds == "All":
        TEX.append(("ephem", len(e), e.nse_orig.median(), e.nse_scaled.median(), e.dnse.median(), win(e.nse_orig, e.nse_pers)[0], win(e.nse_scaled, e.nse_pers)[0],
                    win(e.nse_orig, e.ar2_s1)[0], win(e.nse_scaled, e.ar2_s1)[0]))
e = df[df.ephemeral]
say(f"ephemeral by pooled quartile (n): " + ", ".join(f"{q} {int((e.q == q).sum())}" for q in QL)
    + f"; non-ephemeral TFM>pers orig {win(df[~df.ephemeral].nse_orig, df[~df.ephemeral].nse_pers)[0]:.1f} -> scaled {win(df[~df.ephemeral].nse_scaled, df[~df.ephemeral].nse_pers)[0]:.1f}")

# ------------------------------------------------------------------ (6) extreme failures
say("\n=== (6) Extreme failures ===")
say(f"{'archive':11s} {'NSE<-1 orig':>11s} {'NSE<-1 scal':>11s} | {'NSE<0 orig':>10s} {'NSE<0 scal':>10s} | {'fc |err|>10sd orig':>18s} {'scaled':>8s} | {'basins w/ such fc orig':>22s} {'scaled':>8s}")
for ds in DS + ["All"]:
    g = df if ds == "All" else df[df.dataset == ds]
    say(f"{ds:11s} {(g.nse_orig < -1).sum():11d} {(g.nse_scaled < -1).sum():11d} | {(g.nse_orig < 0).sum():10d} {(g.nse_scaled < 0).sum():10d} | "
        f"{g.n_extreme_orig.sum():18d} {g.n_extreme_scaled.sum():8d} | {(g.n_extreme_orig > 0).sum():22d} {(g.n_extreme_scaled > 0).sum():8d}")
    if ds == "All":
        TEX.append(("extreme", (g.nse_orig < -1).sum(), (g.nse_scaled < -1).sum(), g.n_extreme_orig.sum(), g.n_extreme_scaled.sum()))
say(f"persistence for reference: NSE<-1 in {(df.nse_pers < -1).sum()} basins, NSE<0 in {(df.nse_pers < 0).sum()}")

# ------------------------------------------------------------------ (7) Spearman
say("\n=== (7) Spearman(rho_1, every-day NSE_TimesFM) ===")
ro, rs = stats.spearmanr(df.ac1, df.nse_orig), stats.spearmanr(df.ac1, df.nse_scaled)
say(f"all basins: original {ro.statistic:+.4f}, scaled {rs.statistic:+.4f} (n={len(df)}); persistence {stats.spearmanr(df.ac1, df.nse_pers).statistic:+.4f}")
for ds in DS:
    g = df[df.dataset == ds]
    say(f"  {ds:11s} original {stats.spearmanr(g.ac1, g.nse_orig).statistic:+.3f}  scaled {stats.spearmanr(g.ac1, g.nse_scaled).statistic:+.3f}  (n={len(g)})")
a = df[df.affected]
say(f"affected basins only: original {stats.spearmanr(a.ac1, a.nse_orig).statistic:+.3f}, scaled {stats.spearmanr(a.ac1, a.nse_scaled).statistic:+.3f} (n={len(a)})")
say(f"Spearman(NSE original, NSE scaled) across basins {stats.spearmanr(df.nse_orig, df.nse_scaled).statistic:+.5f}; "
    f"basins whose TimesFM-vs-persistence sign flips: {int(((df.nse_orig > df.nse_pers) != (df.nse_scaled > df.nse_pers)).sum())} of {len(df)} "
    f"({int((((df.nse_orig > df.nse_pers) != (df.nse_scaled > df.nse_pers)) & df.affected).sum())} affected)")

(RES / "REVIEW6_TIMESFM_SCALED.txt").write_text("\n".join(L) + "\n", encoding="utf-8")

# ------------------------------------------------------------------ LaTeX table
T = [r"\footnotesize\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrr}", r"\toprule"]
T.append(r"Group & $n$ & \multicolumn{2}{c}{Median NSE} & Median & $|\Delta|>0.01$ & \multicolumn{2}{c}{TimesFM $>$ persistence (\%)} \\")
T.append(r" & & native & scaled & $\Delta$NSE & (\% basins) & native & scaled \\")
T.append(r"\midrule")
wq = WIN[0][2]
for i, q in enumerate(QL):
    t = [x for x in TEX if x[0] == f"pooled {q}"][0]
    T.append(f"Pooled {q} & {t[1]:,} & {t[2]:.3f} & {t[3]:.3f} & {t[4]:+.4f} & {t[5]:.1f} & {wq['TFM>pers orig'][i]:.1f} & {wq['TFM>pers scaled'][i]:.1f} \\\\")
t = [x for x in TEX if x[0] == "pooled"][0]
T.append(f"Pooled & {t[1]:,} & {t[2]:.3f} & {t[3]:.3f} & {t[4]:+.4f} & {t[5]:.1f} & {wq['TFM>pers orig'][4]:.1f} & {wq['TFM>pers scaled'][4]:.1f} \\\\")
T.append(r"\addlinespace")
for ds in DS:
    t = [x for x in TEX if x[0] == ds][0]; w = [x for x in TEX if x[0] == "arch_win" and x[1] == ds][0]
    T.append(f"{ds} & {t[1]:,} & {t[2]:.3f} & {t[3]:.3f} & {t[4]:+.4f} & {t[5]:.1f} & {w[3]:.1f} & {w[4]:.1f} \\\\")
T.append(r"\addlinespace")
t = [x for x in TEX if x[0] == "affected basins"][0]; wa = [x for x in WIN if x[0] == "affected basins only"][0][2]
T.append(f"Affected basins ($\\geq$1 flagged context) & {t[1]:,} & {t[2]:.3f} & {t[3]:.3f} & {t[4]:+.4f} & {t[5]:.1f} & {wa['TFM>pers orig'][4]:.1f} & {wa['TFM>pers scaled'][4]:.1f} \\\\")
t = [x for x in TEX if x[0] == "ephem"][0]
T.append(f"Ephemeral ($>$5\\% zero-flow days) & {t[1]:,} & {t[2]:.3f} & {t[3]:.3f} & {t[4]:+.4f} & -- & {t[5]:.1f} & {t[6]:.1f} \\\\")
T.append(r"\bottomrule")
T.append(r"\end{tabular}")
ex = [x for x in TEX if x[0] == "extreme"][0]
nfl = df.n_flag_orig.sum(); ntot = df.n.sum()
T.append(r"\caption{TimesFM every-day NSE with the archive's native discharge unit (as in all other tables) and with a causal whole-context "
         r"normalisation (each 512-day context divided by its own standard deviation, the forecast multiplied back), identical targets, "
         f"$n={len(df):,}$ basins. Only contexts whose first 32 values are constant can change ({nfl:,} of {ntot:,} every-day contexts, "
         f"{100 * nfl / ntot:.2f}\\%; {int(df.affected.sum()):,} basins). Spearman$(\\rho_1,\\mathrm{{NSE}})$ {ro.statistic:+.3f} native, "
         f"{rs.statistic:+.3f} scaled; basins with NSE$<-1$: {ex[1]} native, {ex[2]} scaled. TimesFM $>$ AR(2) pooled Q1--Q4: "
         f"{'/'.join(f'{v:.1f}' for v in wq['TFM>AR2 orig'][:4])} native, {'/'.join(f'{v:.1f}' for v in wq['TFM>AR2 scaled'][:4])} scaled.}}")
T.append(r"\label{tab:tfm_scaled}")
(RES / "table_review6_timesfm_scaled.tex").write_text("\n".join(T) + "\n", encoding="utf-8")
print("[OK] wrote REVIEW6_TIMESFM_SCALED.txt, review6_timesfm_scaled_per_basin.csv, table_review6_timesfm_scaled.tex")
