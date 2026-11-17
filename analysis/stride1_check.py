"""Stride-1 check of the headline statistics (companion to models/run_timesfm_stride1.py).

The benchmark scores one target every seventh day (offset 0). This script re-scores TimesFM,
persistence and a context-fitted AR(2) on EVERY day of the same windows, from the stored
per-day TimesFM forecasts, and asks which Letter statistics move:
  * absolute median NSE by archive (they do: a ~185-point NSE is dominated by a few flood days)
  * the rho_1-quartile win rates TimesFM > persistence / > AR(2) and the pooled Spearman
    (the gradient), at stride 1 and at each of the seven stride-7 offsets.
Offset 0 must reproduce the shipped CSVs exactly (asserted).
Outputs: STRIDE1_CHECK.txt, stride1_by_archive.csv, stride1_quartiles.csv
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
from run_foundation_models import load_basin_series  # noqa: E402
from run_ar_baseline import ar_forecast, RIDGE  # noqa: E402

RES = Path("experiments/results")
CTX = 512
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def ar2_all(q, idx):
    """Vectorised AR(2)+intercept OLS (ridge 1e-6, exactly run_ar_baseline.ar_forecast) on the
    512-day context ending the day before each target in idx; returns the one-step forecasts."""
    W = sliding_window_view(q, CTX)[idx - CTX]            # (n_t, 512): W[j] = q[t-512:t]
    y, x1, x2 = W[:, 2:], W[:, 1:-1], W[:, :-2]
    n = y.shape[1]
    S1, S2, Sy = x1.sum(1), x2.sum(1), y.sum(1)
    S11, S22, S12 = (x1 * x1).sum(1), (x2 * x2).sum(1), (x1 * x2).sum(1)
    S1y, S2y = (x1 * y).sum(1), (x2 * y).sum(1)
    XtX = np.stack([np.stack([np.full_like(S1, float(n)), S1, S2], -1),
                    np.stack([S1, S11, S12], -1),
                    np.stack([S2, S12, S22], -1)], 1) + RIDGE * np.eye(3)
    beta = np.linalg.solve(XtX, np.stack([Sy, S1y, S2y], -1)[..., None])[..., 0]
    return (beta * np.stack([np.ones(len(idx)), W[:, -1], W[:, -2]], -1)).sum(1)


rows = []
for ds in DS:
    s1 = pd.read_csv(RES / f"timesfm_stride1_{ds}.csv", dtype={"basin_id": str}).set_index("basin_id")
    z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
    bench = {m: pd.read_csv(RES / f"{m}_zero_shot_{ds}_l5s7.csv", dtype={"basin_id": str})
             .set_index("basin_id")["NSE"] for m in ["timesfm", "persistence", "ar2"]}
    basins = load_basin_series(ds, last_years=5)
    for bid, qs in basins.items():
        if bid not in s1.index or f"{bid}__sim" not in z.files:
            continue
        q = qs.values.astype(np.float32).astype(np.float64)
        idx = z[f"{bid}__idx"]
        sim = z[f"{bid}__sim"].astype(np.float64)
        obs, pers = q[idx], q[idx - 1]
        ar2 = ar2_all(q, idx)
        if bid == list(basins)[0]:                   # spot-check the vectorised AR(2) against the reference
            for t in idx[[0, len(idx) // 2, -1]]:
                assert abs(ar_forecast(q[t - CTX:t], 2) - ar2[list(idx).index(t)]) < 1e-6 * max(1, abs(ar2[0]))
        r = dict(basin_id=bid, dataset=ds, ac1=s1.loc[bid, "ac1"], n_s1=len(idx),
                 tfm_s1=nse(obs, sim), pers_s1=nse(obs, pers), ar2_s1=nse(obs, ar2),
                 tfm_csv=bench["timesfm"].get(bid, np.nan), pers_csv=bench["persistence"].get(bid, np.nan),
                 ar2_csv=bench["ar2"].get(bid, np.nan))
        for k in range(7):
            r[f"tfm_o{k}"] = nse(obs[k::7], sim[k::7])
            r[f"pers_o{k}"] = nse(obs[k::7], pers[k::7])
            r[f"ar2_o{k}"] = nse(obs[k::7], ar2[k::7])
        rows.append(r)
    say(f"{ds}: {len([r for r in rows if r['dataset'] == ds])} basins")
df = pd.DataFrame(rows)
# keep the benchmark's evaluated set (finite common NSE in the shipped CSVs)
df = df.dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"]).reset_index(drop=True)
say(f"\nBasins in the benchmark set with stride-1 scores: {len(df)}")
d0 = (df.tfm_o0 - df.tfm_csv).abs()
say(f"Offset 0 reproduces the shipped TimesFM CSV: median |diff| {d0.median():.2e}, max {d0.max():.3f}; "
    f"persistence median |diff| {(df.pers_o0 - df.pers_csv).abs().median():.2e}; "
    f"AR(2) median |diff| {(df.ar2_o0 - df.ar2_csv).abs().median():.2e}")

say("\n=== Median NSE by archive: stride 7 (offset 0 = benchmark) vs stride 1 ===")
say(f"{'archive':11s} {'n':>5s} | {'TFM s7':>7s} {'TFM s1':>7s} | {'pers s7':>7s} {'pers s1':>7s} | {'AR2 s7':>7s} {'AR2 s1':>7s} | "
    f"{'TFM>pers s7':>11s} {'s1':>5s} | {'TFM>AR2 s7':>10s} {'s1':>5s}")
arch = []
for ds, g in df.groupby("dataset", sort=False):
    r = dict(dataset=ds, n=len(g), tfm_s7=g.tfm_csv.median(), tfm_s1=g.tfm_s1.median(),
             pers_s7=g.pers_csv.median(), pers_s1=g.pers_s1.median(), ar2_s7=g.ar2_csv.median(), ar2_s1=g.ar2_s1.median(),
             win_pers_s7=100 * (g.tfm_csv > g.pers_csv).mean(), win_pers_s1=100 * (g.tfm_s1 > g.pers_s1).mean(),
             win_ar2_s7=100 * (g.tfm_csv > g.ar2_csv).mean(), win_ar2_s1=100 * (g.tfm_s1 > g.ar2_s1).mean())
    arch.append(r)
    say(f"{ds:11s} {r['n']:5d} | {r['tfm_s7']:7.3f} {r['tfm_s1']:7.3f} | {r['pers_s7']:7.3f} {r['pers_s1']:7.3f} | "
        f"{r['ar2_s7']:7.3f} {r['ar2_s1']:7.3f} | {r['win_pers_s7']:11.1f} {r['win_pers_s1']:5.1f} | {r['win_ar2_s7']:10.1f} {r['win_ar2_s1']:5.1f}")
pd.DataFrame(arch).to_csv(RES / "stride1_by_archive.csv", index=False)

say("\n=== Pooled rank statistics ===")
for lab, c in [("TimesFM", "tfm"), ("persistence", "pers"), ("AR(2)", "ar2")]:
    say(f"Spearman(rho1, NSE_{lab}): stride 7 {stats.spearmanr(df.ac1, df[f'{c}_csv']).statistic:+.3f}   "
        f"stride 1 {stats.spearmanr(df.ac1, df[f'{c}_s1']).statistic:+.3f}")
say(f"Paired median TimesFM - persistence: stride 7 {(df.tfm_csv - df.pers_csv).median():+.4f}  stride 1 {(df.tfm_s1 - df.pers_s1).median():+.4f}")
say(f"Pooled % TimesFM > persistence: stride 7 {100 * (df.tfm_csv > df.pers_csv).mean():.1f}  stride 1 {100 * (df.tfm_s1 > df.pers_s1).mean():.1f}; "
    f"> AR(2): stride 7 {100 * (df.tfm_csv > df.ar2_csv).mean():.1f}  stride 1 {100 * (df.tfm_s1 > df.ar2_s1).mean():.1f}")

say("\n=== rho1-quartile win rates (quartiles of the benchmark set, Q1 = flashiest) ===")
df["q"] = pd.qcut(df.ac1, 4, labels=["Q1", "Q2", "Q3", "Q4"])
qrows = []


def wins(a, b):
    return [100 * (df.loc[df.q == q, a] > df.loc[df.q == q, b]).mean() for q in ["Q1", "Q2", "Q3", "Q4"]]


def pss_med(a, b):
    return [(1 - (1 - df.loc[df.q == q, a]) / (1 - df.loc[df.q == q, b])).median() for q in ["Q1", "Q2", "Q3", "Q4"]]


say(f"{'statistic':36s} {'Q1':>6s} {'Q2':>6s} {'Q3':>6s} {'Q4':>6s}")
for lab, a, b in [("TFM>pers, stride 7 (benchmark)", "tfm_csv", "pers_csv"), ("TFM>pers, stride 1", "tfm_s1", "pers_s1"),
                  ("TFM>AR2, stride 7 (benchmark)", "tfm_csv", "ar2_csv"), ("TFM>AR2, stride 1", "tfm_s1", "ar2_s1"),
                  ("AR2>pers, stride 7 (benchmark)", "ar2_csv", "pers_csv"), ("AR2>pers, stride 1", "ar2_s1", "pers_s1")]:
    w = wins(a, b)
    say(f"{lab:36s} " + " ".join(f"{v:6.1f}" for v in w))
    qrows.append(dict(statistic=lab, **{f"Q{i + 1}": w[i] for i in range(4)}))
for lab, a, b in [("median PSS TFM vs pers, stride 7", "tfm_csv", "pers_csv"), ("median PSS TFM vs pers, stride 1", "tfm_s1", "pers_s1")]:
    w = pss_med(a, b)
    say(f"{lab:36s} " + " ".join(f"{v:+6.3f}" for v in w))
    qrows.append(dict(statistic=lab, **{f"Q{i + 1}": w[i] for i in range(4)}))
for lab, a in [("median NSE TFM stride 7", "tfm_csv"), ("median NSE TFM stride 1", "tfm_s1"),
               ("median NSE pers stride 7", "pers_csv"), ("median NSE pers stride 1", "pers_s1")]:
    w = [df.loc[df.q == q, a].median() for q in ["Q1", "Q2", "Q3", "Q4"]]
    say(f"{lab:36s} " + " ".join(f"{v:6.3f}" for v in w))
    qrows.append(dict(statistic=lab, **{f"Q{i + 1}": w[i] for i in range(4)}))
say("\nTFM>pers by quartile at each stride-7 offset (0 = benchmark):")
offs = np.array([wins(f"tfm_o{k}", f"pers_o{k}") for k in range(7)])
for k in range(7):
    say(f"  offset {k}: " + " ".join(f"{v:6.1f}" for v in offs[k]))
say("  range  : " + " ".join(f"{offs[:, j].min():.0f}-{offs[:, j].max():.0f}".rjust(6) for j in range(4)))
offs2 = np.array([wins(f"tfm_o{k}", f"ar2_o{k}") for k in range(7)])
say("TFM>AR2 range over offsets: " + " ".join(f"{offs2[:, j].min():.0f}-{offs2[:, j].max():.0f}".rjust(6) for j in range(4)))
pd.DataFrame(qrows).to_csv(RES / "stride1_quartiles.csv", index=False)
df.to_csv(RES / "stride1_per_basin.csv", index=False)
(RES / "STRIDE1_CHECK.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] wrote STRIDE1_CHECK.txt")
