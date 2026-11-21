"""Day-sampling uncertainty for the TimesFM-vs-persistence / AR(2) comparisons.

The benchmark bootstraps resample BASINS. Within an archive whose gauges share calendar days
(LamaH-CE, CAMELS-IND), which days are scored also matters: the seven stride-7 offsets give
different per-archive win rates. This script quantifies that with a moving-block bootstrap over
DAYS, on the stride-1 per-day forecasts stored by models/run_timesfm_stride1.py (TimesFM),
with persistence and the context-fitted AR(2) recomputed on the same days.

For every basin the scored days are cut into consecutive blocks of L days; a replicate redraws
blocks with replacement (multinomial counts), and the per-basin NSE of each forecaster is
recomputed exactly from block partial sums. Three summaries per replicate:
  * per-archive % basins TimesFM > persistence and TimesFM > AR(2) (stride-1 scoring)
  * pooled rho_1-quartile win rates (quartiles of the benchmark set) and Spearman(rho_1, NSE)
  * per-basin sign stability: share of replicates in which TimesFM beats persistence
Two schemes: days only (basins fixed) isolates the day draw; days+basins redraws basins as well.
Also: the stride-7 per-archive win rate at each of the seven offsets (from stride1_per_basin.csv)
and Benjamini-Hochberg-adjusted sign-test p-values across the six archives.

Outputs (experiments/results/): DAY_BLOCK_BOOTSTRAP.txt, day_block_bootstrap.csv,
day_block_sign_stability.csv, sign_tests_bh.csv
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
from run_foundation_models import load_basin_series  # noqa: E402
from stride1_check_lib import ar2_all  # noqa: E402

RES = HERE.parent / "results"
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
B = 1000
LENGTHS = [30, 90]
SEED = 20261121
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def ci(x, lo=2.5, hi=97.5):
    return np.nanpercentile(x, lo), np.nanpercentile(x, hi)


def block_sums(obs, fc, length):
    """Partial sums per consecutive block of `length` scored days: n, sum o, sum o^2, SSE per forecaster."""
    n = len(obs)
    edges = np.arange(0, n, length).tolist() + [n]
    out = np.zeros((len(edges) - 1, 3 + len(fc)))
    for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        o = obs[a:b]
        out[j, 0], out[j, 1], out[j, 2] = b - a, o.sum(), (o * o).sum()
        for k, f in enumerate(fc):
            out[j, 3 + k] = ((o - f[a:b]) ** 2).sum()
    return out


def nse_from_counts(counts, S):
    """counts (B, nb), S (nb, 3+m) -> NSE (B, m) computed exactly from resampled partial sums."""
    agg = counts @ S                       # (B, 3+m)
    n, so, so2 = agg[:, 0], agg[:, 1], agg[:, 2]
    sst = so2 - so * so / n
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - agg[:, 3:] / sst[:, None]


# ---------------------------------------------------------------- load per-day data
per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
per = per.dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"]).reset_index(drop=True)
per["q"] = pd.qcut(per.ac1, 4, labels=["Q1", "Q2", "Q3", "Q4"])
keep = {(r.dataset, r.basin_id) for r in per.itertuples()}
say(f"Benchmark set with stride-1 scores: {len(per)} basins")

rng = np.random.default_rng(SEED)
nse_rep = {Lb: {} for Lb in LENGTHS}     # (dataset, basin) -> (B, 3) replicate NSE [tfm, pers, ar2]
meta = []
for ds in DS:
    z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
    basins = load_basin_series(ds, last_years=5)
    n_ds = 0
    for bid, qs in basins.items():
        if (ds, bid) not in keep or f"{bid}__sim" not in z.files:
            continue
        q = qs.values.astype(np.float32).astype(np.float64)
        idx = z[f"{bid}__idx"]
        sim = z[f"{bid}__sim"].astype(np.float64)
        obs, pers = q[idx], q[idx - 1]
        ar2 = ar2_all(q, idx)
        for Lb in LENGTHS:
            S = block_sums(obs, [sim, pers, ar2], Lb)
            nb = S.shape[0]
            counts = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=B).astype(float)
            nse_rep[Lb][(ds, bid)] = nse_from_counts(counts, S)
        meta.append((ds, bid))
        n_ds += 1
    say(f"{ds}: {n_ds} basins")

order = pd.DataFrame(meta, columns=["dataset", "basin_id"]).merge(per, on=["dataset", "basin_id"], how="left")
assert order.ac1.notna().all()
rows, stab_rows = [], []
for Lb in LENGTHS:
    T = np.stack([nse_rep[Lb][(d, b)] for d, b in meta])        # (n_basins, B, 3)
    tfm, prs, ar2 = T[:, :, 0], T[:, :, 1], T[:, :, 2]
    win_p, win_a = tfm > prs, tfm > ar2                          # (n_basins, B)
    for scheme in ["days only", "days + basins"]:
        if scheme == "days + basins":
            bidx = rng.integers(0, len(meta), size=(B, len(meta)))   # basin redraw per replicate
        say(f"\n=== block length {Lb} d, scheme: {scheme} (B={B}); point = stride-1 full-series value ===")
        say(f"{'unit':16s} {'n':>5s} | {'TFM>pers %':>10s} {'95% CI':>14s} | {'TFM>AR2 %':>10s} {'95% CI':>14s}")
        groups = [(ds, (order.dataset == ds).values) for ds in DS] + \
                 [(f"pooled {qq}", (order.q == qq).values) for qq in ["Q1", "Q2", "Q3", "Q4"]] + [("pooled all", np.ones(len(order), bool))]
        for name, m in groups:
            if scheme == "days only":
                wp = 100 * win_p[m].mean(0)
                wa = 100 * win_a[m].mean(0)
            else:
                wp = np.array([100 * win_p[bidx[b][m[bidx[b]]], b].mean() for b in range(B)])
                wa = np.array([100 * win_a[bidx[b][m[bidx[b]]], b].mean() for b in range(B)])
            pt_p = 100 * (order.loc[m, "tfm_s1"] > order.loc[m, "pers_s1"]).mean()
            pt_a = 100 * (order.loc[m, "tfm_s1"] > order.loc[m, "ar2_s1"]).mean()
            lp, la = ci(wp), ci(wa)
            say(f"{name:16s} {int(m.sum()):5d} | {pt_p:10.1f} [{lp[0]:5.1f},{lp[1]:5.1f}] | {pt_a:10.1f} [{la[0]:5.1f},{la[1]:5.1f}]")
            rows.append(dict(block_len=Lb, scheme=scheme, unit=name, n=int(m.sum()), win_pers=pt_p, win_pers_lo=lp[0], win_pers_hi=lp[1],
                             win_ar2=pt_a, win_ar2_lo=la[0], win_ar2_hi=la[1],
                             p_win_pers_le_50=float((wp <= 50).mean()), p_win_pers_ge_50=float((wp >= 50).mean())))
        # Spearman(rho1, NSE_tfm) under day resampling
        rho = np.array([stats.spearmanr(order.ac1, tfm[:, b]).statistic for b in range(0, B, 5)])
        say(f"Spearman(rho1, NSE_TFM) stride-1 point {stats.spearmanr(order.ac1, order.tfm_s1).statistic:+.3f}; "
            f"day-resampled 95% CI [{ci(rho)[0]:+.3f}, {ci(rho)[1]:+.3f}]")
    # per-basin sign stability (days only)
    stab = win_p.mean(1)
    order[f"stab_pers_L{Lb}"] = stab
    say(f"\nPer-basin sign stability, block {Lb} d: share of replicates with TimesFM > persistence.")
    say(f"{'unit':16s} {'decided (<=10% or >=90%)':>26s} {'TFM-decided':>12s} {'pers-decided':>13s} {'undecided':>10s}")
    for name, m in groups:
        s = stab[m]
        dec_t, dec_p = (s >= 0.9).mean(), (s <= 0.1).mean()
        say(f"{name:16s} {100 * (dec_t + dec_p):26.1f} {100 * dec_t:12.1f} {100 * dec_p:13.1f} {100 * (1 - dec_t - dec_p):10.1f}")
        stab_rows.append(dict(block_len=Lb, unit=name, decided=100 * (dec_t + dec_p), tfm_decided=100 * dec_t, pers_decided=100 * dec_p))

pd.DataFrame(rows).to_csv(RES / "day_block_bootstrap.csv", index=False)
pd.DataFrame(stab_rows).to_csv(RES / "day_block_sign_stability.csv", index=False)
order[["dataset", "basin_id", "ac1", "q", "tfm_s1", "pers_s1", "ar2_s1"] + [f"stab_pers_L{Lb}" for Lb in LENGTHS]].to_csv(
    RES / "day_block_sign_stability_per_basin.csv", index=False)

# ---------------------------------------------------------------- stride-7 offsets per archive
say("\n=== Stride-7 per-archive % TimesFM > persistence at each of the seven offsets (0 = benchmark), and stride 1 ===")
say(f"{'archive':11s} " + " ".join(f"{'o' + str(k):>6s}" for k in range(7)) + f" {'range':>8s} {'s1':>6s}")
for ds in DS:
    g = per[per.dataset == ds]
    w = [100 * (g[f"tfm_o{k}"] > g[f"pers_o{k}"]).mean() for k in range(7)]
    say(f"{ds:11s} " + " ".join(f"{v:6.1f}" for v in w) + f" {min(w):4.0f}-{max(w):<3.0f} {100 * (g.tfm_s1 > g.pers_s1).mean():6.1f}")

# ---------------------------------------------------------------- BH-adjusted sign tests across archives
say("\n=== Per-archive sign tests (two-sided binomial), Benjamini-Hochberg across the six archives ===")
bh_rows = []
chron = {ds: pd.read_csv(RES / f"chronos_zero_shot_{ds}_l5s7.csv", dtype={"basin_id": str}).set_index("basin_id")["NSE"] for ds in DS}
persf = {ds: pd.read_csv(RES / f"persistence_zero_shot_{ds}_l5s7.csv", dtype={"basin_id": str}).set_index("basin_id")["NSE"] for ds in DS}
tests = {}
for ds in DS:
    g = per[per.dataset == ds]
    tests[("TimesFM>pers, stride 7", ds)] = (g.tfm_csv > g.pers_csv).values
    tests[("TimesFM>pers, stride 1", ds)] = (g.tfm_s1 > g.pers_s1).values
    tests[("TimesFM>AR2, stride 7", ds)] = (g.tfm_csv > g.ar2_csv).values
    tests[("TimesFM>AR2, stride 1", ds)] = (g.tfm_s1 > g.ar2_s1).values
    j = chron[ds].to_frame("c").join(persf[ds].to_frame("p"), how="inner").dropna()
    tests[("Chronos>pers, stride 7", ds)] = (j.c > j.p).values
for comp in ["TimesFM>pers, stride 7", "TimesFM>pers, stride 1", "TimesFM>AR2, stride 7", "TimesFM>AR2, stride 1", "Chronos>pers, stride 7"]:
    ps, ws, ns = [], [], []
    for ds in DS:
        w = tests[(comp, ds)]
        k, n = int(w.sum()), len(w)
        ps.append(stats.binomtest(k, n, 0.5).pvalue)
        ws.append(100 * k / n)
        ns.append(n)
    adj = multipletests(ps, method="fdr_bh")[1]
    say(f"\n{comp}")
    say(f"{'archive':11s} {'n':>5s} {'win %':>6s} {'p raw':>9s} {'p BH':>9s}  sig(BH<0.05)")
    for ds, n, w, p, a in zip(DS, ns, ws, ps, adj):
        say(f"{ds:11s} {n:5d} {w:6.1f} {p:9.2e} {a:9.2e}  {'*' if a < 0.05 else 'n.s.'}")
        bh_rows.append(dict(comparison=comp, dataset=ds, n=n, win=w, p_raw=p, p_bh=a))
pd.DataFrame(bh_rows).to_csv(RES / "sign_tests_bh.csv", index=False)
(RES / "DAY_BLOCK_BOOTSTRAP.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] wrote DAY_BLOCK_BOOTSTRAP.txt")
