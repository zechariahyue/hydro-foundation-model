"""Dependence-aware uncertainty for the Letter's headline rank statistics.

Basins are not independent (nested catchments, shared storms, shared archives), so the
basin-level bootstrap / sign-test p-values understate uncertainty. This script re-estimates
the confidence intervals of
  * Spearman(rho_1, NSE_TimesFM) and Spearman(rho_1, NSE_Chronos)   (pooled, n ~ 6,569)
  * % basins where TimesFM > persistence / TimesFM > AR(2) / Chronos > persistence,
    by rho_1 quartile (quartile edges fixed on the full sample)
with a SPATIAL BLOCK BOOTSTRAP: gauges are grouped into lat/lon grid cells (2, 5 and 10 deg)
and whole cells are resampled with replacement, so basins that share a cell -- and therefore
weather, river network and archive -- move together. The naive basin-level bootstrap is
reported alongside for comparison.

Coordinates come from the loaders in build_real_basin_map.py (run from the repo root).
Outputs: experiments/results/SPATIAL_BLOCK_BOOTSTRAP.txt, spatial_block_bootstrap.csv
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from build_real_basin_map import LOADERS, norm  # noqa: E402

RES = Path("experiments/results")
B = 2000
rng = np.random.default_rng(20261018)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


# ---------------------------------------------------------------- data
df = pd.read_csv(RES / "basin_attributes.csv", dtype={"bid": str})
df["key"] = df.bid.map(norm)
ar = pd.concat(pd.read_csv(f, dtype={"basin_id": str})[["basin_id", "dataset", "NSE"]]
               for f in RES.glob("ar2_zero_shot_*_l5s7.csv"))
ar["key"] = ar.basin_id.map(norm)
ar = ar.rename(columns={"NSE": "nse_ar2"})[["dataset", "key", "nse_ar2"]]
df = df.merge(ar, on=["dataset", "key"], how="left")
lat, lon = np.full(len(df), np.nan), np.full(len(df), np.nan)
for ds, loader in LOADERS.items():
    cm = loader()
    for i in np.where((df.dataset == ds).values)[0]:
        c = cm.get(df.key.iat[i])
        if c is not None and not (pd.isna(c[0]) or pd.isna(c[1])):
            lat[i], lon[i] = float(c[0]), float(c[1])
df["lat"], df["lon"] = lat, lon
df = df.dropna(subset=["ac1", "nse_timesfm", "nse_persistence"]).reset_index(drop=True)
say(f"basins with rho1 + TimesFM + persistence: {len(df)}; with coordinates: "
    f"{int(df.lat.notna().sum())}; with AR(2): {int(df.nse_ar2.notna().sum())}; "
    f"with Chronos: {int(df.nse_chronos.notna().sum())}")

df["q"] = pd.qcut(df.ac1, 4, labels=["Q1 flashiest", "Q2", "Q3", "Q4 damped"])
Q = list(df.q.cat.categories)
qi = df.q.cat.codes.values
ok_ar = df.nse_ar2.notna().values
ok_ch = df.nse_chronos.notna().values
w = {"TFM>pers": (df.nse_timesfm > df.nse_persistence).values.astype(float),
     "TFM>AR2": (df.nse_timesfm > df.nse_ar2).values.astype(float),
     "CHR>pers": (df.nse_chronos > df.nse_persistence).values.astype(float)}
den = {"TFM>pers": np.ones(len(df)), "TFM>AR2": ok_ar.astype(float), "CHR>pers": ok_ch.astype(float)}


def blocks_for(cell_deg):
    """Block id per basin: lat/lon cell of `cell_deg` degrees; basins without coordinates
    form singleton blocks (they cannot be placed, so they are treated as independent)."""
    if cell_deg is None:
        return np.arange(len(df))
    b = np.where(df.lat.notna(),
                 "c_" + np.floor(df.lat / cell_deg).astype(str) + "_" + np.floor(df.lon / cell_deg).astype(str),
                 "s_" + pd.Series(df.index).astype(str))
    return pd.factorize(b)[0]


def boot(block):
    nB = int(block.max()) + 1
    # per-block sufficient statistics: nB x 4 matrices of numerators / denominators
    M = np.zeros((nB, len(df)))
    M[block, np.arange(len(df))] = 1.0
    Qm = np.stack([(qi == j).astype(float) for j in range(4)], 1)           # n x 4
    num = {k: M @ (Qm * w[k][:, None]) for k in w}
    dn = {k: M @ (Qm * den[k][:, None]) for k in w}
    cnt = rng.multinomial(nB, np.full(nB, 1.0 / nB), size=B).astype(float)  # B x nB
    rates = {k: 100 * (cnt @ num[k]) / (cnt @ dn[k]) for k in w}
    members = [np.where(block == b)[0] for b in range(nB)]
    rho_t, rho_c = np.empty(B), np.empty(B)
    ac1, nt, nc = df.ac1.values, df.nse_timesfm.values, df.nse_chronos.values
    for i in range(B):
        idx = np.concatenate([np.repeat(members[b], int(k)) for b, k in enumerate(cnt[i]) if k > 0])
        rho_t[i] = stats.spearmanr(ac1[idx], nt[idx]).statistic
        okc = ~np.isnan(nc[idx])
        rho_c[i] = stats.spearmanr(ac1[idx][okc], nc[idx][okc]).statistic
    return nB, rates, rho_t, rho_c


def ci(a):
    return np.nanpercentile(a, [2.5, 97.5])


point = {k: [100 * w[k][qi == j].sum() / den[k][qi == j].sum() for j in range(4)] for k in w}
rho_pt_t = stats.spearmanr(df.ac1, df.nse_timesfm).statistic
rho_pt_c = stats.spearmanr(df.ac1[ok_ch], df.nse_chronos[ok_ch]).statistic
rows = []
say(f"\nSpatial block bootstrap (B={B}). Blocks = lat/lon grid cells; whole cells resampled.")
for label, cell in [("basin-level (iid)", None), ("2-deg cells", 2.0), ("5-deg cells", 5.0),
                    ("10-deg cells", 10.0)]:
    nB, rates, rt, rc = boot(blocks_for(cell))
    say(f"\n=== {label}: {nB} blocks ===")
    lo, hi = ci(rt)
    say(f"Spearman(rho1, NSE_TimesFM) = {rho_pt_t:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    rows.append(dict(scheme=label, n_blocks=nB, stat="spearman_rho1_tfm", bin="pooled", point=rho_pt_t, lo=lo, hi=hi))
    lo, hi = ci(rc)
    say(f"Spearman(rho1, NSE_Chronos) = {rho_pt_c:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    rows.append(dict(scheme=label, n_blocks=nB, stat="spearman_rho1_chronos", bin="pooled", point=rho_pt_c, lo=lo, hi=hi))
    for k in rates:
        s = []
        for j, q in enumerate(Q):
            lo, hi = ci(rates[k][:, j])
            s.append(f"{point[k][j]:5.1f} [{lo:4.1f},{hi:4.1f}]")
            rows.append(dict(scheme=label, n_blocks=nB, stat=f"pct_{k}", bin=q, point=point[k][j], lo=lo, hi=hi))
        say(f"  % basins {k:9s} by rho1 quartile: " + " | ".join(s))
    r = rates["TFM>pers"]
    say(f"  P(Q1 TFM>pers <= 50%) = {(r[:, 0] <= 50).mean():.4f}; P(Q4 TFM>pers >= 50%) = {(r[:, 3] >= 50).mean():.4f}; "
        f"P(Q1 TFM>AR2 <= 50%) = {(rates['TFM>AR2'][:, 0] <= 50).mean():.4f}; "
        f"P(Q1 <= Q4, TFM>pers) = {(r[:, 0] <= r[:, 3]).mean():.4f}")

say("\nLeave-one-archive-out Spearman(rho1, NSE_TimesFM):")
for ds in sorted(df.dataset.unique()):
    d = df[df.dataset != ds]
    say(f"  without {ds:11s}: {stats.spearmanr(d.ac1, d.nse_timesfm).statistic:+.3f} (n={len(d)})")

pd.DataFrame(rows).to_csv(RES / "spatial_block_bootstrap.csv", index=False)
(RES / "SPATIAL_BLOCK_BOOTSTRAP.txt").write_text("\n".join(lines), encoding="utf-8")
print("[OK] wrote", RES / "SPATIAL_BLOCK_BOOTSTRAP.txt")
