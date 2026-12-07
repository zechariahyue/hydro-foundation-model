"""Joint spatiotemporal block bootstrap with calendar-synchronised day blocks (review 4, point 3.6).

analysis/day_block_bootstrap.py redraws day blocks INDEPENDENTLY for every basin (one multinomial
per basin), so gauges that share storms are resampled as if their days were unrelated; the
seventh-day offsets (LamaH-CE 36-69 % TimesFM > persistence across the seven offsets) show that
shared dates matter. Here every scored day of every basin is mapped to a CALENDAR date, the union
of dates in an archive is cut into consecutive L-day blocks (L = 30 and 90 d) anchored on
1900-01-01, and ONE multinomial block-count vector per archive and replicate (uniform over the
blocks that at least one basin observes) is applied to every basin's block partial sums, so all
gauges of an archive see the same calendar blocks re-weighted together. A block drawn in a year a
basin does not observe simply does not touch it (this is how the CAMELS-BR windows, which end
1933-2025, are respected); a basin observing none of the drawn blocks is skipped in that
replicate. Per-basin NSE and SSE of TimesFM, persistence and the context-fitted AR(2) are
recomputed exactly from the partial sums (every-day scoring, lead 1).

Schemes
  (i)   synchronised days only (basins fixed);
  (ii)  synchronised days + lat/lon cells (10 degrees as asked, and 2 degrees because a 10-degree
        grid leaves LamaH-CE with three cells of 782 / 95 / 3 gauges) resampled with replacement
        WITHIN each archive (stratified spatial block bootstrap; coordinates and cell logic from
        build_real_basin_map.py / spatial_block_bootstrap.py; basins without coordinates are
        singleton cells); the day draw of (i) is reused so (ii) differs from (i) only by the cells;
  (iii) the existing independent-per-basin scheme, read from day_block_bootstrap.csv.
Statistics per replicate, per archive / pooled rho_1 quartile / pooled: % basins TimesFM >
persistence, % TimesFM > AR(2) (strict >, non-finite excluded), median paired dNSE
(TimesFM - persistence), the NORMALISED pooled PSS = 1 - sum_i (1 - NSE_TimesFM,i) / sum_i (1 - NSE_pers,i)
(unit-free: every basin's SSE weighted by 1/(n_i sigma_i^2); NSE floored at -1 as for the Table 5 regret, the
unfloored value is kept as pss_norm_raw; also vs AR(2), and an equal-archive-weighted variant in which each
archive's sum of (1 - NSE) is divided by its basin count first; review 6), the
native-unit pooled PSS = 1 - sum SSE_TimesFM / sum SSE_persistence (mixed ft3/s, m3/s, mm/d -- kept for
the record only), and the number of basins contributing. 2.5-97.5 percentile RANGES with the full-series point. These
are ranges, not confidence intervals, for the win rates: block resampling attenuates per-basin
NSE toward the sample mean, so win-rate ranges can exclude the point.

Calendar dates: the parquet index for every archive except CAMELS-BR; for CAMELS-BR (degenerate
index) the dates of the raw ANA streamflow rows -- the processed series is the raw file row for
row (verify_camels_br.py) -- checked against camels_br_dates_per_basin.csv.

Inputs : results/timesfm_s1_<DS>_perday.npz, stride1_per_basin.csv, day_block_bootstrap.csv,
         camels_br_dates_per_basin.csv, the processed parquets, the CAMELS-BR raw streamflow zip
         and the gauge coordinate tables read by build_real_basin_map.py.
Outputs: results/REVIEW4_JOINT_BOOTSTRAP.txt, review4_joint_bootstrap.csv, table_joint_bootstrap.tex
Usage  : python experiments/analysis/review4_joint_bootstrap.py      (CPU only, fixed seed)
"""
import os
import io
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
sys.path.insert(0, str(HERE))
from run_foundation_models import load_basin_series, DATA_DIR  # noqa: E402
from stride1_check_lib import ar2_all  # noqa: E402
from build_real_basin_map import LOADERS, norm  # noqa: E402

RES = HERE.parent / "results"
BR_RAW = Path(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS-BR/02_CAMELS_BR_streamflow_all_catchments.zip"))
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
B, LENGTHS, SEED, CELLS = 1000, [30, 90], 20261202, [10.0, 2.0]
N_KEEP = int(5 * 365.25)
ANCHOR = np.datetime64("1900-01-01", "D")
# pss_norm = 1 - sum_i (1 - NSE_model,i) / sum_i (1 - NSE_pers,i): unit-free pooled PSS (equal basin weights; each basin's
# SSE enters as SSE_i / (n_i sigma_i^2)). pss_norm_arch: the same with each archive's sum of (1 - NSE) divided by its basin
# count before archives are summed (equal archive weights). pss_pooled = native-unit sum of SSE (ft3/s, m3/s, mm/d mixed) -- record only.
# The headline pss_norm floors every basin's NSE at FLOOR = -1 (the floor already used for the regret in Table 5): without it the
# 27 basins with NSE < -1 for TimesFM or persistence (down to -10^3) dominate the sums (pss_norm_raw, kept for the record).
STATS = ["win_pers", "win_ar2", "dnse_med", "pss_norm", "pss_norm_ar2", "pss_norm_arch", "pss_norm_raw", "pss_pooled"]
SIGNED = ["dnse_med", "pss_norm", "pss_norm_ar2", "pss_norm_arch", "pss_norm_raw", "pss_pooled"]
FLOOR = -1.0
L = []
t0 = time.time()


def say(s=""):
    print(s, flush=True)
    L.append(s)


def to_days(dt64):
    return (np.asarray(dt64).astype("datetime64[D]") - ANCHOR).astype(int)


def block_sums(days, obs, fcs, Lb):
    """Calendar block id (days // Lb) and partial sums per observed block: n, sum o, sum o^2, SSE per forecaster."""
    ub, inv = np.unique(days // Lb, return_inverse=True)
    cols = [np.ones_like(obs), obs, obs * obs] + [(obs - f) ** 2 for f in fcs]
    return ub, np.stack([np.bincount(inv, weights=c, minlength=len(ub)) for c in cols], 1)


def nse_sse(agg):
    """agg (B, 6) resampled partial sums -> NSE (B, 3) [NaN where < 2 days or zero variance], SSE (B, 3)."""
    n, so, so2 = agg[:, 0], agg[:, 1], agg[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        sst = so2 - so * so / n
        nse = 1 - agg[:, 3:] / sst[:, None]
    nse[~((n >= 2) & (sst > 0))] = np.nan
    return nse, agg[:, 3:]


def rng_range(x):
    return np.nanpercentile(x, 2.5), np.nanpercentile(x, 97.5), np.nanmedian(x)


# ---------------------------------------------------------------- CAMELS-BR calendar dates
_br_zip = zipfile.ZipFile(BR_RAW) if BR_RAW.exists() else None
_br_names = {n.split("/")[-1].split("_")[0]: n for n in _br_zip.namelist() if n.endswith("_streamflow.txt")} if _br_zip else {}
_br_ref = pd.read_csv(RES / "camels_br_dates_per_basin.csv", dtype={"basin_id": str}).set_index("basin_id")


def br_window_days(bid, qs):
    """Days since ANCHOR of the benchmark series of a CAMELS-BR basin: raw ANA row dates of the last N_KEEP
    processed rows, non-finite rows dropped (exactly what load_basin_series keeps)."""
    raw = pd.read_csv(io.BytesIO(_br_zip.read(_br_names[bid])), sep=r"\s+")
    rd = pd.to_datetime(raw[["year", "month", "day"]]).to_numpy()
    pv = pd.to_numeric(pd.read_parquet(DATA_DIR / "CAMELS-BR" / f"{bid}.parquet")["QObs(mm/d)"], errors="coerce").to_numpy()
    assert len(pv) == len(rd), f"{bid}: processed rows {len(pv)} != raw rows {len(rd)}"
    w, wd = pv[-N_KEEP:], rd[-N_KEEP:]
    fin = np.isfinite(w)
    assert fin.sum() == len(qs) and np.allclose(w[fin], qs.values, rtol=1e-6, atol=1e-6), f"{bid}: window mismatch"
    d = wd[fin]
    ref = _br_ref.loc[bid]
    assert str(pd.Timestamp(d[-1]).date()) == ref.win_end and str(pd.Timestamp(d[0]).date()) == ref.win_start, f"{bid}: dates differ from camels_br_dates_per_basin.csv"
    return to_days(d)


# ---------------------------------------------------------------- per-basin block partial sums
per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
per = per.dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"]).reset_index(drop=True)
per["q"] = pd.qcut(per.ac1, 4, labels=["Q1", "Q2", "Q3", "Q4"])
keep = {(r.dataset, r.basin_id): i for i, r in enumerate(per.itertuples())}
say(f"Benchmark set with every-day scores: {len(per)} basins; B={B}; block lengths {LENGTHS} d; seed {SEED}")
say("Calendar dates: parquet index (all archives except CAMELS-BR); CAMELS-BR: raw ANA row dates, "
    f"{'zip found' if _br_zip else 'RAW ZIP MISSING'}")

blocks = {Lb: {} for Lb in LENGTHS}       # Lb -> (ds, bid) -> (block ids, S)
point = {}                                # (ds, bid) -> (nse[3], sse[3], n_days)
span = {}
meta = []
for ds in DS:
    z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
    basins = load_basin_series(ds, last_years=5)
    n_ds, d_lo, d_hi = 0, None, None
    for bid, qs in basins.items():
        if (ds, bid) not in keep or f"{bid}__sim" not in z.files:
            continue
        q = qs.values.astype(np.float32).astype(np.float64)
        idx = z[f"{bid}__idx"]
        sim = z[f"{bid}__sim"].astype(np.float64)
        obs, pers = q[idx], q[idx - 1]
        ar2 = ar2_all(q, idx)
        days_all = br_window_days(bid, qs) if ds == "CAMELS-BR" else to_days(qs.index.values)
        assert len(days_all) == len(q) and (np.diff(days_all) > 0).all(), f"{ds} {bid}: dates not strictly increasing"
        days = days_all[idx]
        for Lb in LENGTHS:
            blocks[Lb][(ds, bid)] = block_sums(days, obs, [sim, pers, ar2], Lb)
        full = blocks[LENGTHS[0]][(ds, bid)][1].sum(0, keepdims=True)
        nse_pt, sse_pt = nse_sse(full)
        point[(ds, bid)] = (nse_pt[0], sse_pt[0], len(idx))
        d_lo = days.min() if d_lo is None else min(d_lo, days.min())
        d_hi = days.max() if d_hi is None else max(d_hi, days.max())
        meta.append((ds, bid))
        n_ds += 1
    span[ds] = (ANCHOR + d_lo, ANCHOR + d_hi)
    say(f"{ds}: {n_ds} basins; scored calendar dates span {span[ds][0]} .. {span[ds][1]}  [{time.time() - t0:.0f} s]")

order = pd.DataFrame(meta, columns=["dataset", "basin_id"]).merge(per, on=["dataset", "basin_id"], how="left")
assert order.ac1.notna().all()
n = len(order)
P_NSE = np.stack([point[k][0] for k in meta])          # (n, 3) full-series NSE tfm, pers, ar2
P_SSE = np.stack([point[k][1] for k in meta])
chk = np.nanmax(np.abs(P_NSE[:, 0] - order.tfm_s1.values))
say(f"Full-series NSE recomputed from the partial sums vs stride1_per_basin.csv: max |diff| TimesFM {chk:.2e}, "
    f"persistence {np.nanmax(np.abs(P_NSE[:, 1] - order.pers_s1.values)):.2e}, AR(2) {np.nanmax(np.abs(P_NSE[:, 2] - order.ar2_s1.values)):.2e}")

# ---------------------------------------------------------------- spatial cells (10-degree) within archive
coords = {}
for ds in DS:
    cm = LOADERS[ds]()
    for i in np.where(order.dataset.values == ds)[0]:
        c = cm.get(norm(order.basin_id.iat[i]))
        coords[i] = None if c is None or pd.isna(c[0]) or pd.isna(c[1]) else (float(c[0]), float(c[1]))
cell_code = {}
for C in CELLS:
    cell = np.array([f"{order.dataset.iat[i]}_single_{i}" if coords[i] is None else
                     f"{order.dataset.iat[i]}_c{int(np.floor(coords[i][0] / C))}_{int(np.floor(coords[i][1] / C))}" for i in range(n)])
    cell_code[C] = pd.factorize(cell)[0]
    parts = []
    for ds in DS:
        m = order.dataset.values == ds
        sizes = np.sort(np.bincount(pd.factorize(cell_code[C][m])[0]))[::-1]
        miss = sum(coords[i] is None for i in np.where(m)[0])
        parts.append(f"{ds} {len(sizes)} cells (largest {', '.join(map(str, sizes[:4]))}" + (f"; {miss} without coordinates = singletons)" if miss else ")"))
    say(f"\n{C:g}-degree cells per archive (resampled within archive): " + "; ".join(parts))

groups = [(ds, (order.dataset == ds).values) for ds in DS] + \
         [(f"pooled {qq}", (order.q == qq).values) for qq in ["Q1", "Q2", "Q3", "Q4"]] + [("pooled all", np.ones(n, bool))]
ARCH = pd.factorize(order.dataset)[0]
_nneg = int((np.nanmin(P_NSE[:, :2], 1) < -1).sum())
say(f"\nNormalised pooled PSS = 1 - sum(1-NSE_model) / sum(1-NSE_pers) over basins with finite NSE for both (equal basin weights;"
    f" equivalent to weighting SSE_i by 1/(n_i sigma_i^2)), with every basin's NSE floored at {FLOOR:g} (the Table 5 regret floor):"
    f" {_nneg} basins have NSE < -1 for TimesFM or persistence (min {np.nanmin(P_NSE[:, :2]):.0f}) and dominate the unfloored sums,"
    f" which are kept as 'PSSn raw'. 'arch' = each archive's sum of (1-NSE) divided by its basin count before archives are summed."
    f" Native-unit PSS (mixed ft3/s, m3/s, mm/d) kept for the record only.")


def pss_norm_pair(wx, lx, ly, G=None):
    """1 - sum w (1-NSE_x) / sum w (1-NSE_y); with G (archive code per basin) each archive's sums are divided by its
    (weighted) basin count first, so archives enter with equal weight."""
    if G is None:
        return 1 - (wx * lx).sum(0) / (wx * ly).sum(0)
    num = den = 0.0
    for a in np.unique(G):
        s = G == a
        cnt = wx[s].sum(0)
        num = num + (wx[s] * lx[s]).sum(0) / cnt
        den = den + (wx[s] * ly[s]).sum(0) / cnt
    return 1 - num / den


def rep_stats(T, P, A, ST, SP, W, G):
    """Per-replicate statistics over the basins of one group. T, P, A: NSE (nm, B); ST, SP: SSE (nm, B); W: weights (nm, B);
    G: archive code per basin (nm,)."""
    vp, va = np.isfinite(T) & np.isfinite(P), np.isfinite(T) & np.isfinite(A)
    wp, wa = W * vp, W * va
    def loss(v, x):                     # 1 - NSE with NSE floored at FLOOR, zero where not finite
        return np.where(v, np.minimum(1 - x, 1 - FLOOR), 0.0)
    lt, lp, lta, la = loss(vp, T), loss(vp, P), loss(va, T), loss(va, A)
    ltr, lpr = np.where(vp, 1 - T, 0.0), np.where(vp, 1 - P, 0.0)        # unfloored
    with np.errstate(divide="ignore", invalid="ignore"):
        win_p = 100 * (wp * (T > P)).sum(0) / wp.sum(0)
        win_a = 100 * (wa * (T > A)).sum(0) / wa.sum(0)
        pss = 1 - (wp * ST).sum(0) / (wp * SP).sum(0)
        pss_n, pss_na, pss_arch = pss_norm_pair(wp, lt, lp), pss_norm_pair(wa, lta, la), pss_norm_pair(wp, lt, lp, G)
        pss_raw = pss_norm_pair(wp, ltr, lpr)
    d = np.where(vp, T - P, np.nan)
    if np.all(W == 1):
        dmed = np.nanmedian(d, 0)
    else:
        dmed = np.full(d.shape[1], np.nan)
        for b in range(d.shape[1]):
            sel = wp[:, b] > 0
            if sel.any():
                dmed[b] = np.median(np.repeat(d[sel, b], wp[sel, b].astype(int)))
    return dict(win_pers=win_p, win_ar2=win_a, dnse_med=dmed, pss_norm=pss_n, pss_norm_ar2=pss_na, pss_norm_arch=pss_arch,
                pss_norm_raw=pss_raw, pss_pooled=pss, n_contrib=(wp > 0).sum(0))


def point_stats(m):
    T, P, A = P_NSE[m, 0], P_NSE[m, 1], P_NSE[m, 2]
    vp, va = np.isfinite(T) & np.isfinite(P), np.isfinite(T) & np.isfinite(A)
    r = rep_stats(T[:, None], P[:, None], A[:, None], P_SSE[m, 0][:, None], P_SSE[m, 1][:, None], np.ones((m.sum(), 1)), ARCH[m])
    out = {k: float(v[0]) for k, v in r.items()}
    out["n"] = int(vp.sum())
    return out


rng = np.random.default_rng(SEED)
rows = []
SCHEMES = {"sync": "synchronised days", **{f"joint{C:g}": f"synchronised days + {C:g}-deg cells" for C in CELLS}}
for Lb in LENGTHS:
    NSE = np.full((n, B, 3), np.nan)
    SSE = np.zeros((n, B, 3))
    say(f"\n################ block length {Lb} d ################")
    for ds in DS:
        ii = np.where(order.dataset.values == ds)[0]
        allb = np.unique(np.concatenate([blocks[Lb][meta[i]][0] for i in ii]))
        nb = len(allb)
        counts = rng.multinomial(nb, np.full(nb, 1.0 / nb), size=B).astype(float)      # ONE draw per archive and replicate
        per_basin_nb = []
        for i in ii:
            ub, S = blocks[Lb][meta[i]]
            NSE[i], SSE[i] = nse_sse(counts[:, np.searchsorted(allb, ub)] @ S)
            per_basin_nb.append(len(ub))
        say(f"{ds}: {nb} synchronised blocks of {Lb} d over {ANCHOR + allb.min() * Lb} .. {ANCHOR + (allb.max() + 1) * Lb - 1}; "
            f"median basin observes {int(np.median(per_basin_nb))} of them")
    # spatial weights: cells resampled within archive (same day draw as the synchronised scheme)
    W_cell = {C: np.ones((n, B)) for C in CELLS}
    for C in CELLS:
        for ds in DS:
            ii = np.where(order.dataset.values == ds)[0]
            codes, uniq = pd.factorize(cell_code[C][ii])
            nC = len(uniq)
            cc = rng.multinomial(nC, np.full(nC, 1.0 / nC), size=B).astype(float)          # (B, nC)
            W_cell[C][ii] = cc[:, codes].T
    for sk, sname in SCHEMES.items():
        W = np.ones((n, B)) if sk == "sync" else W_cell[float(sk[5:])]
        say(f"\n=== block {Lb} d, scheme: {sname} (B={B}); point = every-day full-series value; [2.5, 97.5] percentile RANGE ===")
        say(f"{'unit':12s} {'n':>5s} {'nrep':>5s} | {'TFM>pers %':>10s} {'range':>13s} | {'TFM>AR2 %':>10s} {'range':>13s} | "
            f"{'med dNSE':>8s} {'range':>16s} | {'PSSn v pers':>11s} {'range':>16s} | {'PSSn v AR2':>10s} {'range':>16s} | "
            f"{'PSSn arch':>9s} {'range':>16s} | {'PSSn raw':>9s} {'range':>20s} | {'PSS native-unit (record only)':>29s} {'range':>16s}")
        for name, m in groups:
            r = rep_stats(NSE[m, :, 0], NSE[m, :, 1], NSE[m, :, 2], SSE[m, :, 0], SSE[m, :, 1], W[m], ARCH[m])
            pt = point_stats(m)
            nrep = int(np.median(r["n_contrib"]))
            out = {}
            for st in STATS:
                lo, hi, med = rng_range(r[st])
                out[st] = (lo, hi, med)
                rows.append(dict(block_len=Lb, scheme=sname, unit=name, n=pt["n"], n_contrib_median=nrep, stat=st,
                                 point=pt[st], lo=lo, hi=hi, rep_median=med, point_in_range=bool(lo <= pt[st] <= hi)))
            say(f"{name:12s} {pt['n']:5d} {nrep:5d} | {pt['win_pers']:10.1f} [{out['win_pers'][0]:5.1f},{out['win_pers'][1]:5.1f}] | "
                f"{pt['win_ar2']:10.1f} [{out['win_ar2'][0]:5.1f},{out['win_ar2'][1]:5.1f}] | "
                f"{pt['dnse_med']:+8.3f} [{out['dnse_med'][0]:+6.3f},{out['dnse_med'][1]:+6.3f}] | "
                f"{pt['pss_norm']:+11.3f} [{out['pss_norm'][0]:+6.3f},{out['pss_norm'][1]:+6.3f}] | "
                f"{pt['pss_norm_ar2']:+10.3f} [{out['pss_norm_ar2'][0]:+6.3f},{out['pss_norm_ar2'][1]:+6.3f}] | "
                f"{pt['pss_norm_arch']:+9.3f} [{out['pss_norm_arch'][0]:+6.3f},{out['pss_norm_arch'][1]:+6.3f}] | "
                f"{pt['pss_norm_raw']:+9.2f} [{out['pss_norm_raw'][0]:+8.2f},{out['pss_norm_raw'][1]:+8.2f}] | "
                f"{pt['pss_pooled']:+29.3f} [{out['pss_pooled'][0]:+6.3f},{out['pss_pooled'][1]:+6.3f}]")
    del NSE, SSE
res = pd.DataFrame(rows)

# ---------------------------------------------------------------- scheme (iii): independent per basin (existing file)
ind = pd.read_csv(RES / "day_block_bootstrap.csv")
for r in ind.itertuples():
    for st, col in [("win_pers", "win_pers"), ("win_ar2", "win_ar2")]:
        lo, hi = getattr(r, col + "_lo"), getattr(r, col + "_hi")
        rows.append(dict(block_len=r.block_len, scheme=f"independent per basin, {r.scheme}", unit=r.unit, n=r.n,
                         n_contrib_median=r.n, stat=st, point=getattr(r, col), lo=lo, hi=hi, rep_median=np.nan,
                         point_in_range=bool(lo <= getattr(r, col) <= hi)))
res = pd.DataFrame(rows)
res.to_csv(RES / "review4_joint_bootstrap.csv", index=False)

# ---------------------------------------------------------------- comparison: widths and 50 % crossings
say("\n=== Width of the TimesFM > persistence range (percentage points) by scheme, and whether the range straddles 50 % ===")
S_ORDER = ["independent per basin, days only", "independent per basin, days + basins", "synchronised days"] + [f"synchronised days + {C:g}-deg cells" for C in CELLS]
S_SHORT = ["indep days", "indep days+bas", "sync days"] + [f"sync+{C:g}deg" for C in CELLS]
for Lb in LENGTHS:
    say(f"\n-- block {Lb} d --")
    say(f"{'unit':12s} {'point':>6s} | " + " | ".join(f"{s:>22s}" for s in S_SHORT))
    for name, _ in groups:
        cells = []
        for s in S_ORDER:
            r = res[(res.block_len == Lb) & (res.scheme == s) & (res.unit == name) & (res.stat == "win_pers")]
            if len(r) == 0:
                cells.append(f"{'n/a':>22s}")
                continue
            r = r.iloc[0]
            flag = " *50*" if r.lo < 50 < r.hi else "     "
            cells.append(f"[{r.lo:5.1f},{r.hi:5.1f}] w{r.hi - r.lo:4.1f}{flag}")
        pt = res[(res.block_len == Lb) & (res.scheme == "synchronised days") & (res.unit == name) & (res.stat == "win_pers")].point.iloc[0]
        say(f"{name:12s} {pt:6.1f} | " + " | ".join(cells))
say("(*50* = the range straddles 50 %, i.e. the above/below-persistence ordering is not determined by that scheme)")

say("\n=== Same for TimesFM > AR(2) ===")
for Lb in LENGTHS:
    say(f"\n-- block {Lb} d --")
    say(f"{'unit':12s} {'point':>6s} | " + " | ".join(f"{s:>22s}" for s in S_SHORT))
    for name, _ in groups:
        cells = []
        for s in S_ORDER:
            r = res[(res.block_len == Lb) & (res.scheme == s) & (res.unit == name) & (res.stat == "win_ar2")]
            r = r.iloc[0]
            flag = " *50*" if r.lo < 50 < r.hi else "     "
            cells.append(f"[{r.lo:5.1f},{r.hi:5.1f}] w{r.hi - r.lo:4.1f}{flag}")
        pt = res[(res.block_len == Lb) & (res.scheme == "synchronised days") & (res.unit == name) & (res.stat == "win_ar2")].point.iloc[0]
        say(f"{name:12s} {pt:6.1f} | " + " | ".join(cells))

# ---------------------------------------------------------------- centring
say("\n=== Is the point inside its own range? (share of the 11 units; median of replicate-median minus point) ===")
say(f"{'block':>5s} {'scheme':34s} {'stat':13s} {'inside':>8s} {'med(rep-pt)':>12s} {'sign dNSE/PSS flips':>20s}")
for Lb in LENGTHS:
    for s in SCHEMES.values():
        for st in STATS:
            r = res[(res.block_len == Lb) & (res.scheme == s) & (res.stat == st)]
            flips = int(((r.lo < 0) & (r.hi > 0)).sum()) if st in SIGNED else int(((r.lo < 50) & (r.hi > 50)).sum())
            say(f"{Lb:5d} {s:34s} {st:13s} {int(r.point_in_range.sum()):4d}/{len(r):<3d} {np.median(r.rep_median - r.point):+12.4f} {flips:20d}")
say("(for win rates 'flips' = ranges straddling 50 %; for dNSE / PSS = ranges straddling 0)")

# ---------------------------------------------------------------- LaTeX table (block 30 d)
Lb = 30
def pick(scheme, unit, st):
    r = res[(res.block_len == Lb) & (res.scheme == scheme) & (res.unit == unit) & (res.stat == st)].iloc[0]
    return r
tex = [r"\footnotesize\setlength{\tabcolsep}{1.5pt}",
       r"\begin{tabular}{lrrcccrcrc}", r"\toprule",
       r"Unit & $n$ & \multicolumn{4}{c}{TimesFM $>$ persistence (\%)} & \multicolumn{2}{c}{Median $\Delta$NSE} & \multicolumn{2}{c}{Normalised pooled PSS} \\",
       r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
       r" & & point & sync. & $+10^\circ$ cells & $+2^\circ$ cells & point & sync. & point & sync. \\", r"\midrule"]
def lab(u):
    return {"pooled Q1": r"Q1 (flashiest)", "pooled Q4": r"Q4 (most damped)", "pooled all": "All"}.get(u, u.replace("pooled ", ""))
def rg(r, f=".1f"):      # range "lo--hi" (win rates) or "lo, hi" (signed)
    return f"{r.lo:{f}}--{r.hi:{f}}" if f == ".1f" else f"${r.lo:{f}}$, ${r.hi:{f}}$"
for name, _ in groups:
    if name == "pooled Q1":
        tex.append(r"\midrule")
    a = pick("synchronised days", name, "win_pers"); c = pick("synchronised days + 10-deg cells", name, "win_pers"); c2 = pick("synchronised days + 2-deg cells", name, "win_pers")
    d = pick("synchronised days", name, "dnse_med"); e = pick("synchronised days", name, "pss_norm")
    tex.append(f"{lab(name)} & {a.n:,} & {a.point:.1f} & {rg(a)} & {rg(c)} & {rg(c2)} & "
               f"${d.point:+.3f}$ & {rg(d, '+.3f')} & ${e.point:+.3f}$ & {rg(e, '+.3f')} \\\\")
tex += [r"\bottomrule", r"\end{tabular}"]
(RES / "table_joint_bootstrap.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

say("\nMethods paragraph (two sentences): Uncertainty from the days scored was estimated with a calendar-synchronised block "
    "bootstrap: within each archive the union of scored dates was cut into consecutive 30-day (and 90-day) blocks and one "
    "multinomial draw of block counts per replicate was applied to every gauge's partial sums, so gauges sharing a storm were "
    "re-weighted together, gauges whose records do not cover a drawn block were untouched, and per-basin NSE was recomputed "
    "exactly from the resampled sums (B = 1,000). A joint spatiotemporal variant additionally resampled 10-degree (and 2-degree) gauge cells "
    "within each archive on the same day draw; we report 2.5-97.5 percentile ranges of the win rates (which block resampling "
    "attenuates toward 50 %, so they are ranges, not confidence intervals), of the median paired dNSE and of the normalised pooled PSS "
    "1 - sum_i(1 - NSE_TimesFM,i) / sum_i(1 - NSE_pers,i) with NSE floored at -1, which weights every basin's squared error by "
    "1/(n_i sigma_i^2) and so does not depend on the archives' discharge units.")
say(f"\n[done in {time.time() - t0:.0f} s]")
(RES / "REVIEW4_JOINT_BOOTSTRAP.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] wrote REVIEW4_JOINT_BOOTSTRAP.txt, review4_joint_bootstrap.csv, table_joint_bootstrap.tex")
