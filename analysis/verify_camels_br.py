"""Verify the CAMELS-BR processed series against the raw archive and recover their dates.

The processed CAMELS-BR parquets carry a degenerate date index (the year encoded in nanoseconds),
so the benchmark truncates them BY POSITION (last 1,826 rows) and CAMELS-BR could not be included
in the calendar audits. This script reads the raw ANA streamflow files from the CAMELS-BR archive
(02_CAMELS_BR_streamflow_all_catchments.zip), checks that each processed series is the raw
non-missing series in the same order (which unit column it is, and whether it is an exact or a
contiguous match), recovers the calendar date of every processed row, and repeats the gap audit
on the benchmark's positional window: calendar span, share of seventh-day targets whose
predecessor is not the previous calendar day, share of contexts containing a dropped day.
Outputs: camels_br_dates_per_basin.csv, VERIFY_CAMELS_BR.txt
"""
import os
import io
import sys
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
from run_foundation_models import DATA_DIR  # noqa: E402

RES = HERE.parent / "results"
RAW = Path(str(Path(os.environ.get("CAMELS_RAW_DIR", "data/raw")) / "CAMELS-BR/02_CAMELS_BR_streamflow_all_catchments.zip"))
N_KEEP, CTX, STRIDE = int(5 * 365.25), 512, 7
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str})
ids = sorted(per.loc[per.dataset == "CAMELS-BR", "basin_id"].unique())
z = zipfile.ZipFile(RAW)
names = {n.split("/")[-1].split("_")[0]: n for n in z.namelist() if n.endswith("_streamflow.txt")}
rows = []
for k, bid in enumerate(ids):
    p = pd.read_parquet(DATA_DIR / "CAMELS-BR" / f"{bid}.parquet")
    pv = pd.to_numeric(p["QObs(mm/d)"], errors="coerce").to_numpy()
    r = dict(basin_id=bid, n_processed=len(pv), match="no raw file", unit_col=None)
    if bid in names:
        raw = pd.read_csv(io.BytesIO(z.read(names[bid])), sep=r"\s+")
        dates = pd.to_datetime(raw[["year", "month", "day"]])
        best = None
        for col in [c for c in ["streamflow_m3s", "streamflow_mm"] if c in raw.columns]:
            v = pd.to_numeric(raw[col], errors="coerce").to_numpy()
            # the processed parquet is the raw file row for row, missing values retained as NaN
            if len(v) == len(pv) and np.allclose(v, pv, rtol=1e-5, atol=1e-6, equal_nan=True):
                best = (col, "exact", dates.to_numpy()); break
            ok = np.isfinite(v)
            rv, rd = v[ok], dates[ok].to_numpy()
            if len(rv) == len(pv) and np.allclose(rv, pv, rtol=1e-5, atol=1e-6, equal_nan=True):
                best = (col, "exact (missing rows dropped)", rd); break
            # contiguous sub-series: locate the first 30 processed values inside the raw series
            fin = np.isfinite(pv)
            if fin.sum() >= 30 and len(rv) >= len(pv):
                head = pv[fin][:30]
                cand = np.flatnonzero(np.isclose(rv, head[0], rtol=1e-5, atol=1e-6))
                for c in cand:
                    seg = rv[c:c + len(pv)]
                    if len(seg) == len(pv) and np.allclose(seg[fin], pv[fin], rtol=1e-5, atol=1e-6):
                        best = (col, "contiguous", rd[c:c + len(pv)]); break
            if best:
                break
        if best:
            col, kind, rd = best
            r.update(match=kind, unit_col=col)
            # the benchmark's positional window: last N_KEEP rows, then NaNs dropped
            w_dates = pd.DatetimeIndex(rd[-N_KEEP:])
            w_vals = pv[-N_KEEP:]
            keep = np.isfinite(w_vals)
            w_dates = w_dates[keep]
            if len(w_dates) > CTX + 1:
                days = (w_dates[1:] - w_dates[:-1]).days.to_numpy()
                gap_before = np.concatenate([[1], days]) != 1
                t = np.arange(CTX, len(w_dates), STRIDE)
                cum = np.cumsum(gap_before)
                r.update(win_start=str(w_dates[0].date()), win_end=str(w_dates[-1].date()), n_obs=len(w_dates),
                         span_days=int((w_dates[-1] - w_dates[0]).days) + 1, n_gaps=int(gap_before.sum()),
                         monotonic=bool((days > 0).all()), n_targets=len(t),
                         pct_target_gap=100 * float(gap_before[t].mean()),
                         pct_ctx_gap=100 * float(((cum[t] - cum[t - CTX]) > 0).mean()),
                         ctx_gap_free=bool(((cum[t] - cum[t - CTX]) == 0).all()), window_gap_free=bool(~gap_before.any()))
        else:
            r["match"] = "NO MATCH"
    rows.append(r)
    if (k + 1) % 250 == 0:
        print(f"  {k + 1}/{len(ids)}", flush=True)
df = pd.DataFrame(rows)
df.to_csv(RES / "camels_br_dates_per_basin.csv", index=False)
say(f"CAMELS-BR evaluated basins: {len(df)}")
say("Match of processed series against the raw ANA file: " + ", ".join(f"{k} {v}" for k, v in df.match.value_counts().items()))
say("Unit column matched: " + ", ".join(f"{k} {v}" for k, v in df.unit_col.value_counts(dropna=False).items()))
ok = df[df.match.isin(["exact", "contiguous"])]
if len(ok):
    say(f"Rows strictly increasing in date: {100 * ok.monotonic.mean():.1f}% of matched basins")
    say(f"Positional window (last {N_KEEP} rows): calendar span median {ok.span_days.median():.0f} d (IQR {ok.span_days.quantile(.25):.0f}-{ok.span_days.quantile(.75):.0f}); "
        f"window end median {pd.to_datetime(ok.win_end).median().date()}, range {ok.win_end.min()} to {ok.win_end.max()}")
    say(f"Gaps: basins with any gap in window {100 * (ok.n_gaps > 0).mean():.1f}%; targets with predecessor not the previous day {ok.pct_target_gap.mean():.2f}% (mean of per-basin shares; max {ok.pct_target_gap.max():.2f}%); "
        f"contexts containing a dropped day {ok.pct_ctx_gap.mean():.1f}%; basins with every context gap-free {100 * ok.ctx_gap_free.mean():.1f}%")
(RES / "VERIFY_CAMELS_BR.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] VERIFY_CAMELS_BR.txt")
