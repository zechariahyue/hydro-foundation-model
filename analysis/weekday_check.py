"""Is the stride-7 offset sensitivity a weekday effect?

The seventh-day offsets within an archive whose gauges share calendar days are seven weekdays.
From the stored stride-1 TimesFM forecasts (models/run_timesfm_stride1.py) this script scores,
per weekday of the TARGET day, (i) the share of basins in which TimesFM beats persistence /
AR(2) on that weekday's targets alone and (ii) the median relative day-to-day flow change
|q_t - q_{t-1}| / mean(q) on that weekday, which is the signal a weekly operating cycle leaves.
Five archives with a usable date index (CAMELS-BR's index is degenerate).
Outputs: WEEKDAY_CHECK.txt, weekday_check.csv
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "models"))
from run_foundation_models import load_basin_series  # noqa: E402
from stride1_check_lib import ar2_all  # noqa: E402

RES = HERE.parent / "results"
DS = ["CAMELS-US", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
L = []


def say(s=""):
    print(s, flush=True)
    L.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


per = pd.read_csv(RES / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_csv", "pers_csv", "ar2_csv"])
rows = []
for ds in DS:
    z = np.load(RES / f"timesfm_s1_{ds}_perday.npz")
    keep = set(per.loc[per.dataset == ds, "basin_id"])
    basins = load_basin_series(ds, last_years=5)
    wins_p = {d: [] for d in DAYS}
    wins_a = {d: [] for d in DAYS}
    chg = {d: [] for d in DAYS}
    off0 = []
    for bid, qs in basins.items():
        if bid not in keep or f"{bid}__sim" not in z.files:
            continue
        q = qs.values.astype(np.float32).astype(np.float64)
        idx = z[f"{bid}__idx"]
        sim = z[f"{bid}__sim"].astype(np.float64)
        obs, pers = q[idx], q[idx - 1]
        ar2 = ar2_all(q, idx)
        dow = pd.DatetimeIndex(qs.index[idx]).dayofweek.values
        off0.append(dow[0])
        rel = np.abs(obs - pers) / max(q.mean(), 1e-9)
        for k, d in enumerate(DAYS):
            m = dow == k
            if m.sum() < 30:
                continue
            wins_p[d].append(nse(obs[m], sim[m]) > nse(obs[m], pers[m]))
            wins_a[d].append(nse(obs[m], sim[m]) > nse(obs[m], ar2[m]))
            chg[d].append(np.median(rel[m]))
    off0 = pd.Series(off0).value_counts()
    say(f"\n=== {ds}: {len(wins_p['Mon'])} basins; weekday of the benchmark's first target (offset 0): "
        + ", ".join(f"{DAYS[k]} {n}" for k, n in off0.items()))
    say(f"{'weekday':8s} {'TFM>pers %':>10s} {'TFM>AR2 %':>10s} {'median |dq|/mean q':>18s}")
    base = np.median([np.median(chg[d]) for d in DAYS])
    for d in DAYS:
        wp, wa, c = 100 * np.mean(wins_p[d]), 100 * np.mean(wins_a[d]), float(np.median(chg[d]))
        say(f"{d:8s} {wp:10.1f} {wa:10.1f} {c:18.4f}")
        rows.append(dict(dataset=ds, weekday=d, n=len(wins_p[d]), win_pers=wp, win_ar2=wa, med_rel_change=c))
    say(f"  spread of TFM>pers across weekdays: {min(100 * np.mean(wins_p[d]) for d in DAYS):.1f}-{max(100 * np.mean(wins_p[d]) for d in DAYS):.1f} %; "
        f"max/min of median relative change: {max(np.median(chg[d]) for d in DAYS) / max(min(np.median(chg[d]) for d in DAYS), 1e-12):.2f}")
pd.DataFrame(rows).to_csv(RES / "weekday_check.csv", index=False)
(RES / "WEEKDAY_CHECK.txt").write_text("\n".join(L), encoding="utf-8")
print("[OK] wrote WEEKDAY_CHECK.txt")
