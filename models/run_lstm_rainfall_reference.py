#!/usr/bin/env python3
"""
A rainfall-informed reference for the rainfall-ceiling analysis.

The Letter shows that what a discharge-only forecaster fails to remove is error on rain days,
but scores no model that sees rainfall, so it cannot say how much of that error rainfall would
remove. This script trains, per archive, three global LSTMs of the same design as the
univariate global LSTM (run_global_lstm.py: 365-day lookback, 128 hidden, per-basin
z-scoring from the pre-test period, trained on the pre-test history only; here with batch 2048,
lr 2e-3, <=120k windows and <=15 epochs so that three variants x two archives fit a shared GPU):

  uni     : past discharge only                       (control; same as run_global_lstm.py)
  lagged  : past discharge + forcings up to day t-1   (deployable: no forecast-day rainfall)
  sameday : past discharge + forcings up to day t     (perfect knowledge of the forecast day's
                                                       rainfall; the oracle assumption of the
                                                       rainfall-ceiling test)

Each is scored one day ahead at EVERY day of the last-five-year window from t = 512 onwards
(stride 1), on exactly the days and basins of rainfall_ceiling_test_v2.py (same loader, same
masks), and the per-day forecasts are stored so the rain-day / dry-day comparison can be made
on identical days against TimesFM, persistence and AR(2).

Forcings: CAMELS-US Daymet prcp, srad, tmax, tmin, vp; CAMELS-AUS prcp only.
Outputs: experiments/results/lstm_rainref_<DS>_perday.npz (per basin: idx, obs, pers, uni,
lagged, sameday, P0) and lstm_rainref_summary.csv.
"""
import os
import sys
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve()
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "evaluation"))
from metrics import compute_all_metrics  # noqa: E402

DATA = Path(os.environ.get("CAMELS_DATA_DIR", "data/processed"))
RES = Path(os.environ.get("RESULTS_DIR", "results"))
QCOL = "QObs(mm/d)"
FORCINGS = {"CAMELS-US": ["prcp", "srad", "tmax", "tmin", "vp"], "CAMELS-AUS": ["prcp"]}
CTX, LAST_YEARS, LOOKBACK = 512, 5, 365
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"   # overridden by --device


def load(ds):
    """Same window and masks as rainfall_ceiling_test_v2.load_with_precip, plus the pre-test part."""
    cols = FORCINGS[ds]
    out = {}
    n_keep = int(LAST_YEARS * 365.25)
    for pf in sorted((DATA / ds).glob("*.parquet")):
        try:
            df = pd.read_parquet(pf)
        except Exception:
            continue
        if QCOL not in df.columns or any(c not in df.columns for c in cols):
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                df.index = pd.to_datetime(df.index)
            except Exception:
                continue
        try:
            degenerate = df.index.normalize().nunique() < 0.5 * len(df)
        except Exception:
            degenerate = True
        if degenerate:
            te, tr = df.iloc[-n_keep:], df.iloc[:-n_keep]
        else:
            cut = df.index.max() - pd.Timedelta(days=n_keep)
            te, tr = df[df.index > cut], df[df.index <= cut]

        def arr(d):
            q = pd.to_numeric(d[QCOL], errors="coerce")
            F = d[cols].apply(pd.to_numeric, errors="coerce")
            m = q.notna() & F.notna().all(axis=1) & (q >= 0)
            return q[m].to_numpy(np.float32), F[m].to_numpy(np.float32)

        q_te, f_te = arr(te)
        q_tr, f_tr = arr(tr)
        if len(q_te) < CTX + 200 or len(q_tr) < LOOKBACK + 400:
            continue
        mu_q, sd_q = float(q_tr.mean()), float(q_tr.std())
        mu_f, sd_f = f_tr.mean(0), f_tr.std(0)
        if not np.isfinite(sd_q) or sd_q <= 0 or not np.all(np.isfinite(sd_f)):
            continue
        sd_f = np.where(sd_f > 0, sd_f, 1.0)
        out[pf.stem] = dict(q_tr=q_tr, f_tr=f_tr, q_te=q_te, f_te=f_te,
                            mu_q=mu_q, sd_q=sd_q, mu_f=mu_f, sd_f=sd_f)
    return out


def features(q, F, b, variant):
    """z-scored feature matrix (T, k). 'lagged' shifts forcings by one day so that the window
    ending at t-1 carries forcings up to t-1 only; 'sameday' appends the day-t forcing to the
    last row by shifting forcings forward instead (forcing at row t-1 is the day-t value)."""
    zq = ((q - b["mu_q"]) / b["sd_q"])[:, None]
    if variant == "uni":
        return zq.astype(np.float32)
    zf = (F - b["mu_f"]) / b["sd_f"]
    if variant == "sameday":
        zf = np.vstack([zf[1:], zf[-1:]])      # row t holds forcing of day t+1 (= the target day)
    return np.hstack([zq, zf]).astype(np.float32)


class LSTM(nn.Module):
    def __init__(self, k, hidden=128, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(k, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.head(o[:, -1]).squeeze(-1)


@torch.no_grad()
def infer(model, X, bs=2048):
    model.eval()
    return np.concatenate([model(X[i:i + bs].to(DEVICE)).cpu().numpy() for i in range(0, len(X), bs)])


RESIDUAL = False   # --residual: predict z(Q_t) - z(Q_{t-1}) and add z(Q_{t-1}) back at inference


def windows(Z, y, starts):
    idx = starts[:, None] + np.arange(LOOKBACK)[None, :]
    t = starts + LOOKBACK
    return Z[idx], (y[t] - y[t - 1] if RESIDUAL else y[t])


def train(ds, basins, variant, max_windows, epochs, seed, a_batch=2048, lr=2e-3):
    rng = np.random.RandomState(seed); torch.manual_seed(seed)
    per = max(200, max_windows // len(basins))
    X, y = [], []
    for b in basins.values():
        Z = features(b["q_tr"], b["f_tr"], b, variant)
        zq = Z[:, 0]
        n = len(Z) - LOOKBACK - 1
        st = np.arange(0, n + 1)
        if len(st) > per:
            st = rng.choice(st, per, replace=False)
        Xi, yi = windows(Z, zq, st)
        X.append(Xi); y.append(yi)
    X = np.concatenate(X); y = np.concatenate(y)
    perm = rng.permutation(len(X)); X, y = X[perm], y[perm]
    nv = max(1, int(0.1 * len(X)))
    # keep the window tensors ON THE GPU: system RAM is shared with other jobs and a host-side
    # random gather over ~1 GB paged to disk (the k=6 variants stalled for 30+ min that way)
    Xv, yv = torch.from_numpy(np.ascontiguousarray(X[:nv])).to(DEVICE), y[:nv]
    Xt, yt = torch.from_numpy(np.ascontiguousarray(X[nv:])).to(DEVICE), torch.from_numpy(y[nv:]).to(DEVICE)
    k = X.shape[2]; del X
    print(f"  [{ds}/{variant}] train windows {len(Xt):,} (val {nv:,}), k={k}", flush=True)
    model = LSTM(k).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train(); order = torch.randperm(len(Xt))
        for i in range(0, len(Xt), a_batch):
            bi = order[i:i + a_batch]
            opt.zero_grad()
            bi = bi.to(DEVICE)
            loss = nn.functional.mse_loss(model(Xt[bi]), yt[bi])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        v = float(np.mean((infer(model, Xv) - yv) ** 2))
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
        print(f"    ep{ep + 1:02d} val_mse={v:.4f}{'  *' if bad == 0 else ''}", flush=True)
        if bad >= 5:
            break
    model.load_state_dict(best_state)
    return model


def main():
    global DEVICE, RESIDUAL
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CAMELS-US", "CAMELS-AUS"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max_windows", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--out_suffix", default="", help="appended to the npz/summary file names (e.g. _seed1)")
    ap.add_argument("--residual", action="store_true",
                    help="residual parameterisation Qhat_t = Q_{t-1} + f(X_t) (z-space); output names carry _res")
    a = ap.parse_args()
    DEVICE = a.device
    RESIDUAL = a.residual
    if RESIDUAL:
        a.out_suffix = "_res" + a.out_suffix
    torch.set_num_threads(16)
    summary = []
    for ds in a.datasets:
        basins = load(ds)
        print(f"=== {ds}: {len(basins)} basins ===", flush=True)
        models = {v: train(ds, basins, v, a.max_windows, a.epochs, a.seed, a.batch, a.lr) for v in ("uni", "lagged", "sameday")}
        store = {}
        for bid, b in basins.items():
            q = b["q_te"]
            idx = np.arange(CTX, len(q))                      # identical days to rainfall_ceiling_test_v2
            rec = {"idx": idx, "obs": q[idx], "pers": q[idx - 1], "P0": b["f_te"][idx, 0]}
            for v, model in models.items():
                Z = features(q, b["f_te"], b, v)
                st = idx - LOOKBACK
                Xw = torch.from_numpy(Z[st[:, None] + np.arange(LOOKBACK)[None, :]])
                pred_z = infer(model, Xw) + (Z[idx - 1, 0] if RESIDUAL else 0.0)
                rec[v] = pred_z * b["sd_q"] + b["mu_q"]
            store[bid] = rec
            row = {"dataset": ds, "basin_id": bid, "n": len(idx)}
            for v in ("uni", "lagged", "sameday"):
                row.update({f"{k}_{v}": val for k, val in compute_all_metrics(rec["obs"], rec[v]).items() if k in ("NSE", "KGE", "PBIAS")})
            row["NSE_pers"] = compute_all_metrics(rec["obs"], rec["pers"])["NSE"]
            summary.append(row)
        np.savez_compressed(RES / f"lstm_rainref_{ds}_perday{a.out_suffix}.npz",
                            **{f"{bid}__{k}": v for bid, rec in store.items() for k, v in rec.items()})
        print(f"  saved per-day forecasts for {len(store)} basins", flush=True)
    df = pd.DataFrame(summary)
    df.to_csv(RES / f"lstm_rainref_summary{a.out_suffix}.csv", index=False)
    print(df.groupby("dataset")[["NSE_pers", "NSE_uni", "NSE_lagged", "NSE_sameday"]].median().round(3))


if __name__ == "__main__":
    main()
