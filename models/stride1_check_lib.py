"""Vectorised context-fitted AR(2) one-step forecasts (shared by analysis/stride1_check.py and
analysis/day_block_bootstrap.py). Identical to run_ar_baseline.ar_forecast(p=2) up to the ridge."""
import os
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from run_ar_baseline import RIDGE

CTX = 512


def ar2_all(q, idx):
    """AR(2)+intercept OLS (ridge 1e-6) on the 512-day context ending the day before each target in
    idx; returns the one-step forecasts for those targets."""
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
