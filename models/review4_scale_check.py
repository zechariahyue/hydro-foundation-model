"""Scale-equivariance check of the inference pipelines, f(cQ) = c f(Q) (review 4, point 3.8).

The archives store discharge in different native units (ft3/s, m3/s, mm/d). NSE is unit-free, but a
pre-trained model need not be scale-equivariant. This script forecasts the same benchmark targets
import os
from the context q and from c*q, c in {0.0283168 (ft3/s -> m3/s), 35.3147, 1000, 0.001}, and compares
f(cQ)/c with f(Q): relative departure |f(cQ)/c - f(Q)| / (|f(Q)| + 1e-6) per forecast (median, 95th
percentile, max) and the per-basin NSE on those targets at each scale. TimesFM: 10 basins per archive,
first 40 seventh-day benchmark targets (offset 0). Chronos (20 samples, batch 8, torch seed fixed
before every predict call, median of the samples): 3 of those basins per archive; the sampling-noise
floor is quantified by running c = 1 twice with different seeds. Model loading follows
run_foundation_models.py (same checkpoints, hparams, float32).

Because TimesFM normalises the context by the mean and std of its FIRST 32-value patch and replaces a
std below 1e-6 by 1.0, the script also flags every forecast whose first patch is constant (typically a
zero-flow start) and audits how often that occurs across the whole seventh-day benchmark (CPU).

Outputs: experiments/results/REVIEW4_SCALE_CHECK.txt, review4_scale_check.csv (one row per forecast)
Usage  : python experiments/models/review4_scale_check.py [--summary_only]   (GPU, < 10 min; seed 20261202;
         --summary_only re-reads review4_scale_check.csv and redoes the CPU summaries and the audit)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_foundation_models import load_basin_series, RESULTS_DIR, DEVICE  # noqa: E402

CTX, HORIZON, STRIDE, N_T = 512, 1, 7, 40
SEED = 20261202
SCALES = [1.0, 0.0283168, 35.3147, 1000.0, 0.001]
DS = ["CAMELS-US", "CAMELS-BR", "CAMELS-CL", "CAMELS-AUS", "LamaH-CE", "CAMELS-IND"]
N_TFM, N_CHR, NS, BATCH = 10, 3, 20, 8
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def nse(o, s):
    d = ((o - o.mean()) ** 2).sum()
    return 1 - ((o - s) ** 2).sum() / d if d > 0 else np.nan


def pick_basins():
    per = pd.read_csv(RESULTS_DIR / "stride1_per_basin.csv", dtype={"basin_id": str}).dropna(subset=["tfm_csv", "pers_csv"])
    rng = np.random.default_rng(SEED)
    out = {}
    for ds in DS:
        series = load_basin_series(ds, last_years=5)
        ids = [b for b in per.loc[per.dataset == ds, "basin_id"] if b in series and len(series[b]) >= CTX + STRIDE * (N_T - 1) + HORIZON]
        for b in rng.choice(ids, size=N_TFM, replace=False):
            q = series[b].values.astype(np.float32)
            idx = CTX + STRIDE * np.arange(N_T)
            out[(ds, b)] = (q, idx)
    return out


def summarise(df, model):
    say(f"\n=== {model}: relative departure |f(cQ)/c - f(Q)| / (|f(Q)| + 1e-6), all forecasts ===")
    say(f"{'c':>10s} {'n fc':>6s} {'median':>10s} {'p95':>10s} {'max':>10s} {'>0.1 %':>7s} {'>1 %':>7s} | median NSE (n basins) | max |dNSE| vs c=1 | basins |dNSE|>0.01")
    base = df[df.c == 1.0].set_index(["dataset", "basin_id", "j"])["f_over_c"]
    nse_base = df[df.c == 1.0].groupby(["dataset", "basin_id"]).apply(lambda g: nse(g.obs.values, g.f_over_c.values))
    for c in SCALES:
        g = df[df.c == c].set_index(["dataset", "basin_id", "j"])
        f0 = base.reindex(g.index).values
        rel = np.abs(g.f_over_c.values - f0) / (np.abs(f0) + 1e-6)
        nse_c = g.groupby(level=[0, 1]).apply(lambda h: nse(h.obs.values, h.f_over_c.values))
        d = (nse_c - nse_base.reindex(nse_c.index)).abs()
        say(f"{c:10.4g} {len(rel):6d} {np.median(rel):10.2e} {np.percentile(rel, 95):10.2e} {rel.max():10.2e} "
            f"{100 * (rel > 1e-3).mean():7.2f} {100 * (rel > 1e-2).mean():7.2f} | {nse_c.median():8.3f} ({len(nse_c)}) | {d.max():12.4f} | {int((d > 0.01).sum())}")
    say("per archive, c != 1 pooled: median / p95 / max relative departure | the same departure as a fraction of the context MEAN flow (well-conditioned when f(Q) ~ 0)")
    for ds in DS:
        g = df[(df.dataset == ds) & (df.c != 1.0)].set_index(["dataset", "basin_id", "j"])
        f0 = base.reindex(g.index).values
        rel = np.abs(g.f_over_c.values - f0) / (np.abs(f0) + 1e-6)
        rm = np.abs(g.f_over_c.values - f0) / np.where(g.ctx_mean.values > 0, g.ctx_mean.values, np.nan)   # all-zero contexts excluded
        say(f"  {ds:10s} n={len(rel):5d}  {np.median(rel):.2e} / {np.percentile(rel, 95):.2e} / {rel.max():.2e} | "
            f"{np.nanmedian(rm):.2e} / {np.nanpercentile(rm, 95):.2e} / {np.nanmax(rm):.2e} (n={np.isfinite(rm).sum()})")
    for c in SCALES[1:]:
        g = df[df.c == c].set_index(["dataset", "basin_id", "j"])
        rm = np.abs(g.f_over_c.values - base.reindex(g.index).values) / np.where(g.ctx_mean.values > 0, g.ctx_mean.values, np.nan)
        say(f"  c={c:<10g} departure / context mean flow (n={np.isfinite(rm).sum()}): median {np.nanmedian(rm):.2e}, p95 {np.nanpercentile(rm, 95):.2e}, "
            f"max {np.nanmax(rm):.2e}, > 1 % of mean flow: {100 * np.nanmean(rm > 0.01):.2f} % of forecasts")


def audit_constant_first_patch():
    """Whole benchmark (offset-0 seventh-day targets): how often is the first 32-value patch of a context constant?"""
    say("\n=== Whole-benchmark audit: seventh-day targets whose 512-observation context starts with a CONSTANT first patch (32 values) ===")
    say("(TimesFM then normalises with sigma = 1 instead of the patch std, so f(cQ) != c f(Q) for that forecast; native units)")
    say(f"{'archive':10s} {'basins':>6s} {'targets':>8s} | std<1e-6 % | of which all-zero % | std<1e-3 % | basins with >=1 such target %")
    tot = dict(b=0, t=0, c=0, z=0, c3=0, bb=0)
    for ds in DS:
        series = load_basin_series(ds, last_years=5)
        nb = nt = nc = nz = nc3 = nbb = 0
        for b, qs in series.items():
            q = qs.values.astype(np.float32)
            if len(q) < CTX + HORIZON:
                continue
            starts = np.arange(0, len(q) - CTX - HORIZON + 1, STRIDE)
            first = np.stack([q[s:s + 32] for s in starts])
            sd = first.std(axis=1)
            const = sd < 1e-6
            nb += 1; nt += len(starts); nc += int(const.sum()); nz += int((const & (np.abs(first).max(axis=1) == 0)).sum())
            nc3 += int((sd < 1e-3).sum()); nbb += int(const.any())
        say(f"{ds:10s} {nb:6d} {nt:8d} | {100 * nc / nt:9.2f} | {100 * nz / max(nc, 1):18.1f} | {100 * nc3 / nt:9.2f} | {100 * nbb / nb:6.1f}")
        for k, v in zip(["b", "t", "c", "z", "c3", "bb"], [nb, nt, nc, nz, nc3, nbb]):
            tot[k] += v
    say(f"{'All':10s} {tot['b']:6d} {tot['t']:8d} | {100 * tot['c'] / tot['t']:9.2f} | {100 * tot['z'] / max(tot['c'], 1):18.1f} | "
        f"{100 * tot['c3'] / tot['t']:9.2f} | {100 * tot['bb'] / tot['b']:6.1f}")


def flag_rows(df, basins):
    """Add first-patch std (native units) and the zero share of the context to every forecast row."""
    key = {}
    for (ds, bid), (q, idx) in basins.items():
        for j, t in enumerate(idx):
            c = q[t - CTX:t]
            key[(ds, bid, j)] = (float(c[:32].std()), float((c == 0).mean()), float(np.median(c)), float(c.mean()))
    v = np.array([key[(r.dataset, r.basin_id, r.j)] for r in df.itertuples()])
    df["patch_std"], df["ctx_zero_share"], df["ctx_median"], df["ctx_mean"] = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    return df


def split_by_patch(df):
    """TimesFM departures (c != 1) for constant vs non-constant first patch; per affected basin NSE by scale."""
    say("\nTimesFM departures split by whether the context's first patch is constant (std < 1e-6 in native units):")
    base = df[df.c == 1.0].set_index(["dataset", "basin_id", "j"])["f_over_c"]
    g = df[df.c != 1.0].set_index(["dataset", "basin_id", "j"])
    rel = np.abs(g.f_over_c.values - base.reindex(g.index).values) / (np.abs(base.reindex(g.index).values) + 1e-6)
    const = g.patch_std.values < 1e-6
    for name, m in [("constant first patch", const), ("non-constant first patch", ~const)]:
        if m.sum():
            say(f"  {name:26s} n={m.sum():5d}: median {np.median(rel[m]):.2e}, p95 {np.percentile(rel[m], 95):.2e}, max {rel[m].max():.2e}, "
                f">1e-3: {100 * (rel[m] > 1e-3).mean():.2f} %")
    say("Basins whose 40-target NSE moves by more than 0.01 at any scale (NSE at c = 1 / 0.0283 / 35.3 / 1000 / 0.001; share of targets with constant first patch; median obs):")
    for (ds, bid), h in df.groupby(["dataset", "basin_id"]):
        ns = {c: nse(h[h.c == c].obs.values, h[h.c == c].f_over_c.values) for c in SCALES}
        if max(abs(ns[c] - ns[1.0]) for c in SCALES[1:]) > 0.01:
            h1 = h[h.c == 1.0]
            say(f"  {ds:10s} {bid:>10s}: " + " / ".join(f"{ns[c]:9.3f}" for c in SCALES) + f"; const {100 * (h1.patch_std < 1e-6).mean():5.1f} %; median obs {np.median(h1.obs):.3g}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--summary_only", action="store_true"); a = ap.parse_args()
    say(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}; seed {SEED}; scales {SCALES}")
    basins = pick_basins()
    say(f"TimesFM basins: {len(basins)} ({N_TFM} per archive), {N_T} seventh-day targets each (offset 0, idx = 512 + 7j)")
    if a.summary_only:
        df = flag_rows(pd.read_csv(RESULTS_DIR / "review4_scale_check.csv", dtype={"basin_id": str}), basins)
        finish(df)
        return
    rows = []

    # ------------------------------------------------------------------ TimesFM
    import timesfm
    t0 = time.time()
    tfm = timesfm.TimesFm(hparams=timesfm.TimesFmHparams(backend="gpu", per_core_batch_size=128, horizon_len=HORIZON,
                                                         input_patch_len=32, output_patch_len=128),
                          checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-1.0-200m-pytorch"))
    n_small_sigma = {c: 0 for c in SCALES}
    for (ds, bid), (q, idx) in basins.items():
        ctxs = np.stack([q[t - CTX:t] for t in idx])                     # (N_T, 512) float32
        for c in SCALES:
            cc = (ctxs * np.float32(c)).astype(np.float32)
            n_small_sigma[c] += int((cc[:, :32].std(axis=1, ddof=0) < 1e-6).sum())   # first-patch sigma below TimesFM's tolerance
            f, _ = tfm.forecast(list(cc), freq=[0] * len(cc))
            f = np.asarray(f)[:, 0].astype(np.float64)
            for j in range(N_T):
                rows.append(dict(model="TimesFM", dataset=ds, basin_id=bid, j=j, c=c, obs=float(q[idx[j]]),
                                 f_scaled=f[j], f_over_c=f[j] / c))
    say(f"TimesFM done in {time.time() - t0:.0f} s; contexts whose first 32-value patch has std < 1e-6 (TimesFM then uses sigma = 1): "
        + ", ".join(f"c={c:g}: {n}" for c, n in n_small_sigma.items()))
    del tfm; torch.cuda.empty_cache()

    # ------------------------------------------------------------------ Chronos
    from chronos import ChronosPipeline
    t0 = time.time()
    pipe = ChronosPipeline.from_pretrained("amazon/chronos-t5-large", device_map=DEVICE, torch_dtype=torch.float32)
    rng = np.random.default_rng(SEED + 1)
    chr_basins = []
    for ds in DS:
        keys = [k for k in basins if k[0] == ds]
        chr_basins += [keys[i] for i in rng.choice(len(keys), size=N_CHR, replace=False)]
    say(f"Chronos basins: {len(chr_basins)} ({N_CHR} per archive), {NS} samples, batch {BATCH}, median of samples")

    def chronos_forecast(ctxs, seed):
        out = []
        for i in range(0, len(ctxs), BATCH):
            torch.manual_seed(seed)
            f = pipe.predict([torch.tensor(x) for x in ctxs[i:i + BATCH]], prediction_length=HORIZON, num_samples=NS)
            out.append(np.median(f.numpy()[:, :, 0], axis=1))
        return np.concatenate(out).astype(np.float64)

    for (ds, bid) in chr_basins:
        q, idx = basins[(ds, bid)]
        ctxs = np.stack([q[t - CTX:t] for t in idx])
        for c in SCALES + ["repeat"]:
            if c == "repeat":
                f = chronos_forecast(ctxs, SEED + 7)
                for j in range(N_T):
                    rows.append(dict(model="Chronos-repeat", dataset=ds, basin_id=bid, j=j, c=1.0, obs=float(q[idx[j]]), f_scaled=f[j], f_over_c=f[j]))
                continue
            f = chronos_forecast((ctxs * np.float32(c)).astype(np.float32), SEED)
            for j in range(N_T):
                rows.append(dict(model="Chronos", dataset=ds, basin_id=bid, j=j, c=c, obs=float(q[idx[j]]), f_scaled=f[j], f_over_c=f[j] / c))
        torch.cuda.empty_cache()
    say(f"Chronos done in {time.time() - t0:.0f} s")

    df = flag_rows(pd.DataFrame(rows), basins)
    df.to_csv(RESULTS_DIR / "review4_scale_check.csv", index=False)
    finish(df)


def finish(df):
    summarise(df[df.model == "TimesFM"], "TimesFM (10 basins/archive, 40 targets each)")
    split_by_patch(df[df.model == "TimesFM"])
    summarise(df[df.model == "Chronos"], "Chronos (3 basins/archive, 40 targets each, 20 samples, same torch seed at every scale)")
    # noise floor: c = 1 with a different seed
    a = df[(df.model == "Chronos") & (df.c == 1.0)].set_index(["dataset", "basin_id", "j"])["f_over_c"]
    b = df[df.model == "Chronos-repeat"].set_index(["dataset", "basin_id", "j"])["f_over_c"].reindex(a.index)
    rel = np.abs(b.values - a.values) / (np.abs(a.values) + 1e-6)
    say(f"\nChronos sampling-noise floor (c = 1, seed {SEED} vs seed {SEED + 7}, {len(rel)} forecasts): "
        f"median {np.median(rel):.2e}, p95 {np.percentile(rel, 95):.2e}, max {rel.max():.2e}")
    obs = df[(df.model == "Chronos") & (df.c == 1.0)].set_index(["dataset", "basin_id", "j"])["obs"]
    nse_a = a.groupby(level=[0, 1]).apply(lambda h: nse(obs.reindex(h.index).values, h.values))
    nse_b = b.groupby(level=[0, 1]).apply(lambda h: nse(obs.reindex(h.index).values, h.values))
    say(f"  per-basin NSE change from the seed alone: max |dNSE| {(nse_a - nse_b).abs().max():.4f}, basins > 0.01: {int(((nse_a - nse_b).abs() > 0.01).sum())} of {len(nse_a)}")

    audit_constant_first_patch()
    say("\nWhat the pipelines do internally (installed package source):")
    say("  TimesFM 1.0-200m (timesfm 1.3.0, timesfm/pytorch_patched_decoder.py, PatchedTimeSeriesDecoder._forward_transform / _masked_mean_std):")
    say("    the whole context is normalised by the mean and standard deviation of the FIRST input patch (32 values) with at least three")
    say("    unpadded values, the forecast is de-normalised with the same (mu, sigma); sigma < tolerance (1e-6) is replaced by 1.0.")
    say("    Hence f(cQ) = c f(Q) exactly in real arithmetic unless the first patch is constant to within 1e-6 after scaling.")
    say("  Chronos-T5-large (chronos-forecasting 2.2.2, chronos/chronos.py, MeanScaleUniformBins._input_transform / output_transform):")
    say("    the context is divided by its mean absolute value (mean scaling; scale <= 0 -> 1), bucketised into 4,094 uniform bins between")
    say("    -15 and 15, sampled tokens are mapped back to bin centres and multiplied by the scale -> exactly scale-equivariant up to")
    say("    floating-point rounding at bin boundaries and to the sampling draw.")
    (RESULTS_DIR / "REVIEW4_SCALE_CHECK.txt").write_text("\n".join(L), encoding="utf-8")
    print("[OK] REVIEW4_SCALE_CHECK.txt, review4_scale_check.csv")


if __name__ == "__main__":
    main()
