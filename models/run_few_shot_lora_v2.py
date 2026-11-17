#!/usr/bin/env python3
"""
Few-shot LoRA fine-tuning of Chronos, done properly.

Why a v2: run_few_shot_lora.py trained the adapters with
    model(input_ids=ctx.long().clamp(0, 4095), labels=tgt.long().clamp(0, 4095))
i.e. raw discharge values cast to integers and used directly as token ids, bypassing the
Chronos tokenizer (mean scaling + uniform bins). The adapters were therefore trained on
meaningless tokens, and both arms were scored on a single sampled trajectory. Its "no gain"
result says nothing about fine-tuning.

This version
  * tokenises contexts and labels with the pipeline's own tokenizer
    (context_input_transform / label_input_transform), so the cross-entropy loss is the one
    Chronos was pre-trained with;
  * trains LoRA adapters (r=8, alpha=16, dropout 0.05, q/v projections, AdamW 1e-4, 5 epochs;
    labels are the tokenizer's prediction_length = 64 days after each context)
    pooled over a seeded subsample of an archive's basins, on the leading fraction f of each
    basin's PRE-TEST record;
  * scores the fine-tuned model with 20 sampled trajectories on the benchmark's own target
    points (last five years, 512-day context, stride 7), so the zero-shot reference is simply
    the 20-sample benchmark value (chronos_zero_shot_<DS>_l5s7.csv) for the same basins and days.

Outputs: experiments/results/chronos_lora20_<DS>_f<frac>.csv (per-basin metrics, same layout
as the benchmark files) and a paired summary printed at the end.

Usage:
    python run_few_shot_lora_v2.py --datasets CAMELS-IND CAMELS-AUS CAMELS-BR --fractions 0.05 0.25 --n_basins 120
"""
import os
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_foundation_models as rfm  # loader (incl. CAMELS-BR positional fallback), metrics, STRIDE

RES = rfm.RESULTS_DIR
CTX, DEVICE = 512, rfm.DEVICE
TRAIN_H = 64   # must equal the tokenizer's prediction_length; set from the pipeline at run time


def pre_test_series(ds, bid_set, last_years=5):
    """Pre-test part of each basin's record, with the same split rule as the benchmark loader."""
    out = {}
    n_keep = int(last_years * 365.25)
    for pf in sorted((rfm.DATA_DIR / ds).glob("*.parquet")):
        if pf.stem not in bid_set:
            continue
        df = pd.read_parquet(pf)
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        try:
            ndates = df.index.normalize().nunique()
        except Exception:
            ndates = 0
        if ndates >= 0.5 * len(df):
            cutoff = df.index.max() - pd.DateOffset(years=last_years)
            tr = df[df.index <= cutoff]
        else:
            tr = df.iloc[:-n_keep]
        q = pd.to_numeric(tr["QObs(mm/d)"], errors="coerce").dropna().values.astype(np.float32)
        if len(q) > 30:
            out[pf.stem] = q
    return out


def make_batches(seqs, rng, max_windows_per_basin=40):
    """(context, label) pairs: context up to CTX values, label the next TRAIN_H values."""
    pairs = []
    for q in seqs.values():
        n = len(q)
        if n < TRAIN_H + 10:
            continue
        ends = np.arange(10, n - TRAIN_H + 1)           # context end (exclusive)
        if len(ends) > max_windows_per_basin:
            ends = rng.choice(ends, max_windows_per_basin, replace=False)
        for e in ends:
            s = max(0, e - CTX)
            pairs.append((q[s:e], q[e:e + TRAIN_H]))
    return pairs


def pad_left(arrs):
    L = max(len(a) for a in arrs)
    out = np.full((len(arrs), L), np.nan, dtype=np.float32)
    for i, a in enumerate(arrs):
        out[i, L - len(a):] = a
    return torch.from_numpy(out)


def finetune(pipeline, pairs, epochs, lr, batch, seed):
    from peft import LoraConfig, TaskType, get_peft_model
    torch.manual_seed(seed)
    base = pipeline.model.model
    base.gradient_checkpointing_enable()   # the GPU is shared: trade compute for activation memory
    base.enable_input_require_grads()
    cfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16, lora_dropout=0.05,
                     target_modules=["q", "v"])
    model = get_peft_model(base, cfg)      # injects adapters in place: pipeline.predict uses them
    model.print_trainable_parameters()
    tok = pipeline.tokenizer
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(pairs))
        tot, nb = 0.0, 0
        for i in range(0, len(order), batch):
            b = [pairs[j] for j in order[i:i + batch]]
            ctx = pad_left([c for c, _ in b])
            lab = torch.from_numpy(np.stack([l for _, l in b]))
            ids, mask, scale = tok.context_input_transform(ctx)
            labels, lmask = tok.label_input_transform(lab, scale)
            labels = labels.masked_fill(~lmask.bool(), -100)
            out = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE), labels=labels.to(DEVICE))
            opt.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(out.loss); nb += 1
        print(f"    epoch {ep}/{epochs} loss {tot / max(nb, 1):.4f}", flush=True)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CAMELS-IND", "CAMELS-AUS", "CAMELS-BR"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.05, 0.25])
    ap.add_argument("--n_basins", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--num_samples", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from chronos import ChronosPipeline
    rfm.STRIDE = 7
    rows = []
    for ds in a.datasets:
        zs = pd.read_csv(RES / f"chronos_zero_shot_{ds}_l5s7.csv", dtype={"basin_id": str}).dropna(subset=["NSE"])
        rng = np.random.default_rng(a.seed)
        pick = set(rng.choice(zs.basin_id.values, min(a.n_basins, len(zs)), replace=False))
        test = {b: s for b, s in rfm.load_basin_series(ds, last_years=5).items() if b in pick}
        pre = pre_test_series(ds, pick)
        print(f"=== {ds}: {len(test)} test basins, {len(pre)} with pre-test history ===", flush=True)
        for f in a.fractions:
            print(f"--- fraction {f} ---", flush=True)
            pipeline = ChronosPipeline.from_pretrained("amazon/chronos-t5-large", device_map=DEVICE,
                                                       torch_dtype=torch.float32)
            global TRAIN_H
            TRAIN_H = pipeline.tokenizer.config.prediction_length
            seqs = {b: q[:max(10, int(f * len(q)))] for b, q in pre.items()}
            n_days = int(np.median([len(q) for q in seqs.values()]))
            pairs = make_batches(seqs, np.random.default_rng(a.seed))
            print(f"  median training days per basin {n_days}; {len(pairs)} training windows", flush=True)
            finetune(pipeline, pairs, a.epochs, a.lr, a.batch, a.seed)
            res = rfm.run_chronos_zero_shot(test, CTX, 1, num_samples=a.num_samples, batch_size=8,
                                            pipeline=pipeline)
            tag = f"f{f:.2f}".replace("0.", "")
            rfm.save_results(res, "chronos_lora20", "few_shot", ds, f"_{tag}")
            ft = pd.DataFrame([{"basin_id": b, **m} for b, m in res.items()])
            m = zs.merge(ft, on="basin_id", suffixes=("_zs", "_ft"))
            d = m.NSE_ft - m.NSE_zs
            rows.append(dict(dataset=ds, fraction=f, n=len(m), train_days=n_days,
                             nse_zs=m.NSE_zs.median(), nse_ft=m.NSE_ft.median(),
                             median_delta=d.median(), pct_improved=100 * (d > 0).mean()))
            print(f"  {ds} f={f}: zero-shot(20) {m.NSE_zs.median():.3f} -> LoRA(20) {m.NSE_ft.median():.3f} "
                  f"(median paired delta {d.median():+.3f}; improved in {100 * (d > 0).mean():.1f}% of {len(m)})", flush=True)
            del pipeline; torch.cuda.empty_cache()
    out = pd.DataFrame(rows)
    out.to_csv(RES / "chronos_lora20_summary.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
