# Yesterday's flow is hard to beat: where a foundation model improves next-day streamflow forecasts

Code, per-basin diagnostics and figures for **"Yesterday's flow is hard to beat: a foundation model improves next-day streamflow forecasts
mainly where rivers forget quickly, and forecast-day rainfall bounds what remains"** (Yue Zhu, Qingyang Liu) — submitted
to *Environmental Research Letters*, 2026.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## What this is

A benchmark of two general-purpose time-series foundation models (**TimesFM**, **Chronos**) and a
non-hydrological Transformer control (**PatchTST**) for one-day-ahead daily streamflow forecasting
across **6,569 catchments** from six CAMELS-family archives on five continents (CAMELS-US, -BR, -CL,
-AUS, -IND, LamaH-CE), under one protocol: the most recent five years of each basin's record, every
model scored on identical one-day-ahead target points at a seven-day stride, against **lag-1
persistence**, a **fitted AR(2)** on the same 512-day context, and a **fairly trained global LSTM**.
All models are univariate (past discharge only), so the setting is *data-scarce*, not ungauged.

The paper's question is hydrological, not which model wins: **which environmental conditions decide
whether a pre-trained model adds skill?**

## Findings

1. **Hydrograph memory tracks zero-shot skill far more closely than any catchment descriptor.**
   Spearman ρ between zero-shot NSE and lag-1 flow autocorrelation is +0.85 (TimesFM) and +0.86
   (Chronos), n = 6,569; aridity and flow regulation are not significant. The gradient survives when
   memory is measured on the 512 days *before* any scored forecast (TimesFM win rates
   64.6 / 52.9 / 37.5 / 24.1 %), but as a yes/no screen it is modest (64 % accurate in a held-out
   archive vs 55 % for always choosing persistence; it raises the pooled median NSE by only 0.003 but
   cuts the share of basins where the chosen forecast is worse than persistence from 55 % to 17 %).
   The association is shared by every forecaster (persistence +0.87, AR(2) +0.88), so memory indexes
   how predictable a hydrograph is; the models differ in what they do with the remainder. The nine
   static descriptors together predict held-out NSE at Spearman +0.65 under random cross-validation
   and +0.08 when the held-out unit is an archive (`DESCRIPTOR_MODEL_CV.txt`).
2. **Where the models add value differs, and depends on lead time.** At one-day lead TimesFM beats
   persistence in 67.9 % of the flashiest memory quartile but only 21.2 % of the most damped, where it
   degrades a forecast that already attains NSE 0.97; that loss is not a volume bias (correcting it
   leaves the win rates unchanged). Chronos improves on persistence modestly in every quartile
   (66.5 / 51.2 / 54.8 / 74.9 %), about as much as a fitted AR(2) does. At three- and seven-day leads
   the memory gradient remains while TimesFM's advantage widens (96 / 94 / 86 / 50 % at seven days).
   Scoring every day instead of every seventh (TimesFM, persistence and AR(2) only;
   `STRIDE1_CHECK.txt`) lowers every forecaster's absolute median NSE (a per-basin NSE on ≈185 days
   omits most of the window's largest floods) but sharpens the partition to 92 / 62 / 28 / 10 %; the
   one archive whose TimesFM-vs-persistence ordering depends on the days sampled is LamaH-CE. A
   spatial block bootstrap (whole 2–10° cells resampled; `SPATIAL_BLOCK_BOOTSTRAP.txt`) widens the
   intervals on these statistics by up to three times without moving any conclusion. A calendar-synchronised day-block bootstrap (one block draw per archive, so
   gauges sharing storms move together; optionally joined with 10° cells; `REVIEW4_JOINT_BOOTSTRAP.txt`) gives
   the day-sampling ranges that an independent-per-basin day bootstrap cannot.
3. **The two large models are near-equal.** TimesFM has the higher median in five archives and
   Chronos in CAMELS-BR; the paired difference is significant only in CAMELS-US (TimesFM) and
   CAMELS-BR (Chronos). PatchTST has no skill anywhere.
4. **Rainfall sets the ceiling, and we measured it.** On the 1,230 basins with daily precipitation,
   94 % of TimesFM's squared error falls on rain days. Its gain over persistence and AR(2) is a dry-day
   gain (−40 % dry-day error in the flashiest quartile, −7 % on rain days). An LSTM trained on the
   pre-test history with discharge only reaches median NSE 0.58 on the same days (TimesFM 0.50); given
   forcings up to the day before, 0.62; given the forecast day's rainfall, 0.73 (flashiest quartile
   0.21 → 0.52), removing 45–49 % of TimesFM's rain-day squared error. A linear rainfall oracle recovers
   only 8–28 %; a corrected LoRA pilot (proper tokenisation, 20-sample scoring, 90 basins) and
   locally fitted forcings on a few years do not help.
5. A fairly trained global LSTM is the most accurate model where a multi-year local record exists;
   zero-shot TimesFM lands within 0.01–0.06 NSE of it with no target-basin training.

## Zero-shot results — median NSE (last five years, stride 7, identical targets)

| Dataset | Basins | Chronos | TimesFM | PatchTST | Persistence | AR(2) | LSTM (global, fair) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CAMELS-US  | 671   | 0.661 | **0.707** | −0.021 | 0.585 | 0.646 | 0.729 |
| CAMELS-BR  | 3,836 | **0.822** | 0.812 | −0.010 | 0.821 | 0.825 | 0.839 |
| CAMELS-CL  | 394   | 0.856 | **0.866** | −0.005 | 0.869 | 0.871 | 0.878 |
| CAMELS-AUS | 560   | 0.591 | **0.607** |  0.001 | 0.520 | 0.503 | 0.651 |
| LamaH-CE   | 880   | 0.674 | **0.677** |  0.000 | 0.705 | 0.703 | 0.732 |
| CAMELS-IND | 228   | 0.595 | **0.647** | −0.003 | 0.636 | 0.615 | 0.660 |

Bold = best foundation model per archive. Chronos point forecasts are the mean of **twenty sampled
trajectories** (`--num_samples 20`); an earlier single-draw configuration depressed Chronos's NSE
(e.g. 0.490 on CAMELS-US) and has been superseded — see `results/MANIFEST_LIVE_INPUTS.md`.

## Repository structure

```
models/
  run_foundation_models.py   zero-shot TimesFM / Chronos / PatchTST / persistence (--num_samples, --batch_size)
  run_ar_baseline.py         fitted AR(p) on each 512-day context, identical target points
  run_global_lstm.py         fair per-dataset global LSTM (per-basin z-score, matched targets)
  run_few_shot_lora_v2.py    Chronos LoRA few-shot pilot (tokeniser-correct; 20-sample scoring on benchmark points)
  run_few_shot_lora.py       SUPERSEDED: its training step passed raw discharge values as token ids; results not used
  run_lstm_rainfall_reference.py  LSTMs with/without forcings on the rainfall-test days (the measured ceiling)
  run_few_shot_multivariate.py, run_attribute_ablation.py, train_baselines.py, baselines.py
  review4_scale_check.py     scale-equivariance f(cQ) = c f(Q) of the TimesFM / Chronos pipelines at four unit factors
analysis/
  build_basin_attributes.py  flow signatures (scale-invariant) + archive attributes -> results/basin_attributes.csv
  hydrological_controls.py   Spearman / importance / memory-quartile analysis
  controls_diagnostics.py    circularity, ceiling (PSS), regression-to-mean, partial correlation
  archive_level_controls.py  archive-level replication and the CAMELS-CL analysis
  ar_baseline_analysis.py    TimesFM / Chronos vs fitted AR(2) by memory quartile
  rainfall_ceiling_test_v2.py, rainfall_ceiling_chronos.py, figure_rainfall_ceiling.py
  review4_recession_baseline.py  context-fitted recession references R1/R2/R3 vs TimesFM, every day; dry/recession-day MAE ratios
  review5_recession_blend.py  equal-weight averages of TimesFM with persistence, R1, R3, AR(2) and a three-way mean, every day (does averaging with a recession reference beat averaging with persistence?)
  review6_blend_controls.py   blends with and without a foundation model on identical every-day targets (AR2+pers, AR2+R3, pers+R3, three-way; error decomposition; Chronos subset)
  review6_regimes.py          the memory gradient inside hydrological regime groups (snow, arid, intermittent, baseflow, regulated); rebuilds PET/P
  review6_timesfm_scaled.py   compares the native-unit TimesFM run with models/run_timesfm_stride1_scaled.py (context divided by its own std)
  review6_rain_lstm_seeds.py  scores the rainfall-reference LSTMs over training seeds (lstm_rainref_*_seed*.npz)
  review6_skill_map.py        map of the paired every-day TimesFM - persistence NSE at gauge coordinates
  review6_blend_figure.py     combination figure (median NSE and win share by quartile)
  review4_rain_ablation.py   matched rainfall corrections (context / +history / +forecast-day P / both), block-shuffled nulls, rain-day frequency
  review4_lead_references.py direct AR(2)_h, day-of-year climatology, anomaly persistence and a pers/clim blend at leads 1/3/7 on the lead-time targets
  normalise_tail_rmse.py, physical_diagnostics.py, br_quality_subset_check.py, sensitivity_analysis.py
  review4_populations.py     four-population robustness (all / excl. BR / curated BR / contemporary gap-free), archive-weighted estimates, thresholded wins, complete-case AR(2)
  review4_joint_bootstrap.py calendar-synchronised day-block bootstrap per archive (+ 10-deg cells): win-rate, median dNSE, pooled PSS ranges
  review4_prospective_predictors.py  seven first-512-day predictors (rho_1, persistence / AR(2) NSE, increment CV, lag-30, recession) of the every-day TimesFM-persistence gap; LOAO joint models; partial correlations
  review4_policies.py        selection policies with regret (incl. historical best / historical screen) and the continuous w(rho_1) and fixed-weight TimesFM/persistence blends, every-day and seventh-day
  figure_hydrological_controls.py, figure_zero_shot_overview.py, regenerate_l5s7_figures.py,
  figure_benchmark_design.py, build_real_basin_map.py
evaluation/
  metrics.py, assemble_table4_l5s7.py, eval_baselines_on_targets.py, reliability_diagrams.py, seasonal_bias.py
data/
  preprocess_camels.py, preprocess_camels_ind.py, fix_camels_br.py, dataloader.py
results/    per-basin diagnostics for every model x archive (`*_l5s7.csv`), the analysis reports
            (`*_REPORT.txt`, `CONTROLS_DIAGNOSTICS.txt`, ...) and MANIFEST_LIVE_INPUTS.md,
            which says which file backs which manuscript number
figures/    the manuscript and SI figures
```

## Setup

```bash
git clone https://github.com/zechariahyue/hydro-foundation-model.git
cd hydro-foundation-model
pip install -r requirements.txt
```

Paths come from environment variables with relative defaults:

```bash
export CAMELS_DATA_DIR="data/processed"   # per-basin parquet files. The discharge column is named QObs(mm/d) in every archive but holds
                                          # each archive's NATIVE unit: ft3/s (CAMELS-US), m3/s (CAMELS-BR, LamaH-CE, CAMELS-IND), mm/d (CAMELS-CL, CAMELS-AUS).
                                          # results/discharge_units.csv is the authoritative per-archive unit table; every reported statistic is scale-free.
export CAMELS_RAW_DIR="data/raw"          # raw archives (attribute tables, gauge coordinates)
export RESULTS_DIR="results"
export FIGURES_DIR="figures"
export CKPT_DIR="models/checkpoints"
```

Datasets (all public): CAMELS-US https://ral.ucar.edu/solutions/products/camels · CAMELS-BR
https://zenodo.org/records/3709337 · CAMELS-CL https://doi.org/10.5194/hess-22-5817-2018 ·
CAMELS-AUS https://doi.org/10.5194/essd-13-3847-2021 · CAMELS-IND https://doi.org/10.5194/essd-17-461-2025 ·
LamaH-CE https://zenodo.org/records/5153305.

## Reproducing the paper

```bash
DS="CAMELS-US CAMELS-BR CAMELS-CL CAMELS-AUS LamaH-CE CAMELS-IND"

# 1. preprocess
python data/preprocess_camels.py && python data/preprocess_camels_ind.py

# 2. zero-shot benchmark (TimesFM, Chronos with 20 samples, PatchTST, persistence)
python models/run_foundation_models.py --model all --mode zero_shot --datasets $DS \
       --last_years 5 --stride 7 --num_samples 20 --batch_size 8 --out_suffix _l5s7
python models/run_ar_baseline.py --datasets $DS --orders 1 2 5
python models/run_global_lstm.py --datasets $DS

# 3. hydrological controls (the paper's centrepiece)
python analysis/build_basin_attributes.py
python analysis/hydrological_controls.py
python analysis/controls_diagnostics.py
python analysis/archive_level_controls.py
python analysis/ar_baseline_analysis.py
python analysis/figure_hydrological_controls.py

# 4. rainfall ceiling (needs the CAMELS-US / CAMELS-AUS precipitation columns)
python analysis/rainfall_ceiling_test_v2.py
python analysis/rainfall_ceiling_chronos.py --stride 3 --num_samples 20
python analysis/figure_rainfall_ceiling.py

# 5. few-shot, ablation, diagnostics, tables and figures
python models/run_few_shot_lora_v2.py --datasets CAMELS-IND CAMELS-AUS CAMELS-BR --fractions 0.25 --n_basins 30
python models/run_lstm_rainfall_reference.py --device cpu && python analysis/rainfall_ceiling_v3.py
python analysis/prospective_screening.py && python analysis/rainfall_ceiling_references.py
python analysis/lead_time_test.py && python analysis/bias_correction_test.py && python analysis/table1_extras.py
python analysis/spatial_block_bootstrap.py && python analysis/descriptor_model_and_policy.py
python models/run_timesfm_stride1.py && python analysis/stride1_check.py     # every-day re-score (GPU, ~11 min)
python analysis/day_block_bootstrap.py    # day-sampling uncertainty (block bootstrap over days) + BH-corrected sign tests
python analysis/review4_joint_bootstrap.py   # calendar-SYNCHRONISED day blocks per archive (+ 10-deg cells): win-rate, median dNSE and pooled PSS ranges
python analysis/weekday_check.py          # the seventh-day offsets are weekdays: shared-date sampling, not a weekly cycle
python analysis/review4_rain_ablation.py  # rainfall-correction ablation on the 1,230 precipitation basins (CPU, minutes)
python analysis/lead_time_test.py --store && python analysis/review4_lead_references.py   # climatology / direct-AR references at leads 1/3/7 (store = GPU ~5 min; refs CPU ~10 min; needs the raw CAMELS-BR zip for its dates)
python analysis/verify_camels_br.py       # CAMELS-BR processed series == raw ANA files row for row; recovers their dates (needs the raw zip)
python analysis/gap_free_subset.py        # headline statistics on the 3,405 basins with calendar-complete contexts
python analysis/review4_populations.py    # four-population robustness table, archive-weighted estimates, thresholded wins, complete-case AR(2) (CSV inputs only)
python models/run_context_sweep.py        # TimesFM context 90/180/365/512 d on identical targets, all archives (GPU)
python models/run_chronos_stride1_subset.py && python analysis/chronos_stride1_subset_check.py   # Chronos every day, 600-basin stratified subset (GPU, ~7 h)
python analysis/chronos_stride1_subset_seed2_check.py   # compares the unseeded 2026-11-21 draw with an independent --seed 2 draw (chronos_stride1_subset_seed2.csv)
python analysis/review4_recession_baseline.py   # exponential / nonlinear recession and hybrid references on identical every-day targets (CPU)
python analysis/review5_recession_blend.py   # TimesFM averaged with persistence / recession references on the same targets (CPU)
python models/run_timesfm_stride1_scaled.py  # TimesFM every day with a unit-free context normalisation (GPU, ~17 min)
python analysis/review6_timesfm_scaled.py    # native-unit vs unit-free TimesFM run (CPU)
python analysis/review6_blend_controls.py    # foundation-model-free blend controls (CPU, ~10 min)
python analysis/review6_regimes.py           # memory gradient within regime groups (CPU)
python models/review4_scale_check.py           # f(cQ) = c f(Q) check of both pipelines, 10 (TimesFM) / 3 (Chronos) basins per archive (GPU, minutes)
python analysis/review4_prospective_predictors.py && python analysis/review4_policies.py   # prospective predictors beyond rho_1; policies with regret + continuous blend (CPU, minutes; needs the stride-1 npz)
python models/run_attribute_ablation.py
python analysis/physical_diagnostics.py && python analysis/normalise_tail_rmse.py
python evaluation/assemble_table4_l5s7.py
python analysis/regenerate_l5s7_figures.py && python analysis/figure_zero_shot_overview.py
```

Every number in the manuscript traces to a file listed in `results/MANIFEST_LIVE_INPUTS.md`.

## Configuration

| Parameter | Value |
|---|---|
| Evaluation window / stride | most recent 5 years per basin / 7 days (all models) |
| Context / horizon | 512 days / 1 day |
| TimesFM | `google/timesfm-1.0-200m-pytorch` |
| Chronos | `amazon/chronos-t5-large`, 20 sampled trajectories per forecast (50 for reliability diagrams) |
| PatchTST | `ibm/patchtst-etth1-forecast` |
| AR(p) | intercept + p lags, OLS on each 512-day context, p ∈ {1, 2, 5} |
| LoRA (pilot) | rank 8, α 16, dropout 0.05, q/v; AdamW 1e-4, 5 epochs; first 25 % of the pre-test record; 30 basins per archive; 20-sample scoring |
| Rainfall-reference LSTMs | 365-day lookback, 128 hidden, per-basin z-score; discharge only / + forcings to t−1 / + forcings to t |

## Citation

```bibtex
@article{zhu2026hydrograph_memory,
  title   = {Yesterday's flow is hard to beat: a foundation model improves next-day streamflow forecasts
             mainly where rivers forget quickly, and forecast-day rainfall bounds what remains},
  author  = {Zhu, Yue and Liu, Qingyang},
  journal = {Environmental Research Letters},
  year    = {2026},
  note    = {submitted}
}
```

## License

MIT — see [LICENSE](LICENSE).
