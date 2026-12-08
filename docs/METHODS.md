# Methods

## Forecasting task

**One-year-ahead hindcast.** Train on 2001–2015, test on 2016–2019 (4,660 rows). Model parameters,
encodings and fills are fixed at 2015. For test year *t*, history features use observed yields up to
*t−1*. Year 2000 is used only to build history.

Variants that are also reported:

- **Fixed origin:** history frozen at 2015 (1–4 years ahead) → R² 0.693.
- **Rolling retraining:** retrain every year and predict the next.
- **Leave-one-year-out (2002–2019):** the held-out year is hidden from *every* history feature → mean R² 0.752.
- **Early season:** pre-season, at sowing, 1–3 months after sowing.
- **Spatial:** held-out states and districts, with and without their own yield records.

## Features (36)

| Group | Features |
|---|---|
| Year & area | Year, area, log area |
| Soil & irrigation | Soil pH, irrigation coverage, imputation flag |
| Climate (season-specific, daily ERA5) | Mean/max/min temperature, rainfall, VPD, GDD (crop base 5/10/15 °C), SPI-3 (gamma fitted on training years), dry days, heat days > 35 °C and > 40 °C |
| Engineered | Rainfall², VPD × dry days, diurnal range, GDD × peak NDVI, SPI-3 × irrigation fraction, heat days × rainfed fraction |
| Satellite (MODIS) | NDVI mean, peak, minimum, range |
| Yield history (past only) | Lag 1, lag 2 (same season, exact years), past mean, 3-year mean, trend extrapolation, count |
| Encodings (past only) | State, district, crop, season |

Candidate blocks tested and **rejected** by cross-validation: monthly rainfall/Tmax profiles, killing
degree days, departures from the district's own normal, state-level weather shocks, north-east-monsoon
rainfall, extra history terms, no-Year, recency weighting, and down-weighting copied labels.

## Two-stage design

1. **Stage 1:** a per-crop ridge regression of yield on the past-only history signals.
2. **Stage 2:** learners predict the remaining **anomaly**. Prediction = stage 1 + stage 2.

It was selected because it beat a simple-mean baseline on CV (RMSE 0.723 vs 0.735).

## Models and tuning

| Model | Tuning |
|---|---|
| Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost | Optuna TPE, 100 trials each |
| MLP (scikit-learn) | 30 trials |
| Ridge | 20 trials |
| GRU + MLP + entity embeddings (PyTorch, RTX 5070) | 30 trials; early stopping on an inner year |
| Voting, weighted (NNLS) and stacking (ridge) ensembles | Cross-fitted by year |

The objective is pooled rolling-CV RMSE. Final models average 5 seeds (boosters) or 3 seeds (others).
The champion is the lowest CV RMSE. The test set is used **once**.

## Statistics

- **District-cluster bootstrap** (1,000 resamples) for confidence intervals.
- **Paired cluster-bootstrap tests** with Holm correction.
- **Split-conformal 90%/95% intervals**, scaled by each unit's past yield spread, calibrated per crop on cross-fitted out-of-fold residuals.

## Climate scenarios (stylised, not downscaled CMIP6)

- By 2040, from the 2015–2019 climate: **SSP2-4.5-like** +1.1 °C, +5% rain, +15% dry days; **SSP5-8.5-like** +1.9 °C, +9% rain, +33% dry days.
- Tmax and Tmin shift by 1.15× and 0.85× the mean warming. Heat days, GDD, VPD and degree days are **re-counted from daily ERA5**.
- SPI-3 follows rainfall through the empirical within-unit slope. NDVI is held at baseline, with an NDVI-decline sensitivity reported separately.
- History and technology are held at 2020. Climate effect = prediction(scenario) − prediction(no change).
