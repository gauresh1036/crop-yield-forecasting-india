# Leakage audit: how we found and fixed our own inflated score

Our first six-state pipeline (Phase E, September 2026) reported **test R² = 0.7353**. In December 2026 we
audited it line by line. Several issues had inflated that number or made the evaluation weaker than it
looked. This page lists each one, what it did, how it was fixed, and which test now guards against it.

## The headline effect

| Same XGBoost model, evaluated as… | R² |
|---|---|
| Random 5-fold split + same-year lag leak + in-sample encodings (common in published papers) | **0.856** |
| Random 5-fold split, corrected features | 0.815 |
| Out-of-time test 2016–2019 + same-year lag leak (our original protocol) | 0.740 |
| **Out-of-time test 2016–2019, corrected (this repo)** | **0.726** |

Same data, same model, same hyperparameters. Only the evaluation changes, and the score moves by 0.13.
This explains why many district-level yield papers report R² above 0.9 (see [`results/v21_inflation_analysis.csv`](../results/v21_inflation_analysis.csv)).

![Score inflation](../figures/v21_inflation_analysis.png)

## Issues found and fixed

| # | Issue | Effect | Fix | Guarded by |
|---|---|---|---|---|
| 1 | **Same-year lag leak.** "Last year's yield" was grouped by district and crop, not season. For 29.8% of rows (1,578 test rows) it was actually the *same year's* yield from another season, sometimes one harvested later. | Test R² inflated by **0.020** (0.7349 → 0.7145 when fixed) | Lags per production unit (state, district, crop, season) at exactly *t−1* and *t−2* | `test_lag1_is_exactly_previous_year_same_unit`, `test_original_same_year_lag_bug_is_gone` |
| 2 | **District-blocked "time-series" CV.** `TimeSeriesSplit` ran on rows sorted by district, so folds were blocks of districts spanning all years. | CV R² of **0.83** was optimistic | Rolling-origin CV **by year**: validate on 2011…2015, train on all earlier years | `test_encoding_pool_stops_at_last_training_year` |
| 3 | **In-sample target encoding.** District/state means included each row's own yield. | Optimistic CV; train/serve skew | Past-only encodings: a row in year *t* sees only years < *t*, recomputed inside every fold | `test_target_encoding_never_sees_its_own_or_future_years` |
| 4 | **Annual temperatures repeated in every season** for Karnataka and Maharashtra (~49% of rows). GDD and VPD were therefore not season-specific. | Wrong climate signal for half the data | Season-specific Tmax/Tmin/Tmean, GDD and VPD rebuilt from **daily ERA5** for all six states | `test_climate_is_season_specific` |
| 5 | Monthly temperature files held **monthly extremes**, not mean daily values. | Biased temperature features | Rebuilt from daily means | — |
| 6 | **Heat × irrigation used irrigation as 0–100** instead of a fraction. | The feature did not mean what the paper said | Irrigation fraction (0–1) | — |
| 7 | **Look-ahead in covariates.** SPI-3 gamma fits used 2000–2020; irrigation gaps were filled with medians that included future years. | Small future-information leak | SPI-3 fitted on training years only; irrigation gaps filled from past years only, with a flag | `test_baseline_fill_is_past_only` |
| 8 | Vijayapura's heat days came from a **different district** (Vijayanagara). | Wrong heat values for 138 rows | Correct district matching with an alias table | — |
| 9 | **Ensemble weights scored on the predictions they were fitted on**; the champion was effectively compared on the test set. | Optimistic ensemble scores | Ensembles cross-fitted by year; champion chosen on CV only, test used once | `test_champion_was_chosen_on_cross_validation_not_test` |
| 10 | **Climate projections** applied ~33% more warming than documented, pushed SPI-3 towards drought while raising rainfall, and averaged per-district percentages. | Wheat losses of −15% to −21% that do not survive correction | Documented warming, daily re-counted heat days, SPI consistent with rainfall, ratio-of-means percentages | — |

## The honest result

| | Old (leaky) | Corrected |
|---|---|---|
| Test R² (CV champion) | 0.735 | **0.704** (Random Forest) |
| Best test R² | — | **0.761** (GRU + embeddings, GPU) |
| CV R² | 0.832 (inflated) | 0.765 |
| Excluding the record 2016 Tamil Nadu drought | — | 0.781 – 0.816 |
| Leave-one-year-out (history masked) | — | 0.752 |

The corrected deep network beats the old leaky score honestly.

## Lessons for practitioners

1. Build lags per **season**, at an exact year offset.
2. Never use **random row splits** for forecasting.
3. Compute target encodings **past-only, inside every fold**.
4. Standardise and impute covariates from **past data only** (SPI, irrigation).
5. Choose the model on **validation**, and use the test set **once**.
