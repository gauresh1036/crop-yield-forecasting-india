# Results

Every table here is produced by the scripts in [`src/`](../src). Test = held-out years 2016–2019; CV = rolling-origin 2011–2015.

| File | What it contains |
|---|---|
| `v21_test_results.csv` | All models and naive baselines on the test set: R², RMSE, MAE, MAPE, skill vs 3-year average, CV R² |
| `v21_cv_results.csv` | Rolling-CV leaderboard used to choose the champion |
| `v21_deep_learning.csv` | GRU + embeddings and MLP + embeddings (GPU) |
| `v21_headline_scores.csv` | Headline scores with and without Tamil Nadu 2016, and anomaly R² |
| `v21_summary.json` | Champion, CV and test metrics, bootstrap CIs, conformal coverage, ensemble weights |
| `v21_significance_tests.csv` | Paired district-cluster bootstrap tests (Holm-corrected) |
| `v21_inflation_analysis.csv` | Score inflation under common evaluation shortcuts |
| `v21_protocol_sensitivity.csv` | Old (leaky) protocol versus corrected versions |
| `v21_per_crop.csv`, `v21_per_state.csv`, `v21_per_year.csv`, `v21_per_crop_state.csv`, `v21_per_crop_season.csv` | Breakdowns, each next to the 3-year moving average |
| `v21_rolling_origin.csv`, `v21_loyo.csv` | Rolling retraining and leave-one-year-out |
| `v21_ablation.csv`, `v21_ablation_significance.csv` | Data-source ablation, with and without yield history, plus significance |
| `v21_forecast_timing.csv` | Pre-season to end-of-season skill |
| `v21_spatial.csv` | Held-out states and districts (own records vs cold start) |
| `v21_shap_*.csv` | SHAP global, by family, by crop and by state |
| `v21_cmip6_*.csv` | Climate-scenario projections (unit level, by crop, by state, by irrigation band) |
| `v21_test_predictions.csv`, `v21_dl_*_test_predictions.csv` | Row-level test predictions (reproduce every score) |
| `v21_error_worst_units.csv` | Worst-predicted districts |
| `design_study*.json`, `design_selection.csv` | Design experiments on CV, including the lag-bug diagnostic |
| `phase_e_results_original.csv` | The original (leaky) Phase E leaderboard, for comparison |
