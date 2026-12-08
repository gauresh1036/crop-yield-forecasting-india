# Project timeline

The project ran from July to December 2026. Each stage below lists what changed and the score it reached.
Scores from different datasets are not directly comparable: the dataset grew from 2 to 6 states.

| When | Stage | What happened | Result |
|---|---|---|---|
| Early Jul 2026 | **Stage 0 – first dataset** | Merged crop statistics with climate, soil, NDVI and rainfall for Karnataka and Maharashtra (4 crops, 65 districts) | 7,091 rows |
| 17 Jul 2026 | **Stage 1 – first models** | Global XGBoost, per-crop models, a "Global 2.0" stacking ensemble ([`archive/stage1_early_models`](../archive/stage1_early_models)) | Best test R² **0.6405** |
| 22 Aug 2026 | Reviewer feedback | Work judged not yet publishable: static fertiliser data, raw weather only, 2 states, no projections, no explainability | Action plan |
| 28 Aug 2026 | **Phase A – data cleanup** | 10 controlled experiments: removed static NPK/OC/EC, outliers and zero yields; tested detrending and VPD | R² **0.6601** |
| 15–16 Sep 2026 | **Phase B – agronomic features** | GDD, VPD, SPI-3, heat-stress days, dry days, NDVI phenology, irrigation | 8 new features |
| 15–16 Sep 2026 | **Phase C – expansion** | 6 states, 6 crops, 185 districts | 20,249 rows |
| 17 Sep 2026 | **Phase E – modelling** | 5 learners × 100 Optuna trials, 3 ensembles, SHAP, ablation ([`archive/phase_a_to_e`](../archive/phase_a_to_e)) | Reported R² 0.7353 (*later found inflated*) |
| 17–18 Sep 2026 | Phase D / F | Climate projections to 2040; first AgriVision dashboard | — |
| 9 Oct 2026 | Reports | Faculty report rewritten without code; model-details dossier | — |
| 7 Dec 2026 | **Leakage audit** | Found the same-year lag leak, district-blocked CV, in-sample encodings, annual temperatures and more ([LEAKAGE_AUDIT.md](LEAKAGE_AUDIT.md)) | Honest baseline **0.7145** |
| 7 Dec 2026 | **v2.1 pipeline** | Rebuilt climate from daily ERA5; past-only encodings; two-stage linear + boosting design; automatic design selection; ~700 Optuna trials; full experiment suite | RF (CV champion) **0.704**, XGBoost **0.724** |
| 8 Dec 2026 | **Deep learning** | GRU over monthly weather + MLP with district/crop embeddings, trained on an RTX 5070 GPU | Test R² **0.761** |
| 8 Dec 2026 | Paper, dashboard v2, repository | Inflation analysis, paper draft, dashboard on the corrected model, tests and CI | — |

## Score progression

```text
0.6405  Stage 1   first XGBoost, 2 states
0.6601  Phase A   cleaned data, 2 states
0.7353  Phase E   6 states  (inflated by leakage)
0.7145  audit     same model, leak fixed
0.7042  v2.1      Random Forest, chosen on cross-validation
0.7244  v2.1      XGBoost
0.7610  v2.1      GRU + embeddings (deep learning, GPU)
```
