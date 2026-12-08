<div align="center">

# 🌾 Crop Yield Forecasting for India: A Leakage-Audited Benchmark

**How much do multi-source data and machine learning *really* add to district-level crop yield forecasts?**

[![tests](https://github.com/gauresh1036/crop-yield-forecasting-india/actions/workflows/tests.yml/badge.svg)](https://github.com/gauresh1036/crop-yield-forecasting-india/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-189fdd.svg?style=flat)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20GPU-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-dashboard-009688.svg?style=flat&logo=fastapi&logoColor=white)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**20,249 records · 185 districts · 6 states · 6 crops · 2000–2019**

<img src="docs/images/dashboard_hero.png" width="900" alt="AgriVision v2 dashboard">

</div>

---

## ✨ Highlights

| | |
|---|---|
| 🔍 **Leakage audit** | We audited our own earlier pipeline and found that it inflated its score. On the same model, common evaluation shortcuts raise R² from **0.726 to 0.856**. |
| 🧪 **Honest benchmark** | 10 learners, 3 cross-fitted ensembles and 5 naive baselines. Strict out-of-time test, champion chosen on cross-validation, test used once. |
| 🧠 **Deep learning on GPU** | A GRU over monthly weather with district and crop embeddings reaches **test R² 0.761**, significantly above the tree models (p < 0.001). |
| 🌦 **Extreme-event stress test** | The record 2016 Tamil Nadu monsoon failure is 3.4% of test rows but 28% of the error. Excluding it, R² reaches **0.78–0.82**. |
| 📏 **Calibrated uncertainty** | Split-conformal 90% intervals cover **91.7%** of test cases. |
| 🛰 **Multi-source fusion** | Without yield history, climate + soil/irrigation + NDVI raise R² from **0.22 to 0.67** (p < 0.001). |
| 🖥 **Interactive dashboard** | Climate what-if simulator with real SHAP explanations, 90% intervals and 2040 scenarios. |
| ✅ **25 automated tests** | Leakage guarantees, reproducible published scores, model and dashboard checks, run in CI. |

---

## 📊 Results (test years 2016–2019, n = 4,660)

| Model | CV R² | **Test R²** | RMSE (t/ha) | Excl. TN 2016 | Skill vs 3-yr avg |
|---|:---:|:---:|:---:|:---:|:---:|
| 🧠 **GRU + MLP + embeddings** (PyTorch, GPU) | 0.762 | **0.761** | **0.764** | **0.816** | **+21.5%** |
| MLP + embeddings (no GRU) | 0.763 | 0.758 | 0.769 | 0.823 | +20.4% |
| XGBoost | 0.757 | 0.724 | 0.821 | 0.801 | +9.4% |
| Voting ensemble (XGB + LGBM + CatBoost) | 0.763 | 0.720 | 0.828 | – | +7.8% |
| LightGBM | 0.761 | 0.719 | 0.829 | – | +7.7% |
| CatBoost | 0.763 | 0.710 | 0.842 | – | +4.6% |
| ⭐ Random Forest (*CV champion*) | **0.765** | 0.704 | 0.850 | 0.781 | +2.8% |
| *Naive: 3-year moving average* | 0.748 | 0.696 | 0.862 | 0.779 | 0 |
| *Naive: last year's yield* | 0.694 | 0.561 | 1.036 | – | −44.2% |

Full table: [`results/v21_test_results.csv`](results/v21_test_results.csv) · deep learning: [`results/v21_deep_learning.csv`](results/v21_deep_learning.csv)

**More results:** leave-one-year-out R² **0.752** · wheat **0.86–0.88** · rice **0.66–0.74** · 2018 **0.84–0.87** · district-cluster 95% CI for the deep network **[0.736, 0.783]**

<p align="center">
  <img src="figures/v21_model_comparison.png" width="48%" alt="Model comparison">
  <img src="figures/v21_actual_vs_predicted.png" width="48%" alt="Actual vs predicted">
</p>

---

## 🔍 The leakage audit

Our first six-state pipeline reported **R² = 0.735**. An audit found that it was partly inflated:

- "Last year's yield" was grouped by district and crop, **not season**, so 29.8% of lags were the *same year's* yield from another season (**+0.020 R²**).
- The "time-series" cross-validation was really **blocked by district**, so CV R² 0.83 was optimistic.
- Target encodings were **in-sample**; Karnataka and Maharashtra carried **annual temperatures in every season**.
- The climate scenarios applied **33% more warming** than documented.

Every issue is fixed, and each fix is guarded by an automated test. Full write-up: **[docs/LEAKAGE_AUDIT.md](docs/LEAKAGE_AUDIT.md)**.

<p align="center"><img src="figures/v21_inflation_analysis.png" width="70%" alt="Score inflation"></p>

---

## 🖥 AgriVision v2 dashboard

```bash
python -m uvicorn dashboard.app:app --port 8000      # then open http://localhost:8000
```

| Climate what-if simulator | Key findings |
|:---:|:---:|
| <img src="docs/images/dashboard_simulator.png" width="440"> | <img src="docs/images/dashboard_findings.png" width="440"> |
| **Climate scenarios to 2040** | **Honest benchmark** |
| <img src="docs/images/dashboard_scenarios.png" width="440"> | <img src="docs/images/dashboard_leaderboard.png" width="440"> |

- Pick any of **1,414** district × crop × season units, then shift temperature, rainfall, dry days and irrigation.
- Warming **re-counts heat days, degree days, GDD and VPD from daily ERA5**, the same method as the paper's scenarios.
- You get the climate-only effect from two models, a **90% conformal interval** and a **SHAP breakdown** of what moved the prediction.
- Presets: *Today*, *SSP2-4.5-like 2040*, *SSP5-8.5-like 2040*, *Drought year*.
- Shareable links: `/?state=Tamil%20Nadu&district=COIMBATORE&crop=Maize&t=1.9&r=9&d=33`

---

## 🚀 Quickstart

```bash
git clone https://github.com/gauresh1036/crop-yield-forecasting-india.git
cd crop-yield-forecasting-india
pip install -r requirements.txt

python -m pytest                    # 25 tests: leakage, reproducibility, model, dashboard
python examples/quickstart.py       # forecast district yields + a climate what-if
python -m uvicorn dashboard.app:app # interactive dashboard
```

```python
import joblib, sys
sys.path.insert(0, "src")
from v2_common import predict_bundle

bundle = joblib.load("models/v21_champion_train2001_2019.joblib")
yhat = predict_bundle(bundle, frame)   # frame: rows with the feature columns
```

### Reproduce the full study

```bash
python src/run_v2_pipeline.py        # design selection -> Optuna tuning (~700 trials) -> experiments -> projections
python src/v2_deep_learning.py 30    # GRU + embeddings (PyTorch, CUDA recommended)
python src/v2_novelty_extras.py      # inflation analysis, anomaly R², skill map
python src/v2_status.py              # progress report while the pipeline runs
```

---

## 🧭 How it works

```mermaid
flowchart LR
    A[DES yields<br/>& area] --> F
    B[ERA5 daily T<br/>monthly rain] --> F
    C[MODIS NDVI<br/>soil · irrigation] --> F
    F[Past-only features<br/>season lags · history<br/>GDD · VPD · SPI-3 · heat<br/>past-only encodings] --> L[Stage 1<br/>linear history<br/>baseline per crop]
    L --> G[Stage 2<br/>learners on anomaly<br/>RF · XGB · LGBM · CatBoost · GRU]
    G --> V[Year-wise CV<br/>selection · ensembles<br/>conformal intervals]
    V --> O[Test 2016–19 · LOYO<br/>spatial · SHAP<br/>scenarios · dashboard]
```

- **Task:** one-year-ahead forecast. Train 2001–2015, test 2016–2019; history uses yields up to *t−1* only.
- **Validation:** rolling-origin CV by year (2011–2015); every encoding and fill is recomputed inside each fold from earlier years.
- **Design selection:** feature blocks are kept only if they lower CV error. Monthly profiles, degree days, regional shocks and monsoon rain were all **rejected**.
- **Statistics:** district-cluster bootstrap, paired tests with Holm correction, split-conformal intervals.

Details: **[docs/METHODS.md](docs/METHODS.md)**.

---

## 🔬 What drives the forecasts

<p align="center">
  <img src="figures/v21_shap_beeswarm.png" width="48%" alt="SHAP">
  <img src="figures/v21_ablation.png" width="48%" alt="Ablation">
</p>

- **Yield history and location set the level**; weather explains part of the year-to-year change.
- Anomaly R²: GRU **0.27**, XGBoost **0.16**, 3-year average **0.07**.
- Grouped mean |SHAP| (t/ha): yield history 0.231, location/crop 0.178, climate 0.155, soil and irrigation 0.096, NDVI 0.065.

<p align="center">
  <img src="figures/v21_forecast_timing.png" width="48%" alt="Forecast lead time">
  <img src="figures/v21_skill_map_crop_state.png" width="48%" alt="Skill map">
</p>

A **pre-season** forecast already reaches R² 0.70, against 0.72 at the end of the season. The skill map shows where machine learning beats the 3-year average.

---

## 🌍 Climate scenarios to 2040

<p align="center"><img src="figures/v21_cmip6_projections_by_crop.png" width="85%" alt="Scenario trajectories"></p>

- Stylised IPCC AR6-informed warming (**not** downscaled CMIP6): +1.1 °C and +1.9 °C by 2040.
- Climate-only losses are small, up to 2–3%, and largest in Maharashtra and Tamil Nadu.
- Districts under 30% irrigation lose about **3×** more than districts above 60%.
- Cotton and jowar are not interpreted, because their test skill is low.

---

## 📁 Repository structure

```text
├── src/                    # v2.1 pipeline (leakage-safe)
│   ├── v2_common.py        #   features, past-only encodings, two-stage baseline, prediction helpers
│   ├── v2_climate_build.py #   season-specific climate from daily/monthly ERA5
│   ├── v2_design_select.py #   automatic feature/option selection on CV
│   ├── v2_tune.py          #   Optuna tuning (rolling-origin CV)
│   ├── v2_experiments.py   #   benchmark, ensembles, LOYO, spatial, ablation, conformal, SHAP
│   ├── v2_deep_learning.py #   GRU + embeddings (PyTorch)
│   ├── v2_projections.py   #   climate scenarios
│   └── run_v2_pipeline.py  #   resumable orchestrator
├── dashboard/              # AgriVision v2 (FastAPI + Chart.js)
├── data/processed/         # model-ready dataset + rebuilt climate features
├── models/                 # trained bundle (Random Forest + XGBoost, 2001–2019)
├── results/                # every result table and row-level test predictions
├── figures/                # publication figures
├── tests/                  # 25 pytest tests
├── examples/               # quickstart
├── configs/                # tuned hyperparameters and selected design
├── docs/                   # leakage audit, methods, timeline, screenshots
└── archive/                # earlier pipelines (Stage 1, Phases A–E), kept for history
```

---

## 🗓 Project timeline

| When | Milestone | Test R² |
|---|---|:---:|
| Jul 2026 | First XGBoost model, 2 states | 0.6405 |
| Aug 2026 | Phase A data cleanup | 0.6601 |
| Sep 2026 | 6 states, 6 crops, agronomic features, Optuna, dashboard | 0.7353 *(inflated)* |
| Dec 2026 | Leakage audit: same model with the leak fixed | 0.7145 |
| Dec 2026 | v2.1 pipeline: Random Forest / XGBoost | 0.704 / 0.724 |
| Dec 2026 | Deep learning on GPU (GRU + embeddings) | **0.761** |

Full history: **[docs/PROJECT_TIMELINE.md](docs/PROJECT_TIMELINE.md)**

---

## ⚠️ Limitations

- There is one four-year test window, and the 2016 drought dominates its error.
- Data are district aggregates with some label noise (copied state averages, rounded yields).
- NDVI is seasonal, not monthly. Scenarios are stylised, not bias-corrected CMIP6.
- Accuracy relies on yield history; models do not transfer to a new state without records.
- Cotton and jowar are poorly predicted.

---

## 📚 Citation

```bibtex
@misc{gauresh2026cropyield,
  title  = {How Much Do Multi-Source Data and Machine Learning Really Add? A Leakage-Audited
            Benchmark for District-Level Crop Yield Forecasting in India},
  author = {Gauresh N and Amudhan SS and Hari Haran V and Madhu Shree KM and Sania S and
            Avantika G and Anbazhagan, M.},
  year   = {2026},
  note   = {Department of Computer Science and Engineering, Amrita Vishwa Vidyapeetham, Coimbatore},
  url    = {https://github.com/gauresh1036/crop-yield-forecasting-india}
}
```

## 👥 Authors

**Gauresh N**, **Amudhan SS**, **Hari Haran V**, **Madhu Shree KM**, **Sania S** and **Avantika G**.
Supervised by **Dr. M. Anbazhagan**, Department of Computer Science and Engineering, Amrita Vishwa Vidyapeetham, Coimbatore.

## 🙏 Acknowledgements

- **Data:** Directorate of Economics and Statistics (Govt. of India), ECMWF / Copernicus (ERA5; *contains modified Copernicus Climate Change Service information*), NASA (MODIS).
- **Libraries:** XGBoost, LightGBM, CatBoost, scikit-learn, Optuna, SHAP, PyTorch, FastAPI, Chart.js.

## 📄 License

[MIT](LICENSE)
