"""
Quickstart: load the trained model and forecast district yields, with and without a climate shift.

Run from the repository root:
    python examples/quickstart.py
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from v2_common import predict_bundle  # noqa: E402

# 1. The trained bundle (Random Forest = cross-validation champion, plus XGBoost), trained on 2001-2019
bundle = joblib.load(ROOT / "models" / "v21_champion_train2001_2019.joblib")
print(f"Model: {bundle['label']}  |  {len(bundle['features'])} features  |  pipeline {bundle['tag']}")

# 2. Each production unit's "today": mean 2015-2019 conditions + yield history up to 2019
units = pd.read_csv(ROOT / "data" / "processed" / "dashboard_unit_profiles.csv")
pick = units[(units["State"] == "Punjab") & (units["Crop"] == "Wheat")].head(5).copy()

# 3. Forecast for 2020 conditions
pick["Forecast_RF"] = predict_bundle(bundle, pick)
xgb = {**bundle, "models": {"xgboost": bundle["xgboost"]}, "ensemble": None, "champion": "xgboost"}
pick["Forecast_XGB"] = predict_bundle(xgb, pick)
print("\nOne-year-ahead forecasts (t/ha):")
print(pick[["District", "Season", "Baseline_Yield", "Forecast_RF", "Forecast_XGB"]].round(3).to_string(index=False))

# 4. Climate what-if: the same scenario function the dashboard uses (+1.9 C, +9% rain, +33% dry days)
from dashboard.app import S, scenario, startup  # noqa: E402

startup()
row = pick.iloc[[0]].reset_index(drop=True)
today = predict_bundle(bundle, scenario(row))[0]
hot = predict_bundle(bundle, scenario(row, dT=1.9, rain_pct=9, dry_pct=33))[0]
print(f"\n{row['District'][0]} wheat: today {today:.3f} t/ha -> SSP5-8.5-like 2040 {hot:.3f} t/ha "
      f"(climate effect {hot - today:+.3f} t/ha)")
