"""
Phase A: Dataset Improvement - Controlled Experiment Pipeline
=============================================================
Runs incremental experiments, each building on the previous one,
and records R2/RMSE/MAE after every meaningful change.

Experiments:
  0: Baseline (current dataset, no changes)
  1: Remove NPK
  2: + Remove Soil Type
  3a: + Remove EC only
  3b: + Remove OC only  
  3c: + Remove EC + OC
  3d: Keep pH + OC only (remove EC)
  4: + Clean outliers + zero-yield rows
  5: + Add VPD
  6a: + Detrended yield
  6b: Without detrending (for comparison)
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from numpy.polynomial import polynomial as P
import warnings
import json
import os
warnings.filterwarnings('ignore')

# -- Configuration -------------------------------------------------
RAW_FILE = 'd:/Crop_Yield_ML/Work/Merged_Crop_Climate_Soil_NDVI_Rainfall_Dataset_Converted.xlsx'
OUTPUT_DIR = 'd:/Crop_Yield_ML/Work'
TARGET_COL = 'Yield (per Unit Area)'

# Columns to always remove (leakage/metadata)
ALWAYS_DROP = ['Production', 'Area Unit', 'Production Unit']

# Categorical columns for one-hot encoding
CAT_COLS = ['State', 'District', 'Season', 'Crop', 'Soil Type']

# XGBoost best hyperparameters from your previous tuning
BEST_PARAMS = {
    'n_estimators': 300,
    'max_depth': 7,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.6,
    'min_child_weight': 7,
    'gamma': 0,
    'reg_alpha': 1,
    'reg_lambda': 1,
    'random_state': 42,
}

# -- Results storage -----------------------------------------------
results = []

def record_result(exp_name, y_true, y_pred, n_features, n_samples):
    """Evaluate and store experiment results."""
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    result = {
        'Experiment': exp_name,
        'R2': round(r2, 4),
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'Features': n_features,
        'Train+Test Samples': n_samples,
    }
    results.append(result)
    print(f"\n{'='*60}")
    print(f"  {exp_name}")
    print(f"{'='*60}")
    print(f"  R2:       {r2:.4f}")
    print(f"  RMSE:     {rmse:.4f}")
    print(f"  MAE:      {mae:.4f}")
    print(f"  Features: {n_features}")
    print(f"  Samples:  {n_samples}")
    print(f"{'='*60}")
    return result


def train_and_evaluate(df, exp_name, target_col=TARGET_COL, cat_cols_to_encode=None):
    """
    Standard train/test pipeline:
    1. Chronological split (2000-2015 train, 2016-2019 test)
    2. One-hot encode categoricals
    3. Train XGBoost with fixed hyperparameters
    4. Evaluate on test set
    """
    df = df.copy()
    
    # Ensure Year is numeric
    df['Year'] = pd.to_numeric(df['Year'])
    
    # Chronological split
    train_df = df[(df['Year'] >= 2000) & (df['Year'] <= 2015)].copy()
    test_df = df[(df['Year'] >= 2016) & (df['Year'] <= 2019)].copy()
    
    # Determine which categorical columns to encode
    if cat_cols_to_encode is None:
        cat_cols_to_encode = [c for c in CAT_COLS if c in df.columns]
    else:
        cat_cols_to_encode = [c for c in cat_cols_to_encode if c in df.columns]
    
    # One-hot encode
    train_df = pd.get_dummies(train_df, columns=cat_cols_to_encode, drop_first=False)
    test_df = pd.get_dummies(test_df, columns=cat_cols_to_encode, drop_first=False)
    
    # Align columns (test may have different dummies)
    train_cols = set(train_df.columns)
    test_cols = set(test_df.columns)
    
    # Add missing columns with 0
    for col in train_cols - test_cols:
        if col != target_col:
            test_df[col] = 0
    for col in test_cols - train_cols:
        if col != target_col:
            train_df[col] = 0
    
    # Sort columns to ensure same order
    feature_cols = sorted([c for c in train_df.columns if c != target_col])
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    # Train XGBoost
    model = xgb.XGBRegressor(**BEST_PARAMS)
    model.fit(X_train, y_train, verbose=False)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Record
    n_features = len(feature_cols)
    n_samples = len(train_df) + len(test_df)
    return record_result(exp_name, y_test, y_pred, n_features, n_samples)


# -- Load raw data -------------------------------------------------
print("Loading raw dataset...")
raw_df = pd.read_excel(RAW_FILE)
print(f"Raw dataset shape: {raw_df.shape}")

# Clean column names (temperature degree symbols)
col_rename = {}
for col in raw_df.columns:
    if 'tasmax' in col: col_rename[col] = 'tasmax'
    elif 'tasmin' in col: col_rename[col] = 'tasmin'
    elif 'tas' in col and 'Mean' in col: col_rename[col] = 'tas_mean'
raw_df.rename(columns=col_rename, inplace=True)

# Always drop leakage columns
raw_df.drop(columns=[c for c in ALWAYS_DROP if c in raw_df.columns], inplace=True, errors='ignore')


# ==============================================================
#  EXPERIMENT 0: BASELINE
# ==============================================================
print("\n\n" + "#"*60)
print("  EXPERIMENT 0: BASELINE (current dataset, no changes)")
print("#"*60)

df_exp0 = raw_df.copy()
train_and_evaluate(df_exp0, "Exp 0: Baseline")


# ==============================================================
#  EXPERIMENT 1: REMOVE NPK
# ==============================================================
print("\n\n" + "#"*60)
print("  EXPERIMENT 1: Remove NPK")
print("#"*60)

npk_cols = ['Nitrogen (kg/ha)', 'Phosphorus (kg/ha)', 'Potassium (kg/ha)']
df_exp1 = raw_df.drop(columns=npk_cols).copy()
train_and_evaluate(df_exp1, "Exp 1: Remove NPK")


# ==============================================================
#  EXPERIMENT 2: REMOVE NPK + SOIL TYPE
# ==============================================================
print("\n\n" + "#"*60)
print("  EXPERIMENT 2: Remove NPK + Soil Type")
print("#"*60)

df_exp2 = df_exp1.drop(columns=['Soil Type']).copy()
cat_cols_no_soil = [c for c in CAT_COLS if c != 'Soil Type']
train_and_evaluate(df_exp2, "Exp 2: Remove NPK + Soil Type", cat_cols_to_encode=cat_cols_no_soil)


# ==============================================================
#  EXPERIMENT 3: TEST EC/OC COMBINATIONS
# ==============================================================
print("\n\n" + "#"*60)
print("  EXPERIMENT 3: EC/OC Audit Experiments")
print("#"*60)

ec_col = 'Electrical Conductivity (dS/m)'
oc_col = 'Organic Carbon (%)'

# 3a: Remove EC only (keep OC + pH)
df_3a = df_exp2.drop(columns=[ec_col]).copy()
train_and_evaluate(df_3a, "Exp 3a: + Remove EC only", cat_cols_to_encode=cat_cols_no_soil)

# 3b: Remove OC only (keep EC + pH)
df_3b = df_exp2.drop(columns=[oc_col]).copy()
train_and_evaluate(df_3b, "Exp 3b: + Remove OC only", cat_cols_to_encode=cat_cols_no_soil)

# 3c: Remove both EC + OC (keep only pH)
df_3c = df_exp2.drop(columns=[ec_col, oc_col]).copy()
train_and_evaluate(df_3c, "Exp 3c: + Remove EC + OC (pH only)", cat_cols_to_encode=cat_cols_no_soil)

# 3d: Remove EC, keep OC + pH
# (same as 3a, already done)

# Determine best Exp 3 variant
exp3_results = [r for r in results if r['Experiment'].startswith('Exp 3')]
best_exp3 = max(exp3_results, key=lambda x: x['R2'])
print(f"\n>>> Best Exp 3 variant: {best_exp3['Experiment']} (R2 = {best_exp3['R2']})")

# Build the best Exp 3 dataframe for subsequent experiments
if best_exp3['Experiment'] == "Exp 3a: + Remove EC only":
    df_best3 = df_3a.copy()
    soil_decision = "Removed EC, kept OC + pH"
elif best_exp3['Experiment'] == "Exp 3b: + Remove OC only":
    df_best3 = df_3b.copy()
    soil_decision = "Removed OC, kept EC + pH"
elif best_exp3['Experiment'] == "Exp 3c: + Remove EC + OC (pH only)":
    df_best3 = df_3c.copy()
    soil_decision = "Removed EC + OC, kept pH only"
else:
    df_best3 = df_exp2.copy()
    soil_decision = "Kept all soil features"

print(f">>> Decision: {soil_decision}")


# ==============================================================
#  EXPERIMENT 4: CLEAN OUTLIERS + ZERO-YIELD ROWS
# ==============================================================
print("\n\n" + "#"*60)
print("  EXPERIMENT 4: Clean Outliers + Zero-Yield Rows")
print("#"*60)

df_exp4 = df_best3.copy()
n_before = len(df_exp4)

# Remove confirmed data errors (investigated in audit)
# PUNE Cotton 2019: yield=5.80 from 14 hectares - data error
# RAMANAGARA Maize 2016: yield=9.59, tiny area - data error
mask_pune_cotton = (
    (df_exp4['District'] == 'PUNE') & 
    (df_exp4['Crop'] == 'Cotton(lint)') & 
    (df_exp4['Year'] == 2019)
)
mask_ramanagara = (
    (df_exp4['District'] == 'RAMANAGARA') & 
    (df_exp4['Crop'] == 'Maize') & 
    (df_exp4['Year'] == 2016) &
    (df_exp4['Season'] == 'Summer')
)

# Remove zero-yield rows where Production = 0 (data errors, not crop failure on meaningful area)
# Keep rows with area > 1000 as potential genuine crop failures
mask_zero_small_area = (df_exp4[TARGET_COL] < 0.01) & (df_exp4['Area'] < 1000)
mask_zero_large_area = (df_exp4[TARGET_COL] < 0.01) & (df_exp4['Area'] >= 1000)

# Also remove SOLAPUR Maize 2001 (yield=0.0013, production=10 from 7800 ha - clearly wrong)
mask_solapur = (
    (df_exp4['District'] == 'SOLAPUR') & 
    (df_exp4['Crop'] == 'Maize') & 
    (df_exp4['Year'] == 2001)
)

rows_to_remove = mask_pune_cotton | mask_ramanagara | mask_zero_small_area | mask_solapur

print(f"Rows flagged for removal:")
print(f"  PUNE Cotton 2019 (data error):           {mask_pune_cotton.sum()}")
print(f"  RAMANAGARA Maize 2016 (data error):      {mask_ramanagara.sum()}")
print(f"  Zero-yield, small area < 1000 ha:        {mask_zero_small_area.sum()}")
print(f"  SOLAPUR Maize 2001 (production error):   {mask_solapur.sum()}")
print(f"  Zero-yield, large area >= 1000 ha (KEPT): {mask_zero_large_area.sum()}")

df_exp4 = df_exp4[~rows_to_remove].copy()
n_after = len(df_exp4)
print(f"  Total removed: {n_before - n_after} rows")
print(f"  Dataset: {n_before} -> {n_after} rows")

train_and_evaluate(df_exp4, "Exp 4: + Clean outliers/zeros", cat_cols_to_encode=cat_cols_no_soil)


# ==============================================================
#  EXPERIMENT 5: ADD VPD
# ==============================================================
print("\n\n" + "#"*60)
print("  EXPERIMENT 5: Add VPD Feature")
print("#"*60)

df_exp5 = df_exp4.copy()

# Compute Vapor Pressure Deficit from existing Tmax and Tmin
# Saturation vapor pressure (from Tmax)
es = 0.6108 * np.exp(17.27 * df_exp5['tasmax'] / (df_exp5['tasmax'] + 237.3))
# Actual vapor pressure (approximated from Tmin)
ea = 0.6108 * np.exp(17.27 * df_exp5['tasmin'] / (df_exp5['tasmin'] + 237.3))
# VPD = saturation - actual
df_exp5['VPD'] = es - ea

print(f"VPD computed from Tmax/Tmin")
print(f"  VPD range: {df_exp5['VPD'].min():.3f} to {df_exp5['VPD'].max():.3f} kPa")
print(f"  VPD mean:  {df_exp5['VPD'].mean():.3f} kPa")

train_and_evaluate(df_exp5, "Exp 5: + Add VPD", cat_cols_to_encode=cat_cols_no_soil)


# ==============================================================
#  EXPERIMENT 6: TEST DETRENDING
# ==============================================================
print("\n\n" + "#"*60)
print("  EXPERIMENT 6: Test Yield Detrending")
print("#"*60)

df_exp6 = df_exp5.copy()

# Fit linear trend per (Crop, District) and subtract
def detrend_group(group):
    if len(group) < 3:
        group['Yield_trend'] = group[TARGET_COL].mean()
        group['Yield_detrended'] = group[TARGET_COL] - group['Yield_trend']
        return group
    try:
        coeffs = P.polyfit(group['Year'].values, group[TARGET_COL].values, deg=1)
        trend = P.polyval(group['Year'].values, coeffs)
        group['Yield_trend'] = trend
        group['Yield_detrended'] = group[TARGET_COL] - trend
    except:
        group['Yield_trend'] = group[TARGET_COL].mean()
        group['Yield_detrended'] = group[TARGET_COL] - group['Yield_trend']
    return group

df_exp6 = df_exp6.groupby(['Crop', 'District'], group_keys=False).apply(detrend_group)

print(f"Detrended yield stats:")
print(f"  Original yield mean: {df_exp6[TARGET_COL].mean():.4f}")
print(f"  Detrended yield mean: {df_exp6['Yield_detrended'].mean():.4f}")
print(f"  Detrended yield std: {df_exp6['Yield_detrended'].std():.4f}")

# 6a: With detrending - train on detrended, evaluate on detrended
# (For fair comparison, we evaluate on the detrended target)
detrend_target = 'Yield_detrended'
df_exp6_detrend = df_exp6.drop(columns=[TARGET_COL, 'Yield_trend']).copy()
df_exp6_detrend.rename(columns={detrend_target: TARGET_COL}, inplace=True)

# 6b: Without detrending (same as Exp 5 - for comparison on same cleaned data)
df_exp6_nodetrend = df_exp6.drop(columns=['Yield_detrended', 'Yield_trend']).copy()

print("\n--- Exp 6a: With Detrending ---")
train_and_evaluate(df_exp6_detrend, "Exp 6a: + Detrended yield", cat_cols_to_encode=cat_cols_no_soil)

print("\n--- Exp 6b: Without Detrending (comparison) ---")
train_and_evaluate(df_exp6_nodetrend, "Exp 6b: Raw yield (no detrend)", cat_cols_to_encode=cat_cols_no_soil)


# ==============================================================
#  FINAL RESULTS SUMMARY
# ==============================================================
print("\n\n")
print("#"*70)
print("  CONTROLLED EXPERIMENT RESULTS - SUMMARY TABLE")
print("#"*70)

results_df = pd.DataFrame(results)
# Add delta columns
baseline_r2 = results[0]['R2']
baseline_rmse = results[0]['RMSE']
results_df['dR2'] = results_df['R2'] - baseline_r2
results_df['dRMSE'] = results_df['RMSE'] - baseline_rmse

print(results_df.to_string(index=False))

# Save results
results_df.to_csv(os.path.join(OUTPUT_DIR, 'phase_a_experiment_results.csv'), index=False)
print(f"\nResults saved to: {OUTPUT_DIR}/phase_a_experiment_results.csv")

# Print recommendation
print("\n" + "="*70)
print("  RECOMMENDATIONS")
print("="*70)

# Find best overall experiment (excluding detrend comparison)
main_exps = [r for r in results if 'comparison' not in r['Experiment'].lower() and '6b' not in r['Experiment']]
best_overall = max(main_exps, key=lambda x: x['R2'])

print(f"\n  Best experiment: {best_overall['Experiment']}")
print(f"  R2 improvement: {baseline_r2:.4f} -> {best_overall['R2']:.4f} (delta = {best_overall['R2'] - baseline_r2:+.4f})")
print(f"  RMSE change:    {baseline_rmse:.4f} -> {best_overall['RMSE']:.4f} (delta = {best_overall['RMSE'] - baseline_rmse:+.4f})")

# Detrending comparison
detrend_results = [r for r in results if '6a' in r['Experiment'] or '6b' in r['Experiment']]
if len(detrend_results) == 2:
    r_detrend = [r for r in detrend_results if '6a' in r['Experiment']][0]
    r_nodetrend = [r for r in detrend_results if '6b' in r['Experiment']][0]
    print(f"\n  Detrending verdict:")
    print(f"    With detrending:    R2 = {r_detrend['R2']:.4f}")
    print(f"    Without detrending: R2 = {r_nodetrend['R2']:.4f}")
    if r_detrend['R2'] > r_nodetrend['R2']:
        print(f"    => Detrending HELPS (+{r_detrend['R2'] - r_nodetrend['R2']:.4f})")
    else:
        print(f"    => Detrending HURTS ({r_detrend['R2'] - r_nodetrend['R2']:.4f}). Keep raw yield.")

print(f"\n  Soil feature decision: {soil_decision}")
print("\n" + "="*70)

# Save the best cleaned dataset for future use
print("\nSaving the best cleaned dataset (Exp 5 config - before detrending decision)...")
df_exp5.to_excel(os.path.join(OUTPUT_DIR, 'Cleaned_Dataset_PhaseA.xlsx'), index=False)
print(f"Saved to: {OUTPUT_DIR}/Cleaned_Dataset_PhaseA.xlsx")
print("\nDone! All Phase A experiments complete.")
