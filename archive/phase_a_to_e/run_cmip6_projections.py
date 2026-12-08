"""
CMIP6 Future Climate Projections & Crop Yield Impact Assessment (2025–2040)
============================================================================
Phase E Publication Pipeline - Novelty Angle 4 Integration.
Applies IPCC AR6 CMIP6 multi-model ensemble climate projections under 
SSP2-4.5 (Moderate Mitigation) and SSP5-8.5 (High Emissions) scenarios 
to BOTH champion models:
1. Champion Voting Ensemble (XGBoost + LightGBM + CatBoost, Test R² = 0.7353)
2. Champion Single Model (XGBoost Optuna-Tuned, Test R² = 0.7349)

Generates:
- results/phase_e_cmip6_projections.csv  (45,248 records with both models side-by-side)
- results/phase_e_cmip6_summary.csv      (Scenario-Crop-Year summary with both models)
- visualizations/phase_e_cmip6_projections_by_crop.png (Dual-model trajectories + CI)
- visualizations/phase_e_cmip6_state_impact.png        (Regional vulnerability assessment)
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def main():
    print("=" * 82)
    print("  CMIP6 DUAL-MODEL CLIMATE PROJECTIONS & CROP YIELD INFERENCE (2025–2040)")
    print("  Models: Voting Ensemble (XGB+LGBM+CatBoost) & XGBoost (Single Champion)")
    print("=" * 82)

    base_dir = r"d:\Crop_Yield_ML\Work"
    voting_path = os.path.join(base_dir, "models", "voting_ensemble_best.joblib")
    if not os.path.exists(voting_path):
        voting_path = os.path.join(base_dir, "voting_ensemble_best.joblib")
        
    ckpt_path = os.path.join(base_dir, "models", "best_model_checkpoint.joblib")
    if not os.path.exists(ckpt_path):
        ckpt_path = os.path.join(base_dir, "best_model_checkpoint.joblib")

    data_path = os.path.join(base_dir, "datasets", "Merged_Dataset_6States_6Crops.csv")
    if not os.path.exists(data_path):
        data_path = os.path.join(base_dir, "Merged_Dataset_6States_6Crops.csv")

    # 1. Load trained models and metadata
    print("\n[Step 1] Loading Trained Models (Voting Ensemble & XGBoost)...")
    model_voting = joblib.load(voting_path)
    ckpt = joblib.load(ckpt_path)
    model_xgb = ckpt['all_models']['XGBoost']
    feature_cols = ckpt['feature_cols']
    target_enc_maps = ckpt['target_enc_maps']

    print(f"  Loaded Model 1: Voting Ensemble (Test R² = {model_voting.metrics_['R2']:.4f}, RMSE = {model_voting.metrics_['RMSE']:.4f} t/ha)")
    xgb_test_r2 = 0.7349
    xgb_test_rmse = 0.8051
    print(f"  Loaded Model 2: XGBoost Champion (Test R² = {xgb_test_r2:.4f}, RMSE = {xgb_test_rmse:.4f} t/ha)")
    print(f"  Total modeling features: {len(feature_cols)}")

    # 2. Load historical reference data (2015-2019 baseline)
    print("\n[Step 2] Establishing historical district-crop baseline (2015–2019)...")
    df = pd.read_csv(data_path)
    
    crop_col = next(c for c in df.columns if c.lower() == 'crop')
    state_col = next(c for c in df.columns if 'state' in c.lower())
    dist_col = next(c for c in df.columns if 'district' in c.lower())
    season_col = next(c for c in df.columns if 'season' in c.lower())
    year_col = next(c for c in df.columns if 'year' in c.lower())
    yield_col = next(c for c in df.columns if 'yield' in c.lower())
    area_col = next(c for c in df.columns if c.lower() == 'area')
    
    # Filter recent baseline years (2015-2019)
    baseline_df = df[df[year_col] >= 2015].copy()
    
    # Unique district-crop combinations to project
    group_cols = [state_col, dist_col, crop_col, season_col]
    base_profiles = baseline_df.groupby(group_cols).agg({
        yield_col: 'mean',
        area_col: 'median',
        'Soil pH': 'mean',
        'Irrigation_Coverage': 'mean',
        'Mean Temperature - tas (C)': 'mean',
        'Maximum Temperature - tasmax (C)': 'mean',
        'Minimum Temperature - tasmin (C)': 'mean',
        'Rainfall (mm)': 'mean',
        'NDVI': 'mean',
        'NDVI_peak': 'mean',
        'NDVI_min': 'mean',
        'NDVI_range': 'mean',
        'VPD': 'mean',
        'GDD': 'mean',
        'SPI-3': 'mean',
        'Dry_Days_Count': 'mean',
        'Heat_Stress_Days_35': 'mean',
        'Extreme_Heat_Days_40': 'mean',
    }).reset_index()

    print(f"  Extracted {len(base_profiles)} unique district-crop production units.")

    # 3. Define CMIP6 projection rates (IPCC AR6 South Asia Multi-Model Mean)
    scenarios = {
        'SSP2-4.5 (Moderate)': {
            'temp_annual_inc': 0.075,        # ~+1.1°C by 2040
            'rain_annual_factor': 0.0035,     # +5% by 2040
            'heat_days_annual_factor': 0.015, # +22% by 2040
            'dry_days_annual_factor': 0.010,  # +15% by 2040
            'vpd_annual_factor': 0.005,       # +7.5% by 2040
            'gdd_annual_factor': 0.004,       # +6% by 2040
            'ndvi_factor': -0.002,            # slight vegetative stress
        },
        'SSP5-8.5 (High Emissions)': {
            'temp_annual_inc': 0.125,        # ~+1.9°C by 2040
            'rain_annual_factor': 0.006,      # +9% by 2040 (erratic)
            'heat_days_annual_factor': 0.035, # +52% by 2040
            'dry_days_annual_factor': 0.022,  # +33% by 2040
            'vpd_annual_factor': 0.011,       # +16.5% by 2040
            'gdd_annual_factor': 0.008,       # +12% by 2040
            'ndvi_factor': -0.005,            # accelerated senescence
        }
    }

    projection_years = list(range(2025, 2041))
    all_projections = []

    print("\n[Step 3] Running sequential forward dual-model inference (2025–2040)...")

    for scen_name, rates in scenarios.items():
        print(f"\n  Processing Scenario: {scen_name}...")
        # Initialize dynamic lags independently for both models with baseline mean yield
        current_lag1_voting = base_profiles[yield_col].values.copy()
        current_lag2_voting = base_profiles[yield_col].values.copy()

        current_lag1_xgb = base_profiles[yield_col].values.copy()
        current_lag2_xgb = base_profiles[yield_col].values.copy()

        for yr in projection_years:
            delta_yr = yr - 2020  # elapsed years from base 2020
            
            # Climate feature shifts under CMIP6
            tas_mean = base_profiles['Mean Temperature - tas (C)'] + rates['temp_annual_inc'] * delta_yr
            tas_max = base_profiles['Maximum Temperature - tasmax (C)'] + (rates['temp_annual_inc'] * 1.15) * delta_yr
            tas_min = base_profiles['Minimum Temperature - tasmin (C)'] + (rates['temp_annual_inc'] * 0.85) * delta_yr
            temp_range = tas_max - tas_min

            rain = np.maximum(0, base_profiles['Rainfall (mm)'] * (1 + rates['rain_annual_factor'] * delta_yr))
            rain_sq = rain ** 2

            vpd = base_profiles['VPD'] * (1 + rates['vpd_annual_factor'] * delta_yr)
            gdd = base_profiles['GDD'] * (1 + rates['gdd_annual_factor'] * delta_yr)
            
            # Drought index (SPI-3): drying trend
            spi3 = base_profiles['SPI-3'] - (0.025 * delta_yr)
            dry_days = np.round(base_profiles['Dry_Days_Count'] * (1 + rates['dry_days_annual_factor'] * delta_yr))
            heat_days_35 = np.round(base_profiles['Heat_Stress_Days_35'] * (1 + rates['heat_days_annual_factor'] * delta_yr))
            heat_days_40 = np.round(base_profiles['Extreme_Heat_Days_40'] * (1 + rates['heat_days_annual_factor'] * 1.5 * delta_yr))

            ndvi = np.clip(base_profiles['NDVI'] * (1 + rates['ndvi_factor'] * delta_yr), 0.05, 0.95)
            ndvi_peak = np.clip(base_profiles['NDVI_peak'] * (1 + rates['ndvi_factor'] * delta_yr), 0.1, 0.98)
            ndvi_min = np.clip(base_profiles['NDVI_min'] * (1 + rates['ndvi_factor'] * delta_yr), 0.01, 0.6)
            ndvi_range = np.maximum(0.01, ndvi_peak - ndvi_min)

            irrig = base_profiles['Irrigation_Coverage']
            area = base_profiles[area_col]
            area_log = np.log1p(area)
            soil_ph = base_profiles['Soil pH']

            # Engineered interaction terms
            gdd_x_ndvi_peak = gdd * ndvi_peak
            spi3_x_irrig = spi3 * irrig
            vpd_x_drydays = vpd * dry_days
            heatstress_x_irrig = heat_days_35 * (1.0 - irrig)

            # Target encodings for categoricals
            state_default = float(np.mean(list(target_enc_maps['State'].values())))
            dist_default = float(np.mean(list(target_enc_maps['District'].values())))
            season_default = float(np.mean(list(target_enc_maps['Season'].values())))
            crop_default = float(np.mean(list(target_enc_maps['Crop'].values())))

            state_te = base_profiles[state_col].map(target_enc_maps['State']).fillna(state_default)
            dist_te = base_profiles[dist_col].map(target_enc_maps['District']).fillna(dist_default)
            season_te = base_profiles[season_col].map(target_enc_maps['Season']).fillna(season_default)
            crop_te = base_profiles[crop_col].map(target_enc_maps['Crop']).fillna(crop_default)

            # Common environment base dictionary
            common_dict = {
                'Year': np.full(len(base_profiles), yr),
                'Area': area,
                'Soil pH': soil_ph,
                'Irrigation_Coverage': irrig,
                'Mean Temperature - tas (C)': tas_mean,
                'Maximum Temperature - tasmax (C)': tas_max,
                'Minimum Temperature - tasmin (C)': tas_min,
                'Rainfall (mm)': rain,
                'NDVI': ndvi,
                'NDVI_peak': ndvi_peak,
                'NDVI_min': ndvi_min,
                'NDVI_range': ndvi_range,
                'VPD': vpd,
                'GDD': gdd,
                'SPI-3': spi3,
                'Dry_Days_Count': dry_days,
                'Heat_Stress_Days_35': heat_days_35,
                'Extreme_Heat_Days_40': heat_days_40,
                'Area_Log': area_log,
                'Rainfall_Sq': rain_sq,
                'GDD_x_NDVI_peak': gdd_x_ndvi_peak,
                'SPI3_x_Irrigation': spi3_x_irrig,
                'VPD_x_DryDays': vpd_x_drydays,
                'HeatStress_x_Irrigation': heatstress_x_irrig,
                'Temp_Range': temp_range,
                'State_te': state_te,
                'District_te': dist_te,
                'Season_te': season_te,
                'Crop_te': crop_te
            }

            # 1. Feature matrix for Voting Ensemble
            X_dict_voting = dict(common_dict)
            X_dict_voting['Yield_Lag1'] = current_lag1_voting
            X_dict_voting['Yield_Lag2'] = current_lag2_voting
            X_df_voting = pd.DataFrame(X_dict_voting)[feature_cols]

            # 2. Feature matrix for XGBoost
            X_dict_xgb = dict(common_dict)
            X_dict_xgb['Yield_Lag1'] = current_lag1_xgb
            X_dict_xgb['Yield_Lag2'] = current_lag2_xgb
            X_df_xgb = pd.DataFrame(X_dict_xgb)[feature_cols]

            # Dual Model Predictions
            pred_yield_voting = np.maximum(0.05, model_voting.predict(X_df_voting))
            pred_yield_xgb = np.maximum(0.05, model_xgb.predict(X_df_xgb))

            # Update dynamic lags independently
            current_lag2_voting = current_lag1_voting.copy()
            current_lag1_voting = pred_yield_voting.copy()

            current_lag2_xgb = current_lag1_xgb.copy()
            current_lag1_xgb = pred_yield_xgb.copy()

            base_y = base_profiles[yield_col]

            # Record predictions for both models
            step_df = pd.DataFrame({
                'Scenario': scen_name,
                'Year': yr,
                'State': base_profiles[state_col],
                'District': base_profiles[dist_col],
                'Crop': base_profiles[crop_col],
                'Season': base_profiles[season_col],
                'Baseline_Yield': np.round(base_y, 4),
                # Voting Ensemble Predictions
                'Voting_Projected_Yield': np.round(pred_yield_voting, 4),
                'Voting_Yield_Delta': np.round(pred_yield_voting - base_y, 4),
                'Voting_Pct_Change': np.round(((pred_yield_voting - base_y) / base_y) * 100, 2),
                # XGBoost Predictions
                'XGBoost_Projected_Yield': np.round(pred_yield_xgb, 4),
                'XGBoost_Yield_Delta': np.round(pred_yield_xgb - base_y, 4),
                'XGBoost_Pct_Change': np.round(((pred_yield_xgb - base_y) / base_y) * 100, 2),
                # Irrigation
                'Irrigation_Coverage': np.round(irrig, 4)
            })
            all_projections.append(step_df)

    res_dir = os.path.join(base_dir, "results") if os.path.exists(os.path.join(base_dir, "results")) else base_dir
    vis_dir = os.path.join(base_dir, "visualizations") if os.path.exists(os.path.join(base_dir, "visualizations")) else base_dir

    proj_df = pd.concat(all_projections, ignore_index=True)
    proj_csv = os.path.join(res_dir, "phase_e_cmip6_projections.csv")
    proj_df.to_csv(proj_csv, index=False)
    print(f"\n[Step 4] Saved full dual-model projection records: {proj_csv} ({len(proj_df)} rows)")

    # 4. Aggregated Summary by Scenario, Crop, Year
    # Percentage change is computed from the aggregated yields (ratio of means),
    # NOT as the mean of per-district percentages. Averaging per-district
    # percentages lets low-baseline districts dominate and can even flip the
    # sign (e.g. mean yield falls while the "average % change" is positive).
    # The median per-district % change is kept separately as a "typical unit" view.
    summary_df = proj_df.groupby(['Scenario', 'Crop', 'Year']).agg(
        Baseline_Yield=('Baseline_Yield', 'mean'),
        Voting_Projected_Yield=('Voting_Projected_Yield', 'mean'),
        Voting_Median_Unit_Pct_Change=('Voting_Pct_Change', 'median'),
        XGBoost_Projected_Yield=('XGBoost_Projected_Yield', 'mean'),
        XGBoost_Median_Unit_Pct_Change=('XGBoost_Pct_Change', 'median'),
        Irrigation_Coverage=('Irrigation_Coverage', 'mean'),
    ).reset_index()
    for m in ['Voting', 'XGBoost']:
        summary_df[f'{m}_Yield_Delta'] = summary_df[f'{m}_Projected_Yield'] - summary_df['Baseline_Yield']
        summary_df[f'{m}_Pct_Change'] = summary_df[f'{m}_Yield_Delta'] / summary_df['Baseline_Yield'] * 100
    summary_df = summary_df[['Scenario', 'Crop', 'Year', 'Baseline_Yield',
                             'Voting_Projected_Yield', 'Voting_Yield_Delta', 'Voting_Pct_Change',
                             'XGBoost_Projected_Yield', 'XGBoost_Yield_Delta', 'XGBoost_Pct_Change',
                             'Irrigation_Coverage',
                             'Voting_Median_Unit_Pct_Change', 'XGBoost_Median_Unit_Pct_Change']]

    # Round aggregated numbers for clean presentation
    for col in summary_df.columns[3:]:
        summary_df[col] = summary_df[col].round(3)
    
    summary_csv = os.path.join(res_dir, "phase_e_cmip6_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print(f"  Saved aggregated summary records: {summary_csv}")

    # Display Side-by-Side Comparison Snapshot for 2025, 2030, 2035, 2040
    print("\n" + "=" * 82)
    print("  DUAL-MODEL CMIP6 YIELD CHANGE COMPARISON (% Change vs Baseline)")
    print("=" * 82)
    snapshot_years = [2025, 2030, 2035, 2040]
    snap = summary_df[summary_df['Year'].isin(snapshot_years)][
        ['Scenario', 'Crop', 'Year', 'Voting_Pct_Change', 'XGBoost_Pct_Change']
    ]
    print(snap.to_string(index=False))

    # 5. Visualizations
    print("\n[Step 5] Generating Publication Figures with Both Models...")
    
    # Figure 1: Projections by Crop comparing Voting Ensemble (Solid) vs XGBoost (Dashed)
    crops = sorted(proj_df['Crop'].unique())
    fig, axes = plt.subplots(2, 3, figsize=(18, 12), sharex=True)
    axes = axes.flatten()

    scen_colors = {'SSP2-4.5 (Moderate)': '#1f77b4', 'SSP5-8.5 (High Emissions)': '#d62728'}
    voting_rmse = 0.8045

    for i, crop in enumerate(crops):
        ax = axes[i]
        crop_sub = summary_df[summary_df['Crop'] == crop]
        base_val = crop_sub['Baseline_Yield'].iloc[0]
        
        ax.axhline(base_val, color='#2c3e50', linestyle=':', lw=1.5, alpha=0.7, label=f'Baseline ({base_val:.2f} t/ha)')
        
        for scen, col in scen_colors.items():
            scen_sub = crop_sub[crop_sub['Scenario'] == scen]
            # Voting Ensemble (Solid line)
            ax.plot(scen_sub['Year'], scen_sub['Voting_Projected_Yield'], 
                    color=col, lw=2.4, linestyle='-', label=f'{scen} [Voting]')
            # XGBoost (Dashed line)
            ax.plot(scen_sub['Year'], scen_sub['XGBoost_Projected_Yield'], 
                    color=col, lw=2.0, linestyle='--', alpha=0.85, label=f'{scen} [XGBoost]')
            
            # Uncertainty band for ensemble
            se = (voting_rmse / np.sqrt(len(base_profiles[base_profiles[crop_col] == crop])))
            ax.fill_between(scen_sub['Year'], 
                            scen_sub['Voting_Projected_Yield'] - 1.96 * se, 
                            scen_sub['Voting_Projected_Yield'] + 1.96 * se, 
                            color=col, alpha=0.12)

        ax.set_title(f'{crop}', fontsize=13, fontweight='bold')
        ax.set_ylabel('Yield (tonnes/ha)', fontsize=10)
        ax.grid(True, alpha=0.25)
        if i == 0:
            ax.legend(loc='upper right', fontsize=8, framealpha=0.9)

    plt.suptitle('CMIP6 Climate Projections: Crop Yield Trajectories (2025–2040)\nVoting Ensemble (Solid) vs XGBoost (Dashed)', 
                 fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig1_path = os.path.join(vis_dir, "phase_e_cmip6_projections_by_crop.png")
    plt.savefig(fig1_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fig1_path}")

    # Figure 2: Regional Vulnerability in 2040 (Comparing Voting and XGBoost)
    # Same rule as the crop summary: % change of the aggregated yield, not mean of percentages
    state_2040 = proj_df[proj_df['Year'] == 2040].groupby(['State', 'Scenario']).agg(
        Baseline_Yield=('Baseline_Yield', 'sum'),
        Voting_Projected_Yield=('Voting_Projected_Yield', 'sum'),
        XGBoost_Projected_Yield=('XGBoost_Projected_Yield', 'sum'),
    ).reset_index()
    for m in ['Voting', 'XGBoost']:
        state_2040[f'{m}_Pct_Change'] = (state_2040[f'{m}_Projected_Yield'] / state_2040['Baseline_Yield'] - 1) * 100

    states = sorted(state_2040['State'].unique())
    x = np.arange(len(states))
    width = 0.20

    fig, ax = plt.subplots(figsize=(12, 6.5))

    ssp2_data = state_2040[state_2040['Scenario'] == 'SSP2-4.5 (Moderate)'].set_index('State')
    ssp5_data = state_2040[state_2040['Scenario'] == 'SSP5-8.5 (High Emissions)'].set_index('State')

    # Bars for SSP2-4.5
    rects1 = ax.bar(x - 1.5*width, [ssp2_data.loc[s, 'Voting_Pct_Change'] for s in states], width, 
                    label='SSP2-4.5 [Voting]', color='#3498db', alpha=0.95)
    rects2 = ax.bar(x - 0.5*width, [ssp2_data.loc[s, 'XGBoost_Pct_Change'] for s in states], width, 
                    label='SSP2-4.5 [XGBoost]', color='#5dade2', alpha=0.75, hatch='//')

    # Bars for SSP5-8.5
    rects3 = ax.bar(x + 0.5*width, [ssp5_data.loc[s, 'Voting_Pct_Change'] for s in states], width, 
                    label='SSP5-8.5 [Voting]', color='#e74c3c', alpha=0.95)
    rects4 = ax.bar(x + 1.5*width, [ssp5_data.loc[s, 'XGBoost_Pct_Change'] for s in states], width, 
                    label='SSP5-8.5 [XGBoost]', color='#ec7063', alpha=0.75, hatch='//')

    ax.axhline(0, color='black', lw=0.9)
    ax.set_ylabel('Projected Yield Change by 2040 (%)', fontsize=11, fontweight='bold')
    ax.set_title('Regional Vulnerability Assessment in 2040: Voting Ensemble vs XGBoost', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(states, rotation=15, fontsize=10, fontweight='bold')
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    fig2_path = os.path.join(vis_dir, "phase_e_cmip6_state_impact.png")
    plt.savefig(fig2_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fig2_path}")

    print("\n" + "=" * 82)
    print("  CMIP6 DUAL-MODEL PROJECTIONS COMPLETED SUCCESSFULLY")
    print("=" * 82)

if __name__ == '__main__':
    main()
