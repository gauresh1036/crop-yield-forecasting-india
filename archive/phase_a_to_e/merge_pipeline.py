"""
Phase C: Dataset Merge Pipeline
================================
Merges all new state/crop data into a single expanded dataset.
Steps:
  1. Parse crop yield .xls files (wide multi-level -> long format)
  2. Aggregate monthly temperature to seasonal
  3. Join crop yield + seasonal rainfall + seasonal temp + NDVI + soil pH
  4. Combine with existing Karnataka/Maharashtra data
  5. Apply Phase A cleanup rules
  6. Add VPD feature
  7. Output: Merged_Dataset_6States_6Crops.xlsx
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

BASE = r'd:\Crop_Yield_ML\Work\DATASETS NEW'
WORK = r'd:\Crop_Yield_ML\Work'
EXISTING_FILE = os.path.join(WORK, 'Merged_Crop_Climate_Soil_NDVI_Rainfall_Dataset_Converted.xlsx')

# Our 6 crops of interest
TARGET_CROPS = ['Rice', 'Wheat', 'Maize', 'Cotton(lint)', 'Groundnut', 'Jowar']

# Season month definitions for aggregating monthly data
SEASON_MONTHS = {
    'Kharif': [6, 7, 8, 9, 10, 11],
    'Rabi': [11, 12, 1, 2, 3],      # spans two calendar years
    'Summer': [3, 4, 5],
}

print("="*70)
print("  PHASE C: DATASET MERGE PIPELINE")
print("="*70)

# ================================================================
#  STEP 1: PARSE CROP YIELD FILES (WIDE -> LONG)
# ================================================================
print("\n\n>>> STEP 1: Parsing crop yield files...")

crop_files = {
    'Gujarat':        'CROP YEILD DATA/CROP YEILD DATA/Gujarat_crop (1).xls',
    'Tamil Nadu':     'CROP YEILD DATA/CROP YEILD DATA/Tamil_Nadu_crop (1).xls',
    'Punjab':         'CROP YEILD DATA/CROP YEILD DATA/Punjab_crop (1).xls',
    'Madhya Pradesh': 'CROP YEILD DATA/CROP YEILD DATA/madhyapradesh_crop_vertical_year_report (2).xls',
    'Karnataka':      'CROP YEILD DATA/CROP YEILD DATA/Karnataka_crop (1).xls',
    'Maharashtra':    'CROP YEILD DATA/CROP YEILD DATA/Maharasta_crop_vertical_year_report (2).xls',
}

all_crop_rows = []

for state_name, rel_path in crop_files.items():
    full_path = os.path.join(BASE, rel_path)
    print(f"\n  Parsing {state_name}...")

    dfs = pd.read_html(full_path)
    df = dfs[0]

    # Extract columns info
    cols = df.columns.tolist()

    # Find State, District, Year columns (they have repeated tuple names)
    state_col = [c for c in cols if 'State' in str(c)][0]
    dist_col = [c for c in cols if 'District' in str(c)][0]
    year_col = [c for c in cols if 'Year' in str(c)][0]

    # Find crop data columns: (Crop, Season, Metric)
    crop_cols = {}
    for c in cols:
        if isinstance(c, tuple) and len(c) >= 3:
            crop, season, metric = c[0], c[1], c[2]
            if crop not in ['State', 'District', 'Year'] and not str(crop).startswith('Unnamed'):
                key = (crop, season)
                if key not in crop_cols:
                    crop_cols[key] = {}
                crop_cols[key][metric] = c

    # Melt to long format
    for (crop, season), metrics in crop_cols.items():
        if crop not in TARGET_CROPS:
            continue

        area_col = metrics.get('Area (Hectare)')
        prod_col = metrics.get('Production (Tonnes)')
        yield_col = metrics.get('Yield (Tonne/Hectare)')

        if area_col is None or prod_col is None or yield_col is None:
            continue

        temp_df = pd.DataFrame({
            'State': df[state_col],
            'District': df[dist_col],
            'Year_raw': df[year_col],
            'Season': season,
            'Crop': crop,
            'Area': pd.to_numeric(df[area_col], errors='coerce'),
            'Production': pd.to_numeric(df[prod_col], errors='coerce'),
            'Yield (per Unit Area)': pd.to_numeric(df[yield_col], errors='coerce'),
        })

        # Drop rows where all metrics are NaN
        temp_df = temp_df.dropna(subset=['Area', 'Production', 'Yield (per Unit Area)'], how='all')
        all_crop_rows.append(temp_df)

    print(f"    Found {len(crop_cols)} (crop, season) combinations")

crop_df = pd.concat(all_crop_rows, ignore_index=True)

# Clean State names: "1. Gujarat" -> "Gujarat"
crop_df['State'] = crop_df['State'].astype(str).str.replace(r'^\d+\.\s*', '', regex=True).str.strip()

# Clean District names: "1. Ahmadabad" -> "AHMADABAD"
crop_df['District'] = crop_df['District'].astype(str).str.replace(r'^\d+\.\s*', '', regex=True).str.strip().str.upper()

# Extract year from "2000 - 2001" -> 2000
crop_df['Year'] = crop_df['Year_raw'].astype(str).str.extract(r'(\d{4})')[0].astype(int)
crop_df.drop(columns=['Year_raw'], inplace=True)

# Standardize season names
crop_df['Season'] = crop_df['Season'].str.strip()
crop_df['Season'] = crop_df['Season'].replace({'Zaid': 'Summer', 'Total': None})
crop_df = crop_df.dropna(subset=['Season'])
crop_df = crop_df[crop_df['Season'].isin(['Kharif', 'Rabi', 'Summer'])]

# Filter to 2000-2019
crop_df = crop_df[(crop_df['Year'] >= 2000) & (crop_df['Year'] <= 2019)]

print(f"\n  Total crop yield rows after parsing: {len(crop_df)}")
print(f"  States: {sorted(crop_df['State'].unique())}")
print(f"  Crops: {sorted(crop_df['Crop'].unique())}")
print(f"  Districts: {crop_df['District'].nunique()}")
print(f"  Years: {crop_df['Year'].min()} - {crop_df['Year'].max()}")
print(f"  Seasons: {sorted(crop_df['Season'].unique())}")


# ================================================================
#  STEP 2: AGGREGATE MONTHLY TEMPERATURE TO SEASONAL
# ================================================================
print("\n\n>>> STEP 2: Aggregating monthly temperature to seasonal...")

temp_files = {
    'Gujarat':        'TEMPERATURE/ERA5_Gujarat_Monthly_Temp.csv',
    'Tamil Nadu':     'TEMPERATURE/ERA5_Tamil_Nadu_Monthly_Temp.csv',
    'Punjab':         'TEMPERATURE/ERA5_Punjab_Monthly_Temp.csv',
    'Madhya Pradesh': 'TEMPERATURE/ERA5_Madhya_Pradesh_Monthly_Temp.csv',
}

all_temp = []
for state, rel_path in temp_files.items():
    df_t = pd.read_csv(os.path.join(BASE, rel_path))
    all_temp.append(df_t)

temp_monthly = pd.concat(all_temp, ignore_index=True)
temp_monthly['District'] = temp_monthly['District'].str.strip().str.upper()
temp_monthly['State'] = temp_monthly['State'].str.strip()

# Aggregate to seasonal
seasonal_temp_rows = []
for state in temp_monthly['State'].unique():
    for district in temp_monthly[temp_monthly['State'] == state]['District'].unique():
        dist_data = temp_monthly[(temp_monthly['State'] == state) & (temp_monthly['District'] == district)]
        for year in range(2000, 2020):
            for season_name, months in SEASON_MONTHS.items():
                if season_name == 'Rabi':
                    # Rabi spans Nov-Dec of year Y and Jan-Mar of year Y+1
                    late_year = dist_data[(dist_data['Year'] == year) & (dist_data['Month'].isin([11, 12]))]
                    early_year = dist_data[(dist_data['Year'] == year + 1) & (dist_data['Month'].isin([1, 2, 3]))]
                    season_data = pd.concat([late_year, early_year])
                else:
                    season_data = dist_data[(dist_data['Year'] == year) & (dist_data['Month'].isin(months))]

                if len(season_data) > 0:
                    seasonal_temp_rows.append({
                        'State': state,
                        'District': district,
                        'Year': year,
                        'Season': season_name,
                        'Mean Temperature - tas (C)': season_data['mean temp'].mean(),
                        'Maximum Temperature - tasmax (C)': season_data['max temp'].mean(),
                        'Minimum Temperature - tasmin (C)': season_data['min temp'].mean(),
                    })

temp_seasonal = pd.DataFrame(seasonal_temp_rows)
print(f"  Temperature seasonal records: {len(temp_seasonal)}")


# ================================================================
#  STEP 3: PARSE SEASONAL RAINFALL
# ================================================================
print("\n\n>>> STEP 3: Parsing seasonal rainfall...")

rain_files = {
    'Gujarat':        'RAINFALL/Rainfall_final/Seasonal/Gujarat_Rainfall_Seasonal_2000_2020.csv',
    'Tamil Nadu':     'RAINFALL/Rainfall_final/Seasonal/Tamil_Nadu_Rainfall_Seasonal_2000_2020.csv',
    'Punjab':         'RAINFALL/Rainfall_final/Seasonal/Punjab_Rainfall_Seasonal_2000_2020.csv',
    'Madhya Pradesh': 'RAINFALL/Rainfall_final/Seasonal/Madhya_Pradesh_Rainfall_Seasonal_2000_2020.csv',
}

all_rain = []
for state, rel_path in rain_files.items():
    df_r = pd.read_csv(os.path.join(BASE, rel_path))
    all_rain.append(df_r)

rain_seasonal = pd.concat(all_rain, ignore_index=True)
rain_seasonal['District'] = rain_seasonal['District'].str.strip().str.upper()
rain_seasonal['State'] = rain_seasonal['State'].str.strip()
rain_seasonal['Season'] = rain_seasonal['Season'].str.strip().replace({'Zaid': 'Summer'})

# Rename rainfall column to match existing dataset
if 'Rainfall_mm' in rain_seasonal.columns:
    rain_seasonal.rename(columns={'Rainfall_mm': 'Rainfall (mm)'}, inplace=True)
elif 'Total_Rainfall_mm' in rain_seasonal.columns:
    rain_seasonal.rename(columns={'Total_Rainfall_mm': 'Rainfall (mm)'}, inplace=True)

# Check column names
rain_cols = [c for c in rain_seasonal.columns if 'rain' in c.lower() or 'Rain' in c]
if rain_cols and 'Rainfall (mm)' not in rain_seasonal.columns:
    rain_seasonal.rename(columns={rain_cols[0]: 'Rainfall (mm)'}, inplace=True)

rain_seasonal = rain_seasonal[(rain_seasonal['Year'] >= 2000) & (rain_seasonal['Year'] <= 2019)]
print(f"  Rainfall seasonal records: {len(rain_seasonal)}")
print(f"  Rainfall columns: {list(rain_seasonal.columns)}")


# ================================================================
#  STEP 4: PARSE NDVI (SEASONAL)
# ================================================================
print("\n\n>>> STEP 4: Parsing NDVI data...")

ndvi_files = {
    'Gujarat':        'NDVI/NDVI/Gujarat_NDVI_Seasonal_2000_2020.csv',
    'Tamil Nadu':     'NDVI/NDVI/Tamil_Nadu_NDVI_Seasonal_2000_2020.csv',
    'Punjab':         'NDVI/NDVI/Punjab_NDVI_Seasonal_2000_2020.csv',
    'Madhya Pradesh': 'NDVI/NDVI/Madhya_Pradesh_NDVI_Seasonal_2000_2020.csv',
}

all_ndvi = []
for state, rel_path in ndvi_files.items():
    df_n = pd.read_csv(os.path.join(BASE, rel_path))
    all_ndvi.append(df_n)

ndvi_seasonal = pd.concat(all_ndvi, ignore_index=True)
ndvi_seasonal['District'] = ndvi_seasonal['District'].str.strip().str.upper()
ndvi_seasonal['State'] = ndvi_seasonal['State'].str.strip()
ndvi_seasonal['Season'] = ndvi_seasonal['Season'].str.strip().replace({'Zaid': 'Summer'})
ndvi_seasonal = ndvi_seasonal[(ndvi_seasonal['Year'] >= 2000) & (ndvi_seasonal['Year'] <= 2019)]
print(f"  NDVI seasonal records: {len(ndvi_seasonal)}")


# ================================================================
#  STEP 5: PARSE SOIL DATA (pH ONLY)
# ================================================================
print("\n\n>>> STEP 5: Parsing soil data (keeping pH only per Phase A decision)...")

soil_files = {
    'Gujarat':        'SOIL HEALTH/Soil_Gujarat_District_Wise.csv',
    'Tamil Nadu':     'SOIL HEALTH/Soil_Tamil_Nadu_District_Wise.csv',
    'Punjab':         'SOIL HEALTH/Soil_Punjab_District_Wise.csv',
    'Madhya Pradesh': 'SOIL HEALTH/Soil_Madhya_Pradesh_District_Wise.csv',
}

all_soil = []
for state, rel_path in soil_files.items():
    df_s = pd.read_csv(os.path.join(BASE, rel_path))
    # Keep only State, District, pH
    df_s = df_s[['State', 'District', 'Soil pH']].copy()
    all_soil.append(df_s)

soil_df = pd.concat(all_soil, ignore_index=True)
soil_df['District'] = soil_df['District'].str.strip().str.upper()
soil_df['State'] = soil_df['State'].str.strip()
print(f"  Soil records (districts): {len(soil_df)}")


# ================================================================
#  STEP 6: JOIN EVERYTHING FOR NEW STATES
# ================================================================
print("\n\n>>> STEP 6: Joining all data for new states...")

# Start with crop yield as the base
# Only new states for the join (KA/MH existing data handled separately)
new_states = ['Gujarat', 'Tamil Nadu', 'Punjab', 'Madhya Pradesh']
new_crop_df = crop_df[crop_df['State'].isin(new_states)].copy()

print(f"  New state crop rows: {len(new_crop_df)}")

# Join with temperature
merge_keys = ['State', 'District', 'Year', 'Season']
new_merged = new_crop_df.merge(temp_seasonal, on=merge_keys, how='left')
print(f"  After temp join: {len(new_merged)} rows, {new_merged['Mean Temperature - tas (C)'].notna().sum()} have temp")

# Join with rainfall
new_merged = new_merged.merge(
    rain_seasonal[['State', 'District', 'Year', 'Season', 'Rainfall (mm)']],
    on=merge_keys, how='left'
)
print(f"  After rainfall join: {len(new_merged)} rows, {new_merged['Rainfall (mm)'].notna().sum()} have rainfall")

# Join with NDVI
new_merged = new_merged.merge(
    ndvi_seasonal[['State', 'District', 'Year', 'Season', 'NDVI']],
    on=merge_keys, how='left'
)
print(f"  After NDVI join: {len(new_merged)} rows, {new_merged['NDVI'].notna().sum()} have NDVI")

# Join with soil pH
new_merged = new_merged.merge(soil_df, on=['State', 'District'], how='left')
print(f"  After soil join: {len(new_merged)} rows, {new_merged['Soil pH'].notna().sum()} have soil pH")


# ================================================================
#  STEP 7: HANDLE EXISTING STATES (KA + MH)
# ================================================================
print("\n\n>>> STEP 7: Handling existing states...")

# Load existing cleaned dataset
existing_df = pd.read_excel(os.path.join(WORK, 'Cleaned_Dataset_PhaseA.xlsx'))
print(f"  Existing Phase A dataset: {existing_df.shape}")
print(f"  Existing columns: {list(existing_df.columns)}")

# Standardize existing district names to uppercase
existing_df['District'] = existing_df['District'].str.strip().str.upper()

# Rename existing columns to standard names FIRST
# The Phase A cleaned dataset uses short names: tas_mean, tasmax, tasmin
existing_rename = {}
for c in existing_df.columns:
    cl = c.lower()
    if cl == 'tas_mean' or ('tas' in cl and 'mean' in cl and 'max' not in cl and 'min' not in cl):
        existing_rename[c] = 'Mean Temperature - tas (C)'
    elif cl == 'tasmax' or ('tasmax' in cl):
        existing_rename[c] = 'Maximum Temperature - tasmax (C)'
    elif cl == 'tasmin' or ('tasmin' in cl):
        existing_rename[c] = 'Minimum Temperature - tasmin (C)'
existing_df.rename(columns=existing_rename, inplace=True)
print(f"  Renamed columns: {existing_rename}")
print(f"  Existing columns now: {list(existing_df.columns)}")

# Drop columns that Phase A removed (if they exist)
phase_a_drop = ['Nitrogen (kg/ha)', 'Phosphorus (kg/ha)', 'Potassium (kg/ha)',
                'Soil Type', 'Electrical Conductivity (dS/m)', 'Organic Carbon (%)',
                'Area Unit', 'Production Unit', 'Production']
for col in phase_a_drop:
    if col in existing_df.columns:
        existing_df.drop(columns=[col], inplace=True)

# For KA/MH, add new crops (Jowar + Groundnut) from the new crop files
ka_mh_new_crops = crop_df[
    (crop_df['State'].isin(['Karnataka', 'Maharashtra'])) &
    (crop_df['Crop'].isin(['Jowar', 'Groundnut']))
].copy()

if len(ka_mh_new_crops) > 0:
    print(f"  New KA/MH crop rows (Jowar+Groundnut): {len(ka_mh_new_crops)}")

    # For these rows, get climate/NDVI/soil from existing dataset
    climate_cols = ['Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)',
                    'Minimum Temperature - tasmin (C)', 'Rainfall (mm)', 'NDVI', 'Soil pH']
    agg_dict = {c: 'first' for c in climate_cols if c in existing_df.columns}

    existing_climate = existing_df.groupby(['State', 'District', 'Year', 'Season']).agg(agg_dict).reset_index()

    ka_mh_merged = ka_mh_new_crops.merge(existing_climate, on=['State', 'District', 'Year', 'Season'], how='left')
    print(f"  KA/MH new crop rows after climate join: {len(ka_mh_merged)}")
else:
    ka_mh_merged = pd.DataFrame()
    print("  No new KA/MH crops found")


# ================================================================
#  STEP 8: COMBINE EVERYTHING
# ================================================================
print("\n\n>>> STEP 8: Combining all data...")

# Standard columns for the final dataset
FINAL_COLS = ['State', 'District', 'Year', 'Season', 'Crop', 'Area',
              'Yield (per Unit Area)', 'Soil pH',
              'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)',
              'Minimum Temperature - tasmin (C)', 'Rainfall (mm)', 'NDVI']

# Ensure all dataframes have the same columns
for col in FINAL_COLS:
    if col not in existing_df.columns:
        existing_df[col] = np.nan
    if col not in new_merged.columns:
        new_merged[col] = np.nan
    if len(ka_mh_merged) > 0 and col not in ka_mh_merged.columns:
        ka_mh_merged[col] = np.nan

# Select only final columns
existing_subset = existing_df[FINAL_COLS].copy()
new_subset = new_merged[FINAL_COLS].copy()
ka_mh_subset = ka_mh_merged[FINAL_COLS].copy() if len(ka_mh_merged) > 0 else pd.DataFrame(columns=FINAL_COLS)

# Combine
final_df = pd.concat([existing_subset, new_subset, ka_mh_subset], ignore_index=True)
print(f"  Combined dataset: {len(final_df)} rows")
print(f"  States: {sorted(final_df['State'].unique())}")
print(f"  Crops: {sorted(final_df['Crop'].unique())}")


# ================================================================
#  STEP 9: CLEANUP & VALIDATION
# ================================================================
print("\n\n>>> STEP 9: Cleanup and validation...")

# Remove rows with missing yield
n_before = len(final_df)
final_df = final_df.dropna(subset=['Yield (per Unit Area)'])
final_df = final_df[final_df['Yield (per Unit Area)'] > 0]
print(f"  Removed {n_before - len(final_df)} rows with missing/zero yield")

# Remove rows with missing key climate features
n_before = len(final_df)
final_df = final_df.dropna(subset=['Mean Temperature - tas (C)', 'Rainfall (mm)'], how='all')
print(f"  Removed {n_before - len(final_df)} rows with missing all climate data")

# Remove extreme outliers (per-crop IQR with k=4)
n_before = len(final_df)
outlier_mask = pd.Series(False, index=final_df.index)
for crop in final_df['Crop'].unique():
    crop_mask = final_df['Crop'] == crop
    yields = final_df.loc[crop_mask, 'Yield (per Unit Area)']
    q1 = yields.quantile(0.25)
    q3 = yields.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 4 * iqr
    upper = q3 + 4 * iqr
    outlier_mask |= crop_mask & ((yields < lower) | (yields > upper))
final_df = final_df[~outlier_mask].reset_index(drop=True)
print(f"  Removed {n_before - len(final_df)} extreme yield outliers (IQR k=4)")


# ================================================================
#  STEP 10: ADD VPD
# ================================================================
print("\n\n>>> STEP 10: Adding VPD feature...")

tmax_col = 'Maximum Temperature - tasmax (C)'
tmin_col = 'Minimum Temperature - tasmin (C)'

mask = final_df[tmax_col].notna() & final_df[tmin_col].notna()
es = 0.6108 * np.exp(17.27 * final_df.loc[mask, tmax_col] / (final_df.loc[mask, tmax_col] + 237.3))
ea = 0.6108 * np.exp(17.27 * final_df.loc[mask, tmin_col] / (final_df.loc[mask, tmin_col] + 237.3))
final_df.loc[mask, 'VPD'] = es - ea

print(f"  VPD computed for {mask.sum()} rows")
print(f"  VPD range: {final_df['VPD'].min():.3f} - {final_df['VPD'].max():.3f}")


# ================================================================
#  STEP 10b: ADD GDD (GROWING DEGREE DAYS)
# ================================================================
print("\n\n>>> STEP 10b: Adding GDD (Growing Degree Days) feature...")

import calendar

T_BASE = {
    'Wheat': 5.0,
    'Cotton(lint)': 15.0,
    'Rice': 10.0,
    'Maize': 10.0,
    'Groundnut': 10.0,
    'Jowar': 10.0,
}

SEASON_DAYS = {
    'Kharif': 183,
    'Rabi': 151,
    'Summer': 92,
    'Whole Year': 365,
}

# Precompute days in month and index monthly temp lookup
temp_monthly_copy = temp_monthly.copy()
temp_monthly_copy['days'] = temp_monthly_copy.apply(lambda r: calendar.monthrange(int(r['Year']), int(r['Month']))[1], axis=1)
temp_lookup = {}
for _, tr in temp_monthly_copy.iterrows():
    temp_lookup[(tr['State'], tr['District'], int(tr['Year']), int(tr['Month']))] = (tr['days'], float(tr['mean temp']))

gdd_list = []
for _, r in final_df.iterrows():
    st = r['State']
    dist = str(r['District']).strip().upper()
    yr = int(r['Year'])
    sn = r['Season']
    cr = r['Crop']
    t_mean_sn = float(r['Mean Temperature - tas (C)'])
    tb = T_BASE.get(cr, 10.0)

    computed = False
    if st in temp_files and sn in SEASON_MONTHS:
        m_list = SEASON_MONTHS[sn]
        m_gdd = 0.0
        m_found = 0
        for m in m_list:
            lk_yr = yr + 1 if (sn == 'Rabi' and m in [1, 2, 3]) else yr
            key = (st, dist, lk_yr, m)
            if key in temp_lookup:
                d_cnt, t_val = temp_lookup[key]
                m_gdd += d_cnt * max(0.0, t_val - tb)
                m_found += 1
        if m_found == len(m_list):
            gdd_list.append(round(m_gdd, 2))
            computed = True

    if not computed:
        s_days = SEASON_DAYS.get(sn, 150)
        gdd_list.append(round(s_days * max(0.0, t_mean_sn - tb), 2))

final_df['GDD'] = gdd_list
print(f"  GDD computed for {len(final_df)} rows")
print(f"  GDD range: {final_df['GDD'].min():.2f} - {final_df['GDD'].max():.2f}")


# ================================================================
#  STEP 11: REMOVE DUPLICATES & FINAL STATS
# ================================================================
print("\n\n>>> STEP 11: Final stats and deduplication...")

n_before = len(final_df)
final_df = final_df.drop_duplicates(subset=['State', 'District', 'Year', 'Season', 'Crop'])
print(f"  Removed {n_before - len(final_df)} duplicate rows")

# Sort
final_df = final_df.sort_values(['State', 'District', 'Year', 'Season', 'Crop']).reset_index(drop=True)

print(f"\n{'#'*70}")
print(f"  FINAL DATASET SUMMARY")
print(f"{'#'*70}")
print(f"  Total rows: {len(final_df)}")
print(f"  States ({final_df['State'].nunique()}): {sorted(final_df['State'].unique())}")
print(f"  Crops ({final_df['Crop'].nunique()}): {sorted(final_df['Crop'].unique())}")
print(f"  Districts: {final_df['District'].nunique()}")
print(f"  Year range: {final_df['Year'].min()} - {final_df['Year'].max()}")
print(f"  Seasons: {sorted(final_df['Season'].unique())}")
print(f"\n  Per-state breakdown:")
for state in sorted(final_df['State'].unique()):
    state_df = final_df[final_df['State'] == state]
    print(f"    {state}: {len(state_df)} rows, {state_df['District'].nunique()} districts, crops: {sorted(state_df['Crop'].unique())}")

print(f"\n  Per-crop breakdown:")
for crop in sorted(final_df['Crop'].unique()):
    crop_sub = final_df[final_df['Crop'] == crop]
    print(f"    {crop}: {len(crop_sub)} rows across {crop_sub['State'].nunique()} states")

print(f"\n  Missing values:")
for col in final_df.columns:
    n_miss = final_df[col].isna().sum()
    pct = n_miss / len(final_df) * 100
    if n_miss > 0:
        print(f"    {col}: {n_miss} ({pct:.1f}%)")

# Save
output_path = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.xlsx')
final_df.to_excel(output_path, index=False)
print(f"\n  Saved to: {output_path}")

# Also save as CSV for faster loading
csv_path = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.csv')
final_df.to_csv(csv_path, index=False)
print(f"  Also saved as CSV: {csv_path}")

print(f"\n{'='*70}")
print(f"  MERGE PIPELINE COMPLETE")
print(f"{'='*70}")
