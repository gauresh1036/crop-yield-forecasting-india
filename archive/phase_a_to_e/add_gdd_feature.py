"""
Add GDD (Growing Degree Days) to Merged_Dataset_6States_6Crops (.csv and .xlsx)
=============================================================================
Calculates thermal accumulation based on crop-specific base temperatures:
  - Wheat: 5.0 C
  - Cotton(lint): 15.0 C
  - Rice, Maize, Groundnut, Jowar: 10.0 C

Method:
  - For Gujarat, Madhya Pradesh, Punjab, Tamil Nadu:
    Summed across seasonal months using monthly mean temperatures and actual days per month:
      GDD = sum(days_in_month * max(0, T_mean_month - T_base))
  - For Karnataka, Maharashtra (and any fallback):
    Computed from seasonal mean temperature:
      GDD = season_days * max(0, T_mean_season - T_base)
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import calendar
import pandas as pd
import numpy as np

WORK = r'd:\Crop_Yield_ML\Work'
TEMP_DIR = r'd:\Crop_Yield_ML\Work\State_Wise_Monthly_Temperature_2000_2020'
CSV_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.csv')
XLSX_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.xlsx')

print("=" * 70)
print("  COMPUTING GDD (GROWING DEGREE DAYS) FEATURE")
print("=" * 70)

# 1. Base Temperatures per crop
T_BASE = {
    'Wheat': 5.0,
    'Cotton(lint)': 15.0,
    'Rice': 10.0,
    'Maize': 10.0,
    'Groundnut': 10.0,
    'Jowar': 10.0,
}

SEASON_MONTHS = {
    'Kharif': [6, 7, 8, 9, 10, 11],
    'Rabi': [11, 12, 1, 2, 3],
    'Summer': [3, 4, 5],
}

SEASON_DAYS = {
    'Kharif': 183,
    'Rabi': 151,
    'Summer': 92,
    'Whole Year': 365,
}

# 2. Load Master Dataset
print(f"\nLoading master dataset from: {CSV_PATH}")
df = pd.read_csv(CSV_PATH)
print(f"  Shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")

# 3. Load Monthly Temperatures for Gujarat, MP, Punjab, TN
monthly_files = {
    'Gujarat':        'ERA5_Gujarat_Monthly_Temp.csv',
    'Tamil Nadu':     'ERA5_Tamil_Nadu_Monthly_Temp.csv',
    'Punjab':         'ERA5_Punjab_Monthly_Temp.csv',
    'Madhya Pradesh': 'ERA5_Madhya_Pradesh_Monthly_Temp.csv',
}

all_monthly = []
for state, fname in monthly_files.items():
    fpath = os.path.join(TEMP_DIR, fname)
    if os.path.exists(fpath):
        mdf = pd.read_csv(fpath)
        all_monthly.append(mdf)
    else:
        print(f"  Warning: {fpath} not found")

monthly_df = pd.concat(all_monthly, ignore_index=True)
monthly_df['District'] = monthly_df['District'].astype(str).str.strip().str.upper()
monthly_df['State'] = monthly_df['State'].astype(str).str.strip()
monthly_df['Year'] = monthly_df['Year'].astype(int)
monthly_df['Month'] = monthly_df['Month'].astype(int)

# Precompute days in month
def get_dim(y, m):
    return calendar.monthrange(int(y), int(m))[1]

monthly_df['days'] = monthly_df.apply(lambda r: get_dim(r['Year'], r['Month']), axis=1)

# Build a fast lookup dictionary: (State, District, Year, Month) -> (days, mean_temp)
temp_lookup = {}
for _, row in monthly_df.iterrows():
    key = (row['State'], row['District'], int(row['Year']), int(row['Month']))
    temp_lookup[key] = (row['days'], float(row['mean temp']))

print(f"  Indexed {len(temp_lookup)} monthly temperature records for exact lookup")

# 4. Function to compute GDD for a single row
monthly_calc_count = 0
seasonal_calc_count = 0

gdd_values = []
for idx, row in df.iterrows():
    state = row['State']
    district = str(row['District']).strip().upper()
    year = int(row['Year'])
    season = row['Season']
    crop = row['Crop']
    t_mean_season = float(row['Mean Temperature - tas (C)'])
    
    t_base = T_BASE.get(crop, 10.0)
    
    # Check if we can compute exact monthly GDD
    computed = False
    if state in monthly_files and season in SEASON_MONTHS:
        month_list = SEASON_MONTHS[season]
        monthly_gdd_sum = 0.0
        months_found = 0
        
        for m in month_list:
            # Handle Rabi year crossing: Nov, Dec are in year Y, Jan, Feb, Mar are in year Y+1
            lookup_year = year + 1 if (season == 'Rabi' and m in [1, 2, 3]) else year
            k = (state, district, lookup_year, m)
            if k in temp_lookup:
                days, t_m = temp_lookup[k]
                eff_temp = max(0.0, t_m - t_base)
                monthly_gdd_sum += days * eff_temp
                months_found += 1
        
        if months_found == len(month_list):
            gdd_values.append(round(monthly_gdd_sum, 2))
            monthly_calc_count += 1
            computed = True
    
    # Fallback / Standard Seasonal Calculation (Karnataka, Maharashtra, or missing monthly)
    if not computed:
        season_days = SEASON_DAYS.get(season, 150)
        eff_temp = max(0.0, t_mean_season - t_base)
        gdd = round(season_days * eff_temp, 2)
        gdd_values.append(gdd)
        seasonal_calc_count += 1

df['GDD'] = gdd_values

print(f"\nGDD Computation Summary:")
print(f"  Exact Monthly GDD records:    {monthly_calc_count:,} ({monthly_calc_count/len(df)*100:.1f}%)")
print(f"  Seasonal Baseline GDD records: {seasonal_calc_count:,} ({seasonal_calc_count/len(df)*100:.1f}%)")
print(f"  Missing / NaN GDD values:     {df['GDD'].isnull().sum()}")

# 5. Display GDD Distribution by Crop and State
print("\n" + "=" * 70)
print("  GDD STATISTICS BY CROP")
print("=" * 70)
crop_stats = df.groupby('Crop')['GDD'].agg(['count', 'min', 'mean', 'max', 'std']).round(2)
print(crop_stats)

print("\n" + "=" * 70)
print("  GDD STATISTICS BY STATE")
print("=" * 70)
state_stats = df.groupby('State')['GDD'].agg(['count', 'min', 'mean', 'max', 'std']).round(2)
print(state_stats)

# 6. Save updated master datasets
print("\n" + "=" * 70)
print("  SAVING UPDATED MASTER DATASETS")
print("=" * 70)

# Reorder columns logically: State, District, Year, Season, Crop, Area, Yield, Soil pH, Climate, NDVI, VPD, GDD
feature_order = [
    'State', 'District', 'Year', 'Season', 'Crop', 'Area',
    'Yield (per Unit Area)', 'Soil pH',
    'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)', 'Minimum Temperature - tasmin (C)',
    'Rainfall (mm)', 'NDVI', 'VPD', 'GDD'
]
df = df[feature_order]

print(f"Saving CSV to: {CSV_PATH} ...")
df.to_csv(CSV_PATH, index=False)
print("  CSV saved successfully.")

print(f"Saving Excel to: {XLSX_PATH} ...")
df.to_excel(XLSX_PATH, index=False)
print("  Excel saved successfully.")

print("\n>>> Done! GDD feature successfully added to master dataset.")
