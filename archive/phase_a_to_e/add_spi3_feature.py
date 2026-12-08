"""
Add SPI-3 (3-Month Standardized Precipitation Index) to Master Dataset
======================================================================
Calculates meteorological drought/wetness indicator based on WMO standards:
  - 3-month accumulated precipitation series
  - Two-parameter Gamma distribution with zero-precipitation probability adjustment
  - Transformation to standard normal quantiles: SPI-3 ~ N(0, 1)

Data Source:
  - ERA5 monthly rainfall across all 6 states:
    * Gujarat:        ERA5_Gujarat_Monthly.csv
    * Karnataka:      ERA5_Karnataka_Monthly.csv
    * Madhya Pradesh: ERA5_Madhya_Pradesh_Monthly.csv
    * Maharashtra:    ERA5_Maharashtra_Monthly.csv
    * Punjab:         ERA5_Punjab_Monthly.csv
    * Tamil Nadu:     ERA5_Tamil_Nadu_Monthly.csv
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np
import scipy.stats as stats

WORK = r'd:\Crop_Yield_ML\Work'
RAIN_DIR = os.path.join(WORK, r'DATASETS NEW\RAINFALL\Rainfall_final\Monthly')
CSV_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.csv')
XLSX_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.xlsx')

print("=" * 70)
print("  COMPUTING SPI-3 (3-MONTH STANDARDIZED PRECIPITATION INDEX)")
print("=" * 70)

# 1. District alias mapping for standardized matching
ALIAS_MAP = {
    'Karnataka': {
        'CHIKKABALLAPURA': 'CHIKBALLAPURA',
        'CHAMARAJANAGARA': 'CHAMRAJNAGAR',
        'MYSURU': 'MYSORE',
        'VIJAYAPURA': 'BIJAPUR',
        'BENGALURU URBAN': 'BANGALORE',
        'BENGALURU RURAL': 'BANGALORE RURAL',
        'BAGALKOTE': 'BAGALKOT',
        'KALABURAGI': 'GULBARGA',
        'SHIVAMOGGA': 'SHIMOGA',
        'CHIKKAMAGALURU': 'CHIKMAGALUR',
        'BALLARI': 'BELLARY',
        'TUMAKURU': 'TUMKUR',
        'BELAGAVI': 'BELGAUM',
    },
    'Maharashtra': {
        'CHHATRAPATI SAMBHAJINAGAR': 'AURANGABAD',
        'DHARASHIV': 'OSMANABAD',
        'AHMEDNAGAR': 'AHMADNAGAR',
        'BEED': 'BID',
        'BULDHANA': 'BULDANA',
        'GONDIA': 'GONDIYA',
        'GADCHIROLI': 'GARHCHIROLI',
        'RAIGAD': 'RAIGARH',
        'MUMBAI SUBURBAN': 'THANE',
    }
}

RAIN_FILES = {
    'Gujarat':        'ERA5_Gujarat_Monthly.csv',
    'Karnataka':      'ERA5_Karnataka_Monthly.csv',
    'Madhya Pradesh': 'ERA5_Madhya_Pradesh_Monthly.csv',
    'Maharashtra':    'ERA5_Maharashtra_Monthly.csv',
    'Punjab':         'ERA5_Punjab_Monthly.csv',
    'Tamil Nadu':     'ERA5_Tamil_Nadu_Monthly.csv',
}

# 2. Load all 6 monthly rainfall files
print("\nLoading monthly rainfall files across all 6 states...")
dfs = []
for state, fname in RAIN_FILES.items():
    fpath = os.path.join(RAIN_DIR, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Missing rainfall file: {fpath}")
    
    df_s = pd.read_csv(fpath)
    df_s['State'] = state
    df_s['District'] = df_s['District'].astype(str).str.strip().str.upper()
    df_s['Year'] = df_s['Year'].astype(int)
    df_s['Month'] = df_s['Month'].astype(int)
    df_s['Rainfall_mm'] = pd.to_numeric(df_s['Rainfall_mm'], errors='coerce').fillna(0.0)
    dfs.append(df_s)
    print(f"  {state}: {len(df_s):,} records, {df_s['District'].nunique()} districts")

rain_all = pd.concat(dfs, ignore_index=True)
rain_all = rain_all.sort_values(['State', 'District', 'Year', 'Month']).reset_index(drop=True)
print(f"Total rainfall records loaded: {len(rain_all):,}")

# 3. Compute 3-month rolling sum per district
print("\nCalculating 3-month rolling precipitation sums...")
rain_all['Roll3'] = rain_all.groupby(['State', 'District'])['Rainfall_mm'].transform(lambda s: s.rolling(3).sum())

# 4. Fit Gamma distribution and compute SPI-3
print("Fitting Gamma distributions and computing SPI-3 across historical series...")
def fit_spi_series(series):
    vals = series.values
    valid_mask = ~np.isnan(vals)
    valid_vals = vals[valid_mask]
    
    spi_result = np.full_like(vals, np.nan, dtype=float)
    if len(valid_vals) < 5:
        return spi_result
        
    n_zeros = np.sum(valid_vals == 0)
    q = n_zeros / len(valid_vals)
    pos_vals = valid_vals[valid_vals > 0]
    
    if len(pos_vals) < 3 or pos_vals.std() < 1e-4:
        mean = valid_vals.mean()
        std = valid_vals.std()
        if std == 0:
            spi_result[valid_mask] = 0.0
        else:
            spi_result[valid_mask] = (valid_vals - mean) / std
        return spi_result
        
    try:
        alpha, loc, beta = stats.gamma.fit(pos_vals, floc=0)
        cdf = np.zeros_like(valid_vals, dtype=float)
        for i, x in enumerate(valid_vals):
            if x <= 0:
                cdf[i] = q
            else:
                cdf[i] = q + (1 - q) * stats.gamma.cdf(x, alpha, scale=beta)
        cdf = np.clip(cdf, 1e-6, 1 - 1e-6)
        spi_result[valid_mask] = stats.norm.ppf(cdf)
    except Exception:
        mean = valid_vals.mean()
        std = valid_vals.std()
        if std == 0:
            spi_result[valid_mask] = 0.0
        else:
            spi_result[valid_mask] = (valid_vals - mean) / std
            
    return spi_result

rain_all['SPI3'] = rain_all.groupby(['State', 'District', 'Month'])['Roll3'].transform(fit_spi_series)
print(f"  SPI-3 successfully computed. Overall Mean: {rain_all['SPI3'].mean():.4f}, Std: {rain_all['SPI3'].std():.4f}")

# 5. Build fast lookup dictionary: (State, District, Year, Month) -> SPI3
spi_lookup = {}
for _, r in rain_all.iterrows():
    if not np.isnan(r['SPI3']):
        spi_lookup[(r['State'], r['District'], int(r['Year']), int(r['Month']))] = float(r['SPI3'])

# 6. Load Master Dataset
print(f"\nLoading master dataset from: {CSV_PATH}")
master_df = pd.read_csv(CSV_PATH)
print(f"  Shape: {master_df.shape}")

# 7. Map SPI-3 to Master Dataset
print("\nMapping SPI-3 to agricultural seasons...")
spi3_values = []
matched_count = 0
alias_count = 0
state_mean_fallback_count = 0

# Precompute state-season mean SPI3 for fallback
state_season_mean = {}
for state in RAIN_FILES.keys():
    # Kharif = Month 9
    kh_vals = [v for (st, d, y, m), v in spi_lookup.items() if st == state and m == 9]
    rb_vals = [v for (st, d, y, m), v in spi_lookup.items() if st == state and m == 2]
    sm_vals = [v for (st, d, y, m), v in spi_lookup.items() if st == state and m == 5]
    state_season_mean[(state, 'Kharif')] = np.mean(kh_vals) if kh_vals else 0.0
    state_season_mean[(state, 'Rabi')] = np.mean(rb_vals) if rb_vals else 0.0
    state_season_mean[(state, 'Summer')] = np.mean(sm_vals) if sm_vals else 0.0
    state_season_mean[(state, 'Whole Year')] = np.mean(kh_vals) if kh_vals else 0.0

for idx, row in master_df.iterrows():
    state = row['State']
    raw_dist = str(row['District']).strip().upper()
    year = int(row['Year'])
    season = row['Season']
    
    # Determine target month and year for SPI-3
    if season == 'Kharif':
        target_month = 9
        target_year = year
    elif season == 'Rabi':
        target_month = 2
        target_year = year + 1  # Feb of harvest year
    elif season == 'Summer':
        target_month = 5
        target_year = year
    else:  # Whole Year
        target_month = 9
        target_year = year
        
    # Check direct match
    key = (state, raw_dist, target_year, target_month)
    if key in spi_lookup:
        spi3_values.append(round(spi_lookup[key], 3))
        matched_count += 1
        continue
        
    # Check alias map
    if state in ALIAS_MAP and raw_dist in ALIAS_MAP[state]:
        alias_dist = ALIAS_MAP[state][raw_dist]
        alias_key = (state, alias_dist, target_year, target_month)
        if alias_key in spi_lookup:
            spi3_values.append(round(spi_lookup[alias_key], 3))
            alias_count += 1
            continue
            
    # Fallback to state-season mean
    val = round(state_season_mean.get((state, season), 0.0), 3)
    spi3_values.append(val)
    state_mean_fallback_count += 1

master_df['SPI-3'] = spi3_values

print(f"\nMapping Statistics:")
print(f"  Direct District Matches:   {matched_count:,} ({matched_count/len(master_df)*100:.1f}%)")
print(f"  Alias District Matches:    {alias_count:,} ({alias_count/len(master_df)*100:.1f}%)")
print(f"  State-Level Fallbacks:     {state_mean_fallback_count:,} ({state_mean_fallback_count/len(master_df)*100:.1f}%)")
print(f"  Total Rows:                {len(master_df):,}")
print(f"  Missing / NaN SPI-3 count: {master_df['SPI-3'].isnull().sum()}")

# 8. Summary statistics
print("\n" + "=" * 70)
print("  SPI-3 SUMMARY BY STATE")
print("=" * 70)
print(master_df.groupby('State')['SPI-3'].agg(['count', 'min', 'mean', 'max', 'std']).round(3))

print("\n" + "=" * 70)
print("  SPI-3 SUMMARY BY SEASON")
print("=" * 70)
print(master_df.groupby('Season')['SPI-3'].agg(['count', 'min', 'mean', 'max', 'std']).round(3))

# 9. Drought Categorization Breakdown
def categorize_spi(val):
    if val >= 2.0:
        return 'Extremely Wet (>= +2.0)'
    elif val >= 1.5:
        return 'Very Wet (+1.5 to +2.0)'
    elif val >= 1.0:
        return 'Moderately Wet (+1.0 to +1.5)'
    elif val > -1.0:
        return 'Near Normal (-1.0 to +1.0)'
    elif val > -1.5:
        return 'Moderate Drought (-1.5 to -1.0)'
    elif val > -2.0:
        return 'Severe Drought (-2.0 to -1.5)'
    else:
        return 'Extreme Drought (<= -2.0)'

master_df['Drought_Category'] = master_df['SPI-3'].apply(categorize_spi)
print("\n" + "=" * 70)
print("  DROUGHT / WETNESS FREQUENCY DISTRIBUTION")
print("=" * 70)
print(master_df['Drought_Category'].value_counts())
master_df.drop(columns=['Drought_Category'], inplace=True)

# 10. Reorder columns logically
feature_order = [
    'State', 'District', 'Year', 'Season', 'Crop', 'Area',
    'Yield (per Unit Area)', 'Soil pH',
    'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)', 'Minimum Temperature - tasmin (C)',
    'Rainfall (mm)', 'NDVI', 'VPD', 'GDD', 'SPI-3'
]
master_df = master_df[feature_order]

# 11. Save updated master datasets
print("\n" + "=" * 70)
print("  SAVING UPDATED MASTER DATASETS")
print("=" * 70)

print(f"Saving CSV to: {CSV_PATH} ...")
master_df.to_csv(CSV_PATH, index=False)
print("  CSV saved successfully.")

print(f"Saving Excel to: {XLSX_PATH} ...")
master_df.to_excel(XLSX_PATH, index=False)
print("  Excel saved successfully.")

print("\n>>> Done! SPI-3 feature successfully added to master dataset.")
