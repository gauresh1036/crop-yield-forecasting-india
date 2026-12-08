"""
Add B6: Heat-Stress Days & Extreme Heat Days to Master Dataset
==============================================================
Calculates daily thermal stress counts during each crop season:
  - Heat_Stress_Days_35: Number of days with Tmax > 35.0 C (reproductive stress threshold)
  - Extreme_Heat_Days_40: Number of days with Tmax > 40.0 C (severe heat wave / flower abortion)

Data Source:
  - ERA5 Daily Crop Season Temperature (2000-2020) across all 6 states:
    * Gujarat:        ERA5_Gujarat_Daily_Crop_Season_Temp_2000_2020.csv
    * Karnataka:      ERA5_Karnataka_Daily_Crop_Season_Temp_2000_2020.csv
    * Madhya Pradesh: ERA5_Madhya_Pradesh_Daily_Crop_Season_Temp_2000_2020.csv
    * Maharashtra:    ERA5_Maharashtra_Daily_Crop_Season_Temp_2000_2020.csv
    * Punjab:         ERA5_Punjab_Daily_Crop_Season_Temp_2000_2020.csv
    * Tamil Nadu:     ERA5_Tamil_Nadu_Daily_Crop_Season_Temp_2000_2020.csv
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np

WORK = r'd:\Crop_Yield_ML\Work'
DAILY_DIR = os.path.join(WORK, r'DATASETS NEW\Temperature_Daily_Dataset_2000_2020_6_States')
CSV_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.csv')
XLSX_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.xlsx')

print("=" * 70)
print("  COMPUTING B6: DAILY HEAT-STRESS DAYS & EXTREME HEAT DAYS")
print("=" * 70)

# 1. Complete district alias map for 100% matching
ALIAS_MAP = {
    'Karnataka': {
        'CHAMARAJANAGARA': 'CHAMARAJANAGAR',
        'VIJAYAPURA': 'VIJAYANAGARA',
        'SHIVAMOGGA': 'SHIMOGA',
    },
    'Maharashtra': {
        'CHHATRAPATI SAMBHAJINAGAR': 'AURANGABAD',
        'DHARASHIV': 'OSMANABAD',
    }
}

STATE_FILES = {
    'Gujarat':        'ERA5_Gujarat_Daily_Crop_Season_Temp_2000_2020.csv',
    'Karnataka':      'ERA5_Karnataka_Daily_Crop_Season_Temp_2000_2020.csv',
    'Madhya Pradesh': 'ERA5_Madhya_Pradesh_Daily_Crop_Season_Temp_2000_2020.csv',
    'Maharashtra':    'ERA5_Maharashtra_Daily_Crop_Season_Temp_2000_2020.csv',
    'Punjab':         'ERA5_Punjab_Daily_Crop_Season_Temp_2000_2020.csv',
    'Tamil Nadu':     'ERA5_Tamil_Nadu_Daily_Crop_Season_Temp_2000_2020.csv',
}

# 2. Process each state's daily temperature file
heat_lookup = {}

for state, fname in STATE_FILES.items():
    fpath = os.path.join(DAILY_DIR, fname)
    print(f"\nProcessing daily records for {state} from {fname} ...")
    
    usecols = ['Year', 'Month', 'District', 'max temp']
    df_daily = pd.read_csv(fpath, usecols=usecols)
    df_daily['District'] = df_daily['District'].astype(str).str.strip().str.upper()
    df_daily['Year'] = df_daily['Year'].astype(int)
    df_daily['Month'] = df_daily['Month'].astype(int)
    df_daily['max temp'] = pd.to_numeric(df_daily['max temp'], errors='coerce')
    
    # Clean any NaNs in max temp
    df_daily['max temp'] = df_daily['max temp'].fillna(30.0)
    
    districts = df_daily['District'].unique()
    years = sorted(df_daily['Year'].unique())
    
    # Pre-index by (District, Year, Month) for ultra-fast seasonal slicing
    # A dictionary mapping (district, year, month) -> numpy array of max temps
    month_dict = {}
    for (d, y, m), group in df_daily.groupby(['District', 'Year', 'Month']):
        month_dict[(d, y, m)] = group['max temp'].values
        
    for d in districts:
        for y in range(2000, 2020):
            # Kharif: Months 6 to 11 of Year Y
            kh_temps = [month_dict.get((d, y, m), np.array([])) for m in [6, 7, 8, 9, 10, 11]]
            kh_arr = np.concatenate(kh_temps) if any(len(a) > 0 for a in kh_temps) else np.array([])
            h35_kh = int((kh_arr > 35.0).sum()) if len(kh_arr) > 0 else 0
            h40_kh = int((kh_arr > 40.0).sum()) if len(kh_arr) > 0 else 0
            heat_lookup[(state, d, y, 'Kharif')] = (h35_kh, h40_kh)
            
            # Rabi: Nov & Dec of Year Y + Jan, Feb, Mar of Year Y+1
            rb_temps = [
                month_dict.get((d, y, 11), np.array([])),
                month_dict.get((d, y, 12), np.array([])),
                month_dict.get((d, y + 1, 1), np.array([])),
                month_dict.get((d, y + 1, 2), np.array([])),
                month_dict.get((d, y + 1, 3), np.array([])),
            ]
            rb_arr = np.concatenate(rb_temps) if any(len(a) > 0 for a in rb_temps) else np.array([])
            h35_rb = int((rb_arr > 35.0).sum()) if len(rb_arr) > 0 else 0
            h40_rb = int((rb_arr > 40.0).sum()) if len(rb_arr) > 0 else 0
            heat_lookup[(state, d, y, 'Rabi')] = (h35_rb, h40_rb)
            
            # Summer: Months 3, 4, 5 of Year Y
            sm_temps = [month_dict.get((d, y, m), np.array([])) for m in [3, 4, 5]]
            sm_arr = np.concatenate(sm_temps) if any(len(a) > 0 for a in sm_temps) else np.array([])
            h35_sm = int((sm_arr > 35.0).sum()) if len(sm_arr) > 0 else 0
            h40_sm = int((sm_arr > 40.0).sum()) if len(sm_arr) > 0 else 0
            heat_lookup[(state, d, y, 'Summer')] = (h35_sm, h40_sm)
            
            # Whole Year: Full Year Y
            wy_temps = [month_dict.get((d, y, m), np.array([])) for m in range(1, 13)]
            wy_arr = np.concatenate(wy_temps) if any(len(a) > 0 for a in wy_temps) else np.array([])
            h35_wy = int((wy_arr > 35.0).sum()) if len(wy_arr) > 0 else 0
            h40_wy = int((wy_arr > 40.0).sum()) if len(wy_arr) > 0 else 0
            heat_lookup[(state, d, y, 'Whole Year')] = (h35_wy, h40_wy)

print(f"\nTotal seasonal heat stress combinations pre-calculated: {len(heat_lookup):,}")

# 3. Load Master Dataset
print(f"\nLoading master dataset: {CSV_PATH}")
master_df = pd.read_csv(CSV_PATH)
print(f"  Shape: {master_df.shape}")

# 4. Map Heat-Stress Days to Master Dataset
h35_list = []
h40_list = []
direct_count = 0
alias_count = 0

for _, r in master_df.iterrows():
    st = r['State']
    dist = str(r['District']).strip().upper()
    yr = int(r['Year'])
    sn = r['Season']
    
    k = (st, dist, yr, sn)
    if k in heat_lookup:
        h35, h40 = heat_lookup[k]
        h35_list.append(h35)
        h40_list.append(h40)
        direct_count += 1
    elif st in ALIAS_MAP and dist in ALIAS_MAP[st]:
        ak = (st, ALIAS_MAP[st][dist], yr, sn)
        if ak in heat_lookup:
            h35, h40 = heat_lookup[ak]
            h35_list.append(h35)
            h40_list.append(h40)
            alias_count += 1
        else:
            raise ValueError(f"Missing alias key: {ak}")
    else:
        raise ValueError(f"Unmatched district: {k}")

master_df['Heat_Stress_Days_35'] = h35_list
master_df['Extreme_Heat_Days_40'] = h40_list

print(f"\nMapping Statistics:")
print(f"  Direct Matches: {direct_count:,} ({direct_count/len(master_df)*100:.1f}%)")
print(f"  Alias Matches:  {alias_count:,} ({alias_count/len(master_df)*100:.1f}%)")
print(f"  Total Rows:     {len(master_df):,} (100% matched)")
print(f"  Null count in Heat_Stress_Days_35:  {master_df['Heat_Stress_Days_35'].isnull().sum()}")
print(f"  Null count in Extreme_Heat_Days_40: {master_df['Extreme_Heat_Days_40'].isnull().sum()}")

# 5. Summary Statistics
print("\n" + "=" * 70)
print("  HEAT-STRESS DAYS SUMMARY BY SEASON")
print("=" * 70)
print(master_df.groupby('Season')[['Heat_Stress_Days_35', 'Extreme_Heat_Days_40']].mean().round(1))

print("\n" + "=" * 70)
print("  HEAT-STRESS DAYS SUMMARY BY STATE")
print("=" * 70)
print(master_df.groupby('State')[['Heat_Stress_Days_35', 'Extreme_Heat_Days_40']].mean().round(1))

# 6. Reorder Columns Logically
feature_order = [
    'State', 'District', 'Year', 'Season', 'Crop', 'Area',
    'Yield (per Unit Area)', 'Soil pH',
    'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)', 'Minimum Temperature - tasmin (C)',
    'Rainfall (mm)',
    'NDVI', 'NDVI_peak', 'NDVI_min', 'NDVI_range',
    'VPD', 'GDD', 'SPI-3',
    'Heat_Stress_Days_35', 'Extreme_Heat_Days_40'
]
master_df = master_df[feature_order]
print(f"\nFinal Schema (21 Columns): {master_df.columns.tolist()}")

# 7. Save updated datasets
print("\n" + "=" * 70)
print("  SAVING MASTER DATASETS")
print("=" * 70)

# Save Excel
print(f"Saving Excel to: {XLSX_PATH} ...")
master_df.to_excel(XLSX_PATH, index=False)
print("  Excel saved successfully.")

# Save CSV
print(f"Saving CSV to: {CSV_PATH} ...")
master_df.to_csv(CSV_PATH, index=False)
print("  CSV saved successfully.")

print("\n>>> Done! B6 Heat-Stress features merged successfully.")
