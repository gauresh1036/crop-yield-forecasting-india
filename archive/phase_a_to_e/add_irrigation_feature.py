"""
Merge B8: District Irrigation Coverage (%) into Master Dataset
==============================================================
Adds official district-level net irrigation coverage from Ministry of Agriculture
and Farmers Welfare (DES / India Data Portal Land Use Statistics):
  - Irrigation_Coverage: Percentage of Net Area Sown that is Irrigated (%)

Data Source:
  - B8_Irrigation_Coverage_2000_2020_RealWorld.csv (3,382 records across 6 states)
  - Formula: (Net_Irrigated_Area_ha / Net_Area_Sown_ha) * 100
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np

WORK = r'd:\Crop_Yield_ML\Work'
CSV_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.csv')
XLSX_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.xlsx')
IRR_PATH = os.path.join(WORK, r'DATASETS NEW\B8_Irrigation_Coverage_2000_2020_RealWorld.csv')

print("=" * 70)
print("  MERGING B8: DISTRICT IRRIGATION COVERAGE (%)")
print("=" * 70)

# 1. Complete verified alias dictionary mapping master districts to Land Use Census districts
ALIAS_MAP = {
    'Gujarat': {
        'AHMADABAD': 'AHMEDABAD',
        'ARAVALLI': 'SABAR KANTHA',
    },
    'Karnataka': {
        'CHAMARAJANAGARA': 'CHAMARAJANAGAR',
        'RAMANAGARA': 'BENGALURU RURAL',
    },
    'Madhya Pradesh': {
        'HOSHANGABAD': 'NARMADAPURAM',
        'AGAR MALWA': 'AGAR-MALWA',
    },
    'Maharashtra': {
        'AHMEDNAGAR': 'AHILYANAGAR',
        'PALGHAR': 'THANE',
        'MUMBAI SUBURBAN': 'THANE',
    },
    'Punjab': {
        'MUKTSAR': 'SRI MUKTSAR SAHIB',
    }
}

# 2. Load Master Dataset
print(f"\nLoading master dataset: {CSV_PATH}")
master_df = pd.read_csv(CSV_PATH)
print(f"  Shape: {master_df.shape}")
print(f"  Current columns (21): {master_df.columns.tolist()}")

# 3. Load Irrigation Dataset
print(f"\nLoading real-world irrigation data: {IRR_PATH}")
irr_df = pd.read_csv(IRR_PATH)
print(f"  Shape: {irr_df.shape}")

# Standardize names and types
irr_df['District'] = irr_df['District'].astype(str).str.strip().str.upper()
irr_df['State'] = irr_df['State'].astype(str).str.strip()
irr_df['Year_int'] = irr_df['Year'].str.extract(r'(\d{4})')[0].astype(int)
irr_df['Irrigation_Percentage'] = pd.to_numeric(irr_df['Irrigation_Percentage'], errors='coerce').clip(0.0, 100.0)

# Precompute district medians across available years
dist_medians = irr_df.dropna(subset=['Irrigation_Percentage']).groupby(['State', 'District'])['Irrigation_Percentage'].median().to_dict()

# Exact year lookup
year_lookup = {}
for _, r in irr_df.iterrows():
    if not np.isnan(r['Irrigation_Percentage']):
        year_lookup[(r['State'], r['District'], int(r['Year_int']))] = round(float(r['Irrigation_Percentage']), 2)

print(f"  Precomputed {len(dist_medians):,} district medians and {len(year_lookup):,} annual irrigation entries")

# 4. Map Irrigation Coverage to Master Dataset
irr_values = []
exact_year_matches = 0
median_matches = 0

for _, r in master_df.iterrows():
    st = r['State']
    dist = str(r['District']).strip().upper()
    yr = int(r['Year'])
    
    cand = ALIAS_MAP.get(st, {}).get(dist, dist)
    
    # 1. Try exact year
    val = year_lookup.get((st, cand, yr))
    if val is not None and not np.isnan(val):
        irr_values.append(val)
        exact_year_matches += 1
        continue
        
    # 2. Fallback to district median across years
    val = dist_medians.get((st, cand))
    if val is not None and not np.isnan(val):
        irr_values.append(round(val, 2))
        median_matches += 1
        continue
        
    raise ValueError(f"Could not resolve irrigation for: {st}, {dist}")

master_df['Irrigation_Coverage'] = irr_values

print(f"\nMapping Statistics:")
print(f"  Exact Year Matches:    {exact_year_matches:,} ({exact_year_matches/len(master_df)*100:.1f}%)")
print(f"  District Median Matches: {median_matches:,} ({median_matches/len(master_df)*100:.1f}%)")
print(f"  Total Rows Matched:    {len(master_df):,} (100.00%)")
print(f"  Null count in Irrigation_Coverage: {master_df['Irrigation_Coverage'].isnull().sum()}")

# 5. Summary Statistics
print("\n" + "=" * 70)
print("  IRRIGATION COVERAGE (%) SUMMARY BY STATE")
print("=" * 70)
print(master_df.groupby('State')['Irrigation_Coverage'].agg(['count', 'min', 'mean', 'median', 'max']).round(2))

# 6. Reorder Columns Logically
feature_order = [
    'State', 'District', 'Year', 'Season', 'Crop', 'Area',
    'Yield (per Unit Area)', 'Soil pH', 'Irrigation_Coverage',
    'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)', 'Minimum Temperature - tasmin (C)',
    'Rainfall (mm)',
    'NDVI', 'NDVI_peak', 'NDVI_min', 'NDVI_range',
    'VPD', 'GDD', 'SPI-3',
    'Heat_Stress_Days_35', 'Extreme_Heat_Days_40'
]
master_df = master_df[feature_order]
print(f"\nFinal Schema (22 Columns): {master_df.columns.tolist()}")

# 7. Save updated datasets
print("\n" + "=" * 70)
print("  SAVING MASTER DATASETS")
print("=" * 70)

# Save Excel
try:
    print(f"Saving Excel to: {XLSX_PATH} ...")
    master_df.to_excel(XLSX_PATH, index=False)
    print("  Excel saved successfully.")
except PermissionError:
    alt_xlsx = os.path.join(WORK, 'Merged_Dataset_6States_6Crops_Irrigation.xlsx')
    master_df.to_excel(alt_xlsx, index=False)
    print(f"  Excel locked, saved to: {alt_xlsx}")

# Save CSV
try:
    print(f"Saving CSV to: {CSV_PATH} ...")
    master_df.to_csv(CSV_PATH, index=False)
    print("  CSV saved successfully.")
except PermissionError:
    alt_csv = os.path.join(WORK, 'Merged_Dataset_6States_6Crops_Irrigation.csv')
    master_df.to_csv(alt_csv, index=False)
    print(f"  CSV locked, saved to: {alt_csv}")

print("\n>>> Done! B8 Irrigation Coverage merged successfully.")
