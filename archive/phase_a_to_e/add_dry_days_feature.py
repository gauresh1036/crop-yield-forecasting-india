"""
Merge B7: Seasonal Dry Days Count (Rainfall < 1mm) into Master Dataset
======================================================================
Adds daily rainfall moisture deficit metric from ECMWF ERA5-Land Daily:
  - Dry_Days_Count: Total number of days with rainfall < 1.0 mm during the crop season

Data Source:
  - GEE Extract: ERA5_Seasonal_Dry_Days_6States_2000_2019.csv (10,860 records)
  - 100% District Coverage across Gujarat, Karnataka, MP, Maharashtra, Punjab, TN (2000-2019)
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import os
import pandas as pd
import numpy as np

WORK = r'd:\Crop_Yield_ML\Work'
CSV_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.csv')
XLSX_PATH = os.path.join(WORK, 'Merged_Dataset_6States_6Crops.xlsx')
DRY_PATH = os.path.join(WORK, r'DATASETS NEW\ERA5_Seasonal_Dry_Days_6States_2000_2019.csv')

print("=" * 70)
print("  MERGING B7: DRY DAYS COUNT (RAINFALL < 1MM)")
print("=" * 70)

# 1. Complete verified alias dictionary mapping master districts to GEE GAUL boundaries
ALIAS_MAP = {
    'Karnataka': {
        'BAGALKOTE': 'BAGALKOT',
        'BALLARI': 'BELLARY',
        'BELAGAVI': 'BELGAUM',
        'BENGALURU RURAL': 'BANGALORE RURAL',
        'BENGALURU URBAN': 'BANGALORE URBAN',
        'CHAMARAJANAGARA': 'CHAMRAJNAGAR',
        'CHIKKABALLAPURA': 'KOLAR',
        'CHIKKAMAGALURU': 'CHIKMAGALUR',
        'DAKSHINA KANNADA': 'DAKSHIN KANNAD',
        'KALABURAGI': 'GULBARGA',
        'MYSURU': 'MYSORE',
        'RAMANAGARA': 'BANGALORE RURAL',
        'SHIVAMOGGA': 'SHIMOGA',
        'TUMAKURU': 'TUMKUR',
        'UTTARA KANNADA': 'UTTAR KANNAND',
        'VIJAYAPURA': 'BIJAPUR',
        'YADGIR': 'GULBARGA',
    },
    'Maharashtra': {
        'BEED': 'BID',
        'BULDHANA': 'BULDANA',
        'CHHATRAPATI SAMBHAJINAGAR': 'AURANGABAD',
        'DHARASHIV': 'OSMANABAD',
        'GADCHIROLI': 'GARHCHIROLI',
        'GONDIA': 'GONDIYA',
        'PALGHAR': 'THANE',
        'RAIGAD': 'RAIGARH',
        'AHMEDNAGAR': 'AHMEDNAGAR',
        'MUMBAI SUBURBAN': 'THANE',
    },
    'Gujarat': {
        'ARAVALLI': 'SABAR KANTHA',
        'BOTAD': 'BHAVNAGAR',
        'DEVBHUMI DWARKA': 'JAMNAGAR',
        'GIR SOMNATH': 'JUNAGADH',
        'MAHISAGAR': 'PANCH MAHALS',
        'MORBI': 'RAJKOT',
        'TAPI': 'SURAT',
    },
    'Madhya Pradesh': {
        'AGAR MALWA': 'SHAJAPUR',
        'ALIRAJPUR': 'JHABUA',
        'SINGRAULI': 'SIDHI',
    },
    'Punjab': {
        'BARNALA': 'SANGRUR',
        'FAZILKA': 'FIROZPUR',
        'TARN TARAN': 'AMRITSAR',
    },
    'Tamil Nadu': {
        'KRISHNAGIRI': 'DHARMAPURI',
        'THE NILGIRIS': 'NILGIRIS',
        'THIRUVARUR': 'THANJAVUR',
        'TIRUCHIRAPPALLI': 'TIRUCHCHIRAPPALLI',
        'TIRUNELVELI': 'TIRUNELVELI KATTABO',
        'TIRUPPUR': 'COIMBATORE',
    }
}

# 2. Load Master Dataset
print(f"\nLoading master dataset: {CSV_PATH}")
master_df = pd.read_csv(CSV_PATH)
print(f"  Shape: {master_df.shape}")
print(f"  Current columns (22): {master_df.columns.tolist()}")

# 3. Load GEE Dry Days Dataset
print(f"\nLoading GEE dry days data: {DRY_PATH}")
dry_df = pd.read_csv(DRY_PATH)
dry_df['District'] = dry_df['District'].astype(str).str.strip().str.upper()
dry_df['State'] = dry_df['State'].astype(str).str.strip()
dry_df['Year'] = dry_df['Year'].astype(int)
print(f"  Shape: {dry_df.shape}")

# Build lookup dictionary: (State, District, Year, Season) -> Dry_Days_Count
dry_lookup = {}
for _, r in dry_df.iterrows():
    key = (r['State'], r['District'], int(r['Year']), r['Season'])
    dry_lookup[key] = round(float(r['Dry_Days_Count']), 1)

print(f"  Indexed {len(dry_lookup):,} dry days records")

# 4. Map Dry Days Count to Master Dataset
dry_list = []
direct_matches = 0
alias_matches = 0

for _, r in master_df.iterrows():
    st = r['State']
    dist = str(r['District']).strip().upper()
    yr = int(r['Year'])
    sn = r['Season']
    if sn == 'Whole Year':
        sn = 'Kharif'

    k = (st, dist, yr, sn)
    if k in dry_lookup:
        dry_list.append(dry_lookup[k])
        direct_matches += 1
    elif st in ALIAS_MAP and dist in ALIAS_MAP[st]:
        ak = (st, ALIAS_MAP[st][dist], yr, sn)
        if ak in dry_lookup:
            dry_list.append(dry_lookup[ak])
            alias_matches += 1
        else:
            raise ValueError(f"Missing alias key: {ak}")
    else:
        raise ValueError(f"Unmatched district: {k}")

master_df['Dry_Days_Count'] = dry_list

print(f"\nMapping Results:")
print(f"  Direct Matches: {direct_matches:,} ({direct_matches/len(master_df)*100:.1f}%)")
print(f"  Alias Matches:  {alias_matches:,} ({alias_matches/len(master_df)*100:.1f}%)")
print(f"  Total Rows:     {len(master_df):,} (100% matched)")
print(f"  Null count in Dry_Days_Count: {master_df['Dry_Days_Count'].isnull().sum()}")

# 5. Summary Statistics
print("\n" + "=" * 70)
print("  DRY DAYS COUNT SUMMARY BY SEASON")
print("=" * 70)
print(master_df.groupby('Season')['Dry_Days_Count'].agg(['count', 'min', 'mean', 'median', 'max']).round(1))

print("\n" + "=" * 70)
print("  DRY DAYS COUNT SUMMARY BY STATE")
print("=" * 70)
print(master_df.groupby('State')['Dry_Days_Count'].agg(['count', 'min', 'mean', 'median', 'max']).round(1))

# 6. Reorder Columns Logically
feature_order = [
    'State', 'District', 'Year', 'Season', 'Crop', 'Area',
    'Yield (per Unit Area)', 'Soil pH', 'Irrigation_Coverage',
    'Mean Temperature - tas (C)', 'Maximum Temperature - tasmax (C)', 'Minimum Temperature - tasmin (C)',
    'Rainfall (mm)',
    'NDVI', 'NDVI_peak', 'NDVI_min', 'NDVI_range',
    'VPD', 'GDD', 'SPI-3', 'Dry_Days_Count',
    'Heat_Stress_Days_35', 'Extreme_Heat_Days_40'
]
master_df = master_df[feature_order]
print(f"\nFinal Schema (23 Columns): {master_df.columns.tolist()}")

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
    alt_xlsx = os.path.join(WORK, 'Merged_Dataset_6States_6Crops_DryDays.xlsx')
    master_df.to_excel(alt_xlsx, index=False)
    print(f"  Excel locked, saved to: {alt_xlsx}")

# Save CSV
try:
    print(f"Saving CSV to: {CSV_PATH} ...")
    master_df.to_csv(CSV_PATH, index=False)
    print("  CSV saved successfully.")
except PermissionError:
    alt_csv = os.path.join(WORK, 'Merged_Dataset_6States_6Crops_DryDays.csv')
    master_df.to_csv(alt_csv, index=False)
    print(f"  CSV locked, saved to: {alt_csv}")

print("\n>>> Done! B7 Dry Days Count merged successfully.")
